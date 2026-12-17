"""EfficientFace / MobileNetV3 模型定义与初始化（Colab 训练和本机评测共用）。

EfficientFace 结构来自 scripts/RAF-DB/EfficientFace/src/raf_efficientface/{modeling,modulator}.py（官方实现的移植），
这里合并成一个文件，方便和 Colab 脚本一起上传。输入必须是 224x224（局部分支按 56x56 特征图切 4 块）。

初始化方式:
  - efficientface + "imagenet": 从 torchvision ShuffleNetV2 x1.0 的 ImageNet 权重按名字和形状加载。
    EfficientFace 第一层是 29 通道（ShuffleNetV2 是 24），所以 conv1 和 stage2 第一个 block 的输入侧对不上，
    局部分支 local 和 modulator 也没有对应权重，这些从随机初始化开始；其余主干都能加载。
  - efficientface + "msceleb": 论文用的 MS-Celeb-1M 预训练权重。官方仓库没有公开 MS-Celeb 预训练的 EfficientFace（只公开了 MS-Celeb 的 ResNet-18/50 和已在 RAF-DB 上训练好的 EfficientFace），所以这一项默认不跑；只有自己拿到这种权重时才用。
  - mobilenet_v3_large / mobilenet_v3_small + "imagenet": torchvision 官方 ImageNet 权重。
  - efficientnet_b0 / resnet50 / convnext_tiny / convnext_small + "imagenet": torchvision 官方 ImageNet-1k 权重。
  - convnext_tiny / convnext_small / convnext_base + "in22k": ConvNeXt 官方仓库的 ImageNet-22k→1k 权重（见 CONVNEXT_IN22K_URLS）。
  - clip_vit_b16 + "clip": OpenAI CLIP ViT-B/16 的图像编码器（4 亿图文对预训练），结构在下面 CLIPViT 里自己实现，
    权重从 OpenAI 官方文件加载，不需要 open_clip / transformers。归一化用 CLIP 自己的 mean/std（见 norm_stats）。
"""
from __future__ import annotations

from pathlib import Path

import hashlib
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

# RAF-DB 官方顺序（与 scripts/common/rafdb_protocol.py 一致）
CLASS_NAMES = ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMG_SIZE = 224
ARCHS = ("efficientface", "mobilenet_v3_large", "mobilenet_v3_small", "efficientnet_b0", "resnet50", "convnext_tiny",
         "convnext_small", "convnext_base", "clip_vit_b16")


def norm_stats(arch: str) -> tuple[list[float], list[float]]:
    """训练和评测用的归一化参数。导出的 best.pt 里也会存一份，本机评测按 checkpoint 里存的用。"""
    return (CLIP_MEAN, CLIP_STD) if arch.startswith("clip_") else (IMAGENET_MEAN, IMAGENET_STD)

# ConvNeXt 的 ImageNet-22k 预训练权重（先在 22k 上预训练，再在 1k 上微调，224 分辨率）。来自 ConvNeXt 官方仓库
# facebookresearch/ConvNeXt，结构和 torchvision 的 convnext_tiny / convnext_small 完全相同，只是参数名不同，
# 下面 _convnext_fb_to_tv 按名字换过来，所以训练、导出、本机评测都还是 torchvision 的模型，不需要 timm。
CONVNEXT_IN22K_URLS = {
    "convnext_tiny": "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_1k_224.pth",    # 114414741 字节
    "convnext_small": "https://dl.fbaipublicfiles.com/convnext/convnext_small_22k_1k_224.pth",  # 201005191 字节
    "convnext_base": "https://dl.fbaipublicfiles.com/convnext/convnext_base_22k_1k_224.pth",    # 354476359 字节
}

# OpenAI CLIP ViT-B/16（openai/CLIP 仓库 clip.py 里的 _MODELS["ViT-B/16"]）。文件是 TorchScript，目录名就是文件的 SHA256。
CLIP_VIT_B16_URL = ("https://openaipublic.azureedge.net/clip/models/"
                    "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt")  # 350837078 字节


# ---------------------------------------------------------------- EfficientFace
def _dw(i, o, k, s=1, p=0, bias=False):
    return nn.Conv2d(i, o, k, s, p, bias=bias, groups=i)


def _channel_shuffle(x, groups):
    b, c, h, w = x.size()
    x = x.view(b, groups, c // groups, h, w).transpose(1, 2).contiguous()
    return x.view(b, -1, h, w)


class _Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class _Channel(nn.Module):
    def __init__(self, gate_channel, reduction_ratio=16, num_layers=1):
        super().__init__()
        self.gate_c = nn.Sequential()
        self.gate_c.add_module("flatten", _Flatten())
        chs = [gate_channel] + [gate_channel // reduction_ratio] * num_layers + [gate_channel]
        for i in range(len(chs) - 2):
            self.gate_c.add_module(f"gate_c_fc_{i}", nn.Linear(chs[i], chs[i + 1]))
            self.gate_c.add_module(f"gate_c_bn_{i + 1}", nn.BatchNorm1d(chs[i + 1]))
            self.gate_c.add_module(f"gate_c_relu_{i + 1}", nn.ReLU())
        self.gate_c.add_module("gate_c_fc_final", nn.Linear(chs[-2], chs[-1]))

    def forward(self, x):
        pooled = F.avg_pool2d(x, x.size(2), stride=x.size(2))
        return self.gate_c(pooled).unsqueeze(2).unsqueeze(3).expand_as(x)


class _Spatial(nn.Module):
    def __init__(self, gate_channel, reduction_ratio=16, dilation_conv_num=2, dilation_val=4):
        super().__init__()
        r = gate_channel // reduction_ratio
        self.gate_s = nn.Sequential()
        self.gate_s.add_module("gate_s_conv_reduce0", nn.Conv2d(gate_channel, r, kernel_size=1))
        self.gate_s.add_module("gate_s_bn_reduce0", nn.BatchNorm2d(r))
        self.gate_s.add_module("gate_s_relu_reduce0", nn.ReLU())
        for i in range(dilation_conv_num):
            self.gate_s.add_module(f"gate_s_conv_di_{i}",
                                   nn.Conv2d(r, r, kernel_size=3, padding=dilation_val, dilation=dilation_val))
            self.gate_s.add_module(f"gate_s_bn_di_{i}", nn.BatchNorm2d(r))
            self.gate_s.add_module(f"gate_s_relu_di_{i}", nn.ReLU())
        self.gate_s.add_module("gate_s_conv_final", nn.Conv2d(r, 1, kernel_size=1))

    def forward(self, x):
        return self.gate_s(x).expand_as(x)


class _Modulator(nn.Module):
    def __init__(self, gate_channel):
        super().__init__()
        self.channel_att = _Channel(gate_channel)
        self.spatial_att = _Spatial(gate_channel)

    def forward(self, x):
        return torch.sigmoid(self.channel_att(x) * self.spatial_att(x)) * x


class _LocalFeatureExtractor(nn.Module):
    def __init__(self, inplanes, planes):
        super().__init__()
        self.relu = nn.ReLU()
        for i in range(1, 5):
            setattr(self, f"conv{i}_1", _dw(inplanes, planes, 3, 2, 1))
            setattr(self, f"bn{i}_1", nn.BatchNorm2d(planes))
            setattr(self, f"conv{i}_2", _dw(planes, planes, 3, 1, 1))
            setattr(self, f"bn{i}_2", nn.BatchNorm2d(planes))

    def _branch(self, i, x):
        x = self.relu(getattr(self, f"bn{i}_1")(getattr(self, f"conv{i}_1")(x)))
        return self.relu(getattr(self, f"bn{i}_2")(getattr(self, f"conv{i}_2")(x)))

    def forward(self, x):
        o1 = self._branch(1, x[:, :, 0:28, 0:28])
        o2 = self._branch(2, x[:, :, 28:56, 0:28])
        o3 = self._branch(3, x[:, :, 0:28, 28:56])
        o4 = self._branch(4, x[:, :, 28:56, 28:56])
        return torch.cat([torch.cat([o1, o2], dim=2), torch.cat([o3, o4], dim=2)], dim=3)


class _InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride):
        super().__init__()
        self.stride = stride
        bf = oup // 2
        assert stride != 1 or inp == bf << 1
        if stride > 1:
            self.branch1 = nn.Sequential(
                _dw(inp, inp, 3, stride, 1), nn.BatchNorm2d(inp),
                nn.Conv2d(inp, bf, 1, 1, 0, bias=False), nn.BatchNorm2d(bf), nn.ReLU(inplace=True))
        self.branch2 = nn.Sequential(
            nn.Conv2d(inp if stride > 1 else bf, bf, 1, 1, 0, bias=False), nn.BatchNorm2d(bf), nn.ReLU(inplace=True),
            _dw(bf, bf, 3, stride, 1), nn.BatchNorm2d(bf),
            nn.Conv2d(bf, bf, 1, 1, 0, bias=False), nn.BatchNorm2d(bf), nn.ReLU(inplace=True))

    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        return _channel_shuffle(out, 2)


class EfficientFace(nn.Module):
    def __init__(self, stages_repeats=(4, 8, 4), stages_out_channels=(29, 116, 232, 464, 1024), num_classes=7):
        super().__init__()
        c = stages_out_channels
        self.conv1 = nn.Sequential(nn.Conv2d(3, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        inp = c[0]
        for name, reps, out in zip(["stage2", "stage3", "stage4"], stages_repeats, c[1:4]):
            seq = [_InvertedResidual(inp, out, 2)] + [_InvertedResidual(out, out, 1) for _ in range(reps - 1)]
            setattr(self, name, nn.Sequential(*seq))
            inp = out
        self.local = _LocalFeatureExtractor(29, 116)
        self.modulator = _Modulator(116)
        self.conv5 = nn.Sequential(nn.Conv2d(inp, c[-1], 1, 1, 0, bias=False), nn.BatchNorm2d(c[-1]), nn.ReLU(inplace=True))
        self.fc = nn.Linear(c[-1], num_classes)

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.modulator(self.stage2(x)) + self.local(x)
        x = self.conv5(self.stage4(self.stage3(x)))
        return self.fc(x.mean([2, 3]))


# ---------------------------------------------------------------- CLIP ViT-B/16 图像编码器
class _QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class _CLIPBlock(nn.Module):
    """与 openai/CLIP model.py 的 ResidualAttentionBlock 相同（pre-LN，QuickGELU），参数名也相同。"""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads)
        self.ln_1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d, d * 4)), ("gelu", _QuickGELU()),
                                              ("c_proj", nn.Linear(d * 4, d))]))
        self.ln_2 = nn.LayerNorm(d)

    def forward(self, x):  # x: (L, N, D)
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class _CLIPTransformer(nn.Module):
    def __init__(self, d: int, layers: int, heads: int):
        super().__init__()
        self.resblocks = nn.Sequential(*[_CLIPBlock(d, heads) for _ in range(layers)])

    def forward(self, x):
        return self.resblocks(x)


class _CLIPVisual(nn.Module):
    """与 openai/CLIP model.py 的 VisionTransformer 相同，参数名也相同（官方 state_dict 里 visual.* 去掉前缀直接加载）。"""

    def __init__(self, size=224, patch=16, width=768, layers=12, heads=12, output_dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch, stride=patch, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((size // patch) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = _CLIPTransformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x):
        x = self.conv1(x).flatten(2).permute(0, 2, 1)  # (N, 196, D)
        cls = self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)
        x = self.transformer(x).permute(1, 0, 2)
        return self.ln_post(x[:, 0, :]) @ self.proj


class CLIPViT(nn.Module):
    """CLIP 图像编码器 + 线性分类头（接在 512 维的 CLIP 图像特征上）。"""

    def __init__(self, num_classes: int = 7):
        super().__init__()
        self.visual = _CLIPVisual()
        self.head = nn.Linear(self.visual.proj.shape[1], num_classes)

    def forward(self, x):
        return self.head(self.visual(x))

    def lr_layer_id(self, name: str) -> int:
        """逐层学习率衰减用: 0 = 输入嵌入，1..12 = 第几个 block，13 = ln_post / proj / 分类头。"""
        if name.startswith("visual.transformer.resblocks."):
            return int(name.split(".")[3]) + 1
        if name.startswith(("visual.conv1", "visual.class_embedding", "visual.positional_embedding", "visual.ln_pre")):
            return 0
        return len(self.visual.transformer.resblocks) + 1


def _clip_file() -> Path:
    path = Path(torch.hub.get_dir()) / "checkpoints" / "openai_clip_ViT-B-16.pt"
    sha = CLIP_VIT_B16_URL.split("/")[-2]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CLIP_VIT_B16_URL, str(path), progress=True)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        path.unlink()
        raise SystemExit(f"CLIP 权重文件的 SHA256 不对（已删除，重跑会重新下载）: {h.hexdigest()}")
    return path


def _load_clip(model: CLIPViT, check: bool = True) -> dict:
    jit = torch.jit.load(str(_clip_file()), map_location="cpu").eval()
    sd = {k[len("visual."):]: v.float() for k, v in jit.state_dict().items() if k.startswith("visual.")}
    info = load_matching(model.visual, sd, skip_prefixes=())
    if info["loaded"] != info["model_tensors"] or len(sd) != info["model_tensors"]:
        raise SystemExit(f"CLIP 权重只对上 {info['loaded']}/{info['model_tensors']} 个张量（文件里 {len(sd)} 个），"
                         f"未加载: {info['not_loaded']}")
    if check and torch.cuda.is_available():
        # 和官方 TorchScript 模型在同一批随机输入上比输出，确认上面自己实现的结构完全正确
        x = torch.randn(4, 3, 224, 224, generator=torch.Generator().manual_seed(0)).cuda()
        with torch.no_grad():
            jit = jit.cuda()
            try:
                ref = jit.visual(x.half()).float()
            except Exception:  # noqa: BLE001  个别 TorchScript 版本只能通过顶层方法调用
                ref = jit.encode_image(x.half()).float()
            mine = model.visual.cuda().float()(x)
        cos = F.cosine_similarity(ref, mine, dim=1).min().item()
        model.visual.cpu()
        info["check_cosine_vs_official"] = round(cos, 6)
        if cos < 0.999:
            raise SystemExit(f"CLIP 实现和官方模型输出不一致（最小余弦相似度 {cos:.4f}），不训练")
    del jit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return info


# ---------------------------------------------------------------- 加载 / 构建
def load_matching(model: nn.Module, state_dict: dict, skip_prefixes=("fc.",)) -> dict:
    """按名字+形状加载；返回统计。skip_prefixes 里的层（分类头）不加载。"""
    state_dict = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    own = model.state_dict()
    ok = {k: v for k, v in state_dict.items()
          if k in own and own[k].shape == v.shape and not k.startswith(skip_prefixes)}
    own.update(ok)
    model.load_state_dict(own)
    target = [k for k in own if not k.startswith(skip_prefixes) and not k.endswith("num_batches_tracked")]
    return {"loaded": len(ok), "model_tensors": len(target),
            "not_loaded": sorted({k.rsplit(".", 2)[0] for k in target if k not in ok})[:20]}


def _convnext_fb_to_tv(sd: dict) -> dict:
    """官方 ConvNeXt 参数名 -> torchvision ConvNeXt 参数名。1000 类分类头 head.* 丢掉。

    官方: downsample_layers.0 = [conv, LN]（stem），downsample_layers.i = [LN, conv]（i=1..3），
          stages.i.b.{dwconv, norm, pwconv1, pwconv2, gamma}，最后 norm、head。
    torchvision: features.0 = stem，features.2i = 第 i 个下采样，features.2i+1 = 第 i 个 stage；
          CNBlock.block = [dwconv, Permute, LN, Linear, GELU, Linear, Permute]，layer_scale 形状 (C,1,1)；
          classifier = [LN, Flatten, Linear]。
    """
    block = {"dwconv": "block.0", "norm": "block.2", "pwconv1": "block.3", "pwconv2": "block.5"}
    out = {}
    for k, v in sd.items():
        p = k.split(".")
        if p[0] == "downsample_layers":
            i = int(p[1])
            out[f"features.{2 * i}.{p[2]}.{p[3]}"] = v
        elif p[0] == "stages":
            pre = f"features.{2 * int(p[1]) + 1}.{p[2]}."
            if p[3] == "gamma":
                out[pre + "layer_scale"] = v.reshape(-1, 1, 1)
            else:
                out[pre + block[p[3]] + "." + p[4]] = v
        elif p[0] == "norm":
            out[f"classifier.0.{p[1]}"] = v
        elif p[0] != "head":
            raise KeyError(f"不认识的 ConvNeXt 参数名: {k}")
    return out


def _load_convnext_in22k(model: nn.Module, arch: str) -> dict:
    ckpt = torch.hub.load_state_dict_from_url(CONVNEXT_IN22K_URLS[arch], map_location="cpu", check_hash=False)
    info = load_matching(model, _convnext_fb_to_tv(ckpt.get("model", ckpt)), skip_prefixes=("classifier.2.",))
    if info["loaded"] != info["model_tensors"]:  # 必须全部对上，否则宁可停下也不要悄悄从随机初始化开始
        raise SystemExit(f"{arch} 22k 权重只对上 {info['loaded']}/{info['model_tensors']} 个张量，未加载: {info['not_loaded']}")
    return info


def build_model(arch: str, init: str | None, msceleb_path: Path | None = None) -> tuple[nn.Module, dict]:
    """init: "imagenet" / "in22k"（只限 ConvNeXt）/ "clip"（只限 clip_vit_b16）/ "msceleb"（只限 EfficientFace）/ None（随机，或之后再 load_state_dict）。"""
    from torchvision import models as tvm

    n = len(CLASS_NAMES)
    info: dict = {"arch": arch, "init": init}
    if arch == "efficientface":
        model = EfficientFace(num_classes=n)
        if init == "imagenet":
            sd = tvm.shufflenet_v2_x1_0(weights=tvm.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1).state_dict()
            info.update(load_matching(model, sd))
        elif init == "msceleb":
            if msceleb_path is None or not Path(msceleb_path).exists():
                raise FileNotFoundError(f"找不到 MS-Celeb 预训练权重: {msceleb_path}")
            try:
                ckpt = torch.load(msceleb_path, map_location="cpu", weights_only=True)
            except Exception:  # 官方 .tar 里可能存了非张量对象
                ckpt = torch.load(msceleb_path, map_location="cpu", weights_only=False)
            sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            info.update(load_matching(model, sd))
            if info["loaded"] < 0.9 * info["model_tensors"]:
                raise SystemExit(f"MS-Celeb 权重只对上 {info['loaded']}/{info['model_tensors']} 个张量，"
                                 f"可能不是 EfficientFace 的预训练文件。未加载: {info['not_loaded']}")
        elif init is not None:
            raise ValueError(init)
    elif arch in ("mobilenet_v3_large", "mobilenet_v3_small"):
        if init not in (None, "imagenet"):
            raise ValueError(f"{arch} 只支持 imagenet 初始化")
        if arch == "mobilenet_v3_large":
            model = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if init else None)
        else:
            model = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if init else None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, n)
    elif arch == "clip_vit_b16":
        if init not in (None, "clip"):
            raise ValueError(f"{arch} 只支持 clip 初始化")
        model = CLIPViT(num_classes=n)
        if init == "clip":
            info.update(_load_clip(model))
    elif arch in ("convnext_tiny", "convnext_small", "convnext_base") and init == "in22k":
        model = getattr(tvm, arch)(weights=None)  # 结构与官方相同（stochastic depth: tiny 0.1，small 0.4，base 0.5）
        info.update(_load_convnext_in22k(model, arch))
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, n)
    elif arch in ("efficientnet_b0", "resnet50", "convnext_tiny", "convnext_small", "convnext_base"):
        if init not in (None, "imagenet"):
            raise ValueError(f"{arch} 只支持 imagenet 初始化")
        if arch == "efficientnet_b0":
            model = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if init else None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, n)
        elif arch == "resnet50":
            model = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if init else None)
            model.fc = nn.Linear(model.fc.in_features, n)
        elif arch == "convnext_tiny":
            model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if init else None)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, n)
        elif arch == "convnext_small":
            model = tvm.convnext_small(weights=tvm.ConvNeXt_Small_Weights.IMAGENET1K_V1 if init else None)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, n)
        else:
            model = tvm.convnext_base(weights=tvm.ConvNeXt_Base_Weights.IMAGENET1K_V1 if init else None)
            model.classifier[2] = nn.Linear(model.classifier[2].in_features, n)
    else:
        raise ValueError(f"unknown arch {arch}")
    return model, info


def load_exported(path: Path, device="cpu") -> tuple[nn.Module, dict]:
    """加载 Colab 导出的 *_best.pt（含 arch、state_dict、类别名、归一化参数）。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("class_names") != CLASS_NAMES:
        raise SystemExit(f"{path} 的类别顺序不是 RAF-DB 官方顺序: {ckpt.get('class_names')}")
    model, _ = build_model(ckpt["arch"], init=None)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
