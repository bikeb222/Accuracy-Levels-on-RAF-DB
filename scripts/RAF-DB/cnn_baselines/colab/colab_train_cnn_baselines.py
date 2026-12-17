"""Colab 批量训练 EfficientFace / MobileNetV3（非 YOLO 对照），数据与 YOLO 裁脸分类完全相同。

数据: 与 two_stage 的 YOLO 分类器同一个 zip（rafdb_detcrop_m20_224.zip，WiderFace 检测器裁脸，224，
统一划分 v1，只有 train/val）。所以和 YOLO 结果比较时，唯一的差别是模型和训练配方。
test 不上传 Colab：导出 best.pt 后在本机用 eval_cnn_baselines.py 对 test 只跑一次。

用法（文件都放在同一个文件夹，例如 /content/rafdb_cnn/，不需要挂载 Google Drive）:
    !python /content/rafdb_cnn/colab_train_cnn_baselines.py             # 跑默认任务
    !python /content/rafdb_cnn/colab_train_cnn_baselines.py --list      # 看进度
    !python /content/rafdb_cnn/colab_train_cnn_baselines.py --runs ef_in1k_s1 mnv3l_s1   # 指定任务
同一文件夹需要: 本脚本、cnn_models.py、rafdb_detcrop_m20_224.zip；
可选: Pretrained_EfficientFace.tar（MS-Celeb-1M 预训练的 EfficientFace）。官方仓库没有公开 MS-Celeb 预训练的 EfficientFace（只公开了 MS-Celeb 的 ResNet-18/50 和已在 RAF-DB 上训练好的 EfficientFace），所以这一项默认不跑；只有自己拿到这种权重时才用。

特点:
  - 每个 epoch 存 last.pt，重新运行同一命令会续训；已完成的任务跳过。
    ROOT 在 Google Drive 上时，last.pt / best.pt 默认写 VM 本地盘 /content/ckpt/（2026-12-05 起）:
    CLIP ViT-B/16 的 last.pt 有 1.3 GB，每个 epoch 往 Drive 写一次，第八轮有一个任务因此多花了约 8 小时。
    代价: 断线后正在跑的那个任务从头开始（已完成的任务不受影响）。--ckpt-on-root 恢复旧做法。
  - 按 val accuracy 选 best.pt（与 Ultralytics 按 val top1 选模型一致），patience 后早停。
  - 每个任务结束把 best.pt / history.csv / config.json 复制到 ROOT/export/，并更新 export/summary.json。
  - 不挂 Drive 时 VM 回收会清空 /content，每完成一个任务就下载一次 export。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]  # Colab: cnn_models.py 在同一文件夹；本机: 在上一级

DEFAULT_ROOT = HERE
DATA_ZIP_NAME = "rafdb_detcrop_m20_224.zip"
EXPECTED_ZIP_BYTES = 205412523  # 与 two_stage/colab 的 zip 相同
EXPECTED_ZIP_MD5 = "0f64c7dc2f9c8d5c19645c818085b119"
DATA_DIR_NAME = "rafdb_detcrop_m20_224"
LOCAL_DATA_ROOT = Path("/content/data")
LOCAL_CKPT_ROOT = Path("/content/ckpt")  # ROOT 在 Drive 上时，每个 epoch 的 checkpoint 写这里（VM 本地盘）
MSCELEB_NAME = "Pretrained_EfficientFace.tar"

# 统一配方（L4 22GB）。batch 256 + AMP 实测峰值显存: EfficientFace 3.2GB，MobileNetV3-L 5.6GB，-S 2.2GB。
# 显存不是瓶颈；不再加大 batch 是因为 train 只有 11045 张，256 时每个 epoch 只有 43 步，再大步数太少、泛化变差。
# 想试更大 batch 用 --batch 512（lr 按线性缩放自动调整）。
RECIPES: dict[str, dict] = {
    # 第一轮（2026-11-05）: 基础增强。结果: 训练集 0.99 / val 0.78–0.80，过拟合严重。
    "base": dict(epochs=100, patience=20, batch=256, lr=1e-3, min_lr_ratio=0.01, warmup_epochs=3,
                 weight_decay=0.05, label_smoothing=0.1, amp=True,
                 aug="basic", erasing=0.25, mix_prob=0.0, ema=0.0),
    # 第二轮: 加强正则化。
    #   RandAugment(2, 9) + 更大的随机裁剪范围 + RandomErasing 0.4
    #   每个 batch 以 0.5 的概率做 mixup(α=0.2) 或 cutmix(α=1.0)（各一半）
    #   权重 EMA（decay 0.999，前期按 1-exp(-t/500) 预热；Ultralytics 训练也用 EMA）
    #   batch 128: 更新步数翻倍（每 epoch 86 步）。显存不是限制，见上面的实测。
    #   正则更强，收敛更慢: epochs 150、patience 30
    "aug": dict(epochs=150, patience=30, batch=128, lr=7e-4, min_lr_ratio=0.01, warmup_epochs=5,
                weight_decay=0.05, label_smoothing=0.1, amp=True,
                aug="randaugment", erasing=0.4, mix_prob=0.5, mixup_alpha=0.2, cutmix_alpha=1.0,
                ema=0.999, ema_tau=500),
    # 第三轮（大模型）: 与 aug 相同，只把 lr 降到 2e-4。ResNet-50 / ConvNeXt-Tiny 参数多，
    # 微调时 lr 太大容易破坏预训练特征（常见微调 lr 在 1e-4 量级）。没有做 lr 搜索。
    "aug_ft": dict(epochs=150, patience=30, batch=128, lr=2e-4, min_lr_ratio=0.01, warmup_epochs=5,
                   weight_decay=0.05, label_smoothing=0.1, amp=True,
                   aug="randaugment", erasing=0.4, mix_prob=0.5, mixup_alpha=0.2, cutmix_alpha=1.0,
                   ema=0.999, ema_tau=500),
    # 第六轮 CLIP ViT-B/16 微调: 增强和 aug_ft 相同；ViT 微调的常见做法是逐层学习率衰减（越靠近输入 lr 越小，
    # 保住预训练特征）+ 梯度裁剪。lr 是分类头的；第 12 个 block 1.1e-4，第 6 个约 2e-5，输入嵌入约 3e-6。
    # ViT 微调收敛快，epochs 50、patience 15。没有做 lr 搜索。
    "clip_ft": dict(epochs=50, patience=15, batch=128, lr=1.5e-4, layer_decay=0.75, clip_grad=1.0,
                    min_lr_ratio=0.01, warmup_epochs=3, weight_decay=0.05, label_smoothing=0.1, amp=True,
                    aug="randaugment", erasing=0.4, mix_prob=0.5, mixup_alpha=0.2, cutmix_alpha=1.0,
                    ema=0.999, ema_tau=500),
}
# 第七轮: 分辨率对照。和 aug_ft 完全相同，只把输入从 224 放大到 320。裁脸数据本身是 224（大多数脸在原图里只有
# 130 px 左右，224 已经是放大过的），所以这里多出来的不是新信息，而是网络里每一层特征图都更大（ConvNeXt 的特征图
# 从 56/28/14/7 变成 80/40/20/10）。和 one-step 加 P2 检测层检验的是同一个问题。
# 本机实测 ConvNeXt-T 在 320、batch 128、AMP 下显存约 15.5 GB，L4 放得下，batch 不用改。
RECIPES["aug_ft_r320"] = {**RECIPES["aug_ft"], "img_size": 320}

# 第八轮（2026-12-05 起）: 针对 fear / disgust 的三个 CLIP 配方，其余和 clip_ft 完全相同。
# 起因见 benchmark_results/RAF-DB/error_analysis/fear_disgust/README.md: 训练集 fear 有 50% 是黑白照片（全体只有 15%），
# 模型学到了一点“黑白 → fear”“黑白 → 不是 disgust”；fear / disgust 都是 precision 高、recall 低。
#   gray_p: 读图后、做其他增强之前，以这个概率把图转成灰度（按类别给，或所有类一个值）。
#     clip_ft_gray20  所有类 0.2: 常见的随机灰度增强。各类黑白比例变成 27–40%，fear 60%，相关性减弱但没消除。
#     clip_ft_graybal 按类给概率，让每一类的黑白比例都等于 fear 的 49.8%: p = (0.498 - g) / (1 - g)，
#                     g 是该类训练集里黑白图的比例（2026-12-05 在本机按原图统计，见 GRAY_SHARE_TRAIN）。
#                     这样“是不是黑白”和类别无关，捷径在期望上完全消除；代价是约一半训练图是灰度。
#   logit_adjust_tau: 训练时把 logits 加上 tau * log(类别先验) 再算交叉熵（logit adjustment, Menon et al. 2021），
#     推理时用原始 logits，相当于把类别不均衡的影响从模型里拿掉。tau=1，先验按训练集张数。和两阶段里在 val 上
#     选的按类偏置（推理时加偏置）是同一个方向，但是在训练时做。
GRAY_SHARE_TRAIN = {"surprise": 0.1154, "fear": 0.4980, "disgust": 0.1380, "happiness": 0.0892,
                    "sadness": 0.2472, "anger": 0.2236, "neutral": 0.1567}
_GRAY_TARGET = max(GRAY_SHARE_TRAIN.values())
GRAY_BAL_P = {c: round((_GRAY_TARGET - g) / (1 - g), 4) for c, g in GRAY_SHARE_TRAIN.items()}
RECIPES["clip_ft_gray20"] = {**RECIPES["clip_ft"], "gray_p": 0.2}
RECIPES["clip_ft_graybal"] = {**RECIPES["clip_ft"], "gray_p": GRAY_BAL_P}
RECIPES["clip_ft_la"] = {**RECIPES["clip_ft"], "logit_adjust_tau": 1.0}

# 第九轮（2026-12-05 起）: 知识蒸馏。老师是第八轮按 val 选出的固定组合 CLIP gray20 ×3（3 个 seed 概率取平均，
# 两阶段 val 0.9070 / test 0.9126），推理要跑 3 个 ViT-B/16。学生是单个模型，配方 = 各自已有的基线配方 + 蒸馏，
# 和基线的 3 个 seed 按 seed 成对比较，所以除了蒸馏以外什么都不改:
#   clipb16_kd  CLIP ViT-B/16，基线 clip_ft_gray20（clipb16_ftgray20_s0–s2）: 同结构，目标是 1 个模型拿到 ×3 的准确率
#   cnxt22k_kd  ConvNeXt-T 22k，基线 aug_ft（cnxt22k_augft_s0–s2）: 中等大小
#   mnv3l_kd    MobileNetV3-L，基线 aug（mnv3l_aug_s0–s2）: 轻量，看能不能接近实时用的 YOLO11s 速度且更准
# 做法（事先定好，不调）: 老师在同一个增强后（含 mixup / cutmix）的 batch 上在线前向，3 个老师的 softmax(z/T) 取平均；
#   loss = (1 - alpha) * 原来的交叉熵（标签平滑、mix 软标签照旧） + alpha * T^2 * CE(老师软概率, softmax(学生/T))
#   alpha 0.7、T 2.0（Hinton 等 2015 的常见取值）。老师的归一化参数从它的 checkpoint 里读，学生的输入先还原再换归一化。
# 老师文件: ROOT/export/ 下第八轮导出的 rafdb_detcrop_m20_224_clipb16_ftgray20_s{0,1,2}_best.pt（Drive 上本来就有），
#   找不到时再找 ROOT 的上一级 teachers/ 文件夹。
KD_TEACHERS_GRAY20X3 = ["clipb16_ftgray20_s0", "clipb16_ftgray20_s1", "clipb16_ftgray20_s2"]
_KD = {"kd_teachers": KD_TEACHERS_GRAY20X3, "kd_alpha": 0.7, "kd_T": 2.0}
RECIPES["clip_ft_gray20_kd"] = {**RECIPES["clip_ft_gray20"], **_KD}
RECIPES["aug_ft_kd"] = {**RECIPES["aug_ft"], **_KD}
RECIPES["aug_kd"] = {**RECIPES["aug"], **_KD}
EXPORT_PREFIX = "rafdb_detcrop_m20_224_"


def find_teacher(root: Path, name: str) -> Path | None:
    for d in (root / "export", root.parent / "teachers"):
        p = d / f"{EXPORT_PREFIX}{name}_best.pt"
        if p.exists():
            return p
    return None

# 任务表: 名字 -> (arch, init, seed, 配方)
RUNS: dict[str, tuple[str, str, int, str]] = {
    "ef_in1k_s0": ("efficientface", "imagenet", 0, "base"),
    "mnv3l_s0": ("mobilenet_v3_large", "imagenet", 0, "base"),
    "mnv3s_s0": ("mobilenet_v3_small", "imagenet", 0, "base"),
    "ef_in1k_aug_s0": ("efficientface", "imagenet", 0, "aug"),
    "mnv3l_aug_s0": ("mobilenet_v3_large", "imagenet", 0, "aug"),
    "mnv3s_aug_s0": ("mobilenet_v3_small", "imagenet", 0, "aug"),
    # 可选: 另外的 seed，用来看波动
    "mnv3l_aug_s1": ("mobilenet_v3_large", "imagenet", 1, "aug"),
    "mnv3l_aug_s2": ("mobilenet_v3_large", "imagenet", 2, "aug"),
    # 可选: 更大的 ImageNet 预训练 CNN（7 类输出时参数量 4.0M / 23.5M / 27.8M）
    "effb0_aug_s0": ("efficientnet_b0", "imagenet", 0, "aug"),
    "r50_augft_s0": ("resnet50", "imagenet", 0, "aug_ft"),
    "cnxt_augft_s0": ("convnext_tiny", "imagenet", 0, "aug_ft"),
    # 可选: 第三轮里 val 最好的两个大 CNN 的另外两个 seed，看领先 y11s 是否稳定
    "r50_augft_s1": ("resnet50", "imagenet", 1, "aug_ft"),
    "cnxt_augft_s1": ("convnext_tiny", "imagenet", 1, "aug_ft"),
    "r50_augft_s2": ("resnet50", "imagenet", 2, "aug_ft"),
    "cnxt_augft_s2": ("convnext_tiny", "imagenet", 2, "aug_ft"),
    # 第五轮（第 6 组）: 换更好的预训练权重 / 更大的 ConvNeXt，配方不变（aug_ft）。
    #   cnxt22k = ConvNeXt-T + ImageNet-22k 权重（结构和 cnxt_augft 完全相同，只换权重）
    #   cnxts   = ConvNeXt-S（50M 参数，ImageNet-1k）；cnxts22k = ConvNeXt-S + ImageNet-22k
    "cnxt22k_augft_s0": ("convnext_tiny", "in22k", 0, "aug_ft"),
    "cnxts22k_augft_s0": ("convnext_small", "in22k", 0, "aug_ft"),
    "cnxts_augft_s0": ("convnext_small", "imagenet", 0, "aug_ft"),
    "cnxt22k_augft_s1": ("convnext_tiny", "in22k", 1, "aug_ft"),
    "cnxt22k_augft_s2": ("convnext_tiny", "in22k", 2, "aug_ft"),
    # 第六轮（第 7、8 组）: ConvNeXt-S 22k 补 seed（第五轮的单模型第一只有 1 个 seed）、ConvNeXt-B 22k、CLIP ViT-B/16
    "cnxts22k_augft_s1": ("convnext_small", "in22k", 1, "aug_ft"),
    "cnxts22k_augft_s2": ("convnext_small", "in22k", 2, "aug_ft"),
    "cnxtb22k_augft_s0": ("convnext_base", "in22k", 0, "aug_ft"),
    "clipb16_ft_s0": ("clip_vit_b16", "clip", 0, "clip_ft"),
    # 第七轮: CLIP 是第六轮按 val 选出的单模型第一（val 0.886 / test 0.894），也是集成里权重最大的成员，但只有 1 个 seed，
    # 而且 val 曲线起伏大（0.872–0.886）。补 2 个 seed 看领先是否稳定。
    "clipb16_ft_s1": ("clip_vit_b16", "clip", 1, "clip_ft"),
    "clipb16_ft_s2": ("clip_vit_b16", "clip", 2, "clip_ft"),
    # 第七轮: 分辨率对照（配方 aug_ft_r320，见上）。和 cnxt22k_augft_s0–s2（224）比
    "cnxt22k_augft320_s0": ("convnext_tiny", "in22k", 0, "aug_ft_r320"),
    "cnxt22k_augft320_s1": ("convnext_tiny", "in22k", 1, "aug_ft_r320"),
    # 第八轮: 灰度增强（两种）和 logit adjustment，各 3 个 seed，和 clipb16_ft_s0–s2 按 seed 成对比较
    "clipb16_ftgraybal_s0": ("clip_vit_b16", "clip", 0, "clip_ft_graybal"),
    "clipb16_ftgraybal_s1": ("clip_vit_b16", "clip", 1, "clip_ft_graybal"),
    "clipb16_ftgraybal_s2": ("clip_vit_b16", "clip", 2, "clip_ft_graybal"),
    "clipb16_ftgray20_s0": ("clip_vit_b16", "clip", 0, "clip_ft_gray20"),
    "clipb16_ftgray20_s1": ("clip_vit_b16", "clip", 1, "clip_ft_gray20"),
    "clipb16_ftgray20_s2": ("clip_vit_b16", "clip", 2, "clip_ft_gray20"),
    "clipb16_ftla_s0": ("clip_vit_b16", "clip", 0, "clip_ft_la"),
    "clipb16_ftla_s1": ("clip_vit_b16", "clip", 1, "clip_ft_la"),
    "clipb16_ftla_s2": ("clip_vit_b16", "clip", 2, "clip_ft_la"),
    # 第八轮: ConvNeXt-B 22k 补 2 个 seed（第六轮只有 s0，mean-class 是单模型里最高的一批）
    "cnxtb22k_augft_s1": ("convnext_base", "in22k", 1, "aug_ft"),
    "cnxtb22k_augft_s2": ("convnext_base", "in22k", 2, "aug_ft"),
    # 第九轮: 蒸馏 CLIP gray20 ×3 到单个模型（配方见 RECIPES 里第九轮的说明），每种学生 3 个 seed，和基线按 seed 成对
    "clipb16_kd_s0": ("clip_vit_b16", "clip", 0, "clip_ft_gray20_kd"),
    "clipb16_kd_s1": ("clip_vit_b16", "clip", 1, "clip_ft_gray20_kd"),
    "clipb16_kd_s2": ("clip_vit_b16", "clip", 2, "clip_ft_gray20_kd"),
    "cnxt22k_kd_s0": ("convnext_tiny", "in22k", 0, "aug_ft_kd"),
    "cnxt22k_kd_s1": ("convnext_tiny", "in22k", 1, "aug_ft_kd"),
    "cnxt22k_kd_s2": ("convnext_tiny", "in22k", 2, "aug_ft_kd"),
    "mnv3l_kd_s0": ("mobilenet_v3_large", "imagenet", 0, "aug_kd"),
    "mnv3l_kd_s1": ("mobilenet_v3_large", "imagenet", 1, "aug_kd"),
    "mnv3l_kd_s2": ("mobilenet_v3_large", "imagenet", 2, "aug_kd"),
    "ef_in1k_s1": ("efficientface", "imagenet", 1, "base"),
    "ef_in1k_s2": ("efficientface", "imagenet", 2, "base"),
    "mnv3l_s1": ("mobilenet_v3_large", "imagenet", 1, "base"),
    "mnv3l_s2": ("mobilenet_v3_large", "imagenet", 2, "base"),
    # 可选: 需要同文件夹里有 Pretrained_EfficientFace.tar（官方未公开，默认不跑）
    "ef_msceleb_s0": ("efficientface", "msceleb", 0, "base"),
}
# 第一轮 3 个已完成（重新运行时自动跳过）；第二轮跑 aug 版本
DEFAULT_RUNS = ["ef_in1k_s0", "mnv3l_s0", "mnv3s_s0", "ef_in1k_aug_s0", "mnv3l_aug_s0", "mnv3s_aug_s0"]


class NonFiniteLoss(RuntimeError):
    """AMP fp16 下训练 loss 出现 NaN/inf。"""


# ---------------------------------------------------------------- 数据
def ensure_data(root: Path, local_root: Path) -> Path:
    data_dir = local_root / DATA_DIR_NAME
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        return data_dir
    src = root / DATA_ZIP_NAME
    if not src.exists():
        raise SystemExit(f"找不到数据 zip: {src}（把 {DATA_ZIP_NAME} 上传到和脚本同一个文件夹）")
    size = src.stat().st_size
    if size != EXPECTED_ZIP_BYTES:
        raise SystemExit(f"{src} 大小是 {size} 字节，应为 {EXPECTED_ZIP_BYTES}（MD5 {EXPECTED_ZIP_MD5}）。\n"
                         "多半是上传还没完成或中途失败: 等文件面板底部的上传进度条走完，或删掉重新上传。")
    local_root.mkdir(parents=True, exist_ok=True)
    local_zip = local_root / DATA_ZIP_NAME
    t = time.time()
    shutil.copy(src, local_zip)
    try:
        with zipfile.ZipFile(local_zip) as zf:
            zf.extractall(local_root)
    finally:
        local_zip.unlink(missing_ok=True)
    expected = json.loads((data_dir / "bundle_check.json").read_text(encoding="utf-8"))
    for split, classes in expected["counts"].items():
        for cls, n in classes.items():
            got = len(list((data_dir / split / cls).glob("*.jpg")))
            if got != n:
                raise SystemExit(f"数据不完整: {split}/{cls} 有 {got} 张，应为 {n}")
    print(f"data ready at {data_dir} ({time.time() - t:.0f}s)")
    return data_dir


def list_samples(data_dir: Path, split: str) -> list[tuple[str, int]]:
    from cnn_models import CLASS_NAMES
    out = []
    for idx, cls in enumerate(CLASS_NAMES):
        out += [(str(p), idx) for p in sorted((data_dir / split / cls).glob("*.jpg"))]
    if not out:
        raise SystemExit(f"{data_dir / split} 里没有图片")
    return out


class ImageListDataset:
    """gray_p: None，或每个类别下标转灰度的概率（list，按 CLASS_NAMES 顺序）。只给训练集用。"""

    def __init__(self, samples, transform, gray_p: list[float] | None = None):
        self.samples, self.transform, self.gray_p = samples, transform, gray_p

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        from PIL import Image
        path, label = self.samples[i]
        with Image.open(path) as im:
            im = im.convert("RGB")
            # 在其他增强之前转灰度；RandAugment 的各个操作对三个通道相同的图不会再引入颜色
            if self.gray_p is not None and random.random() < self.gray_p[label]:
                im = im.convert("L").convert("RGB")
            return self.transform(im), label


def gray_probs(recipe: dict) -> list[float] | None:
    """配方里的 gray_p（一个数或 {类名: 概率}）-> 按 CLASS_NAMES 顺序的 list；没有就是 None。"""
    from cnn_models import CLASS_NAMES
    gp = recipe.get("gray_p")
    if gp is None:
        return None
    if isinstance(gp, dict):
        assert set(gp) == set(CLASS_NAMES), gp
        return [float(gp[c]) for c in CLASS_NAMES]
    return [float(gp)] * len(CLASS_NAMES)


def build_transforms(recipe: dict, mean, std):
    from torchvision import transforms as T
    from cnn_models import IMG_SIZE as DEFAULT_SIZE
    IMG_SIZE = recipe.get("img_size", DEFAULT_SIZE)  # noqa: N806（只有分辨率对照的配方改它）
    if recipe["aug"] == "basic":
        geo = [T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(),
               T.RandomRotation(10), T.ColorJitter(0.2, 0.2, 0.2)]
        erase_scale = (0.02, 0.2)
    elif recipe["aug"] == "randaugment":
        geo = [T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.85, 1.15)), T.RandomHorizontalFlip(),
               T.RandAugment(num_ops=2, magnitude=9)]
        erase_scale = (0.02, 0.25)
    else:
        raise ValueError(recipe["aug"])
    train = T.Compose([*geo, T.ToTensor(), T.Normalize(mean, std),
                       T.RandomErasing(p=recipe["erasing"], scale=erase_scale)])
    evaluate = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(mean, std)])
    return train, evaluate


# ---------------------------------------------------------------- 训练
def soft_targets(y, n_cls: int, smoothing: float):
    import torch.nn.functional as F
    return F.one_hot(y, n_cls).float() * (1 - smoothing) + smoothing / n_cls


def mix_batch(x, t, recipe: dict):
    """以 mix_prob 的概率做 mixup 或 cutmix（各一半），返回混合后的图和软标签。"""
    import torch
    if random.random() >= recipe.get("mix_prob", 0.0):
        return x, t
    perm = torch.randperm(x.size(0), device=x.device)
    if random.random() < 0.5:
        lam = random.betavariate(recipe["mixup_alpha"], recipe["mixup_alpha"])
        x = lam * x + (1 - lam) * x[perm]
    else:
        lam = random.betavariate(recipe["cutmix_alpha"], recipe["cutmix_alpha"])
        h, w = x.shape[2], x.shape[3]
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = random.randrange(h), random.randrange(w)
        y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    return x, lam * t + (1 - lam) * t[perm]


class ModelEMA:
    """权重滑动平均（含 BN 统计量），decay 前期按 1-exp(-t/tau) 预热。"""

    def __init__(self, model, decay: float, tau: float):
        import copy
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    def update(self, model) -> None:
        import torch
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        with torch.no_grad():
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
                else:
                    v.copy_(msd[k])


NO_DECAY_NAMES = ("class_embedding", "positional_embedding")  # ViT 的 cls token 和位置嵌入


def param_groups(model, recipe: dict) -> list[dict]:
    """偏置、归一化层（ndim <= 1）和 ViT 的位置嵌入不加 weight decay。
    配方里有 layer_decay 且模型有 lr_layer_id（CLIPViT）时，按层把 lr 乘上 layer_decay ** (最高层 - 该层)。
    其余模型和之前完全一样: 两组，lr 相同。"""
    use_ld = "layer_decay" in recipe and hasattr(model, "lr_layer_id")
    groups: dict = {}
    for name, p in model.named_parameters():
        wd = 0.0 if p.ndim <= 1 or name.endswith(NO_DECAY_NAMES) else recipe["weight_decay"]
        if use_ld:
            top = len(model.visual.transformer.resblocks) + 1
            scale = recipe["layer_decay"] ** (top - model.lr_layer_id(name))
        else:
            scale = 1.0
        g = groups.setdefault((wd, scale), {"params": [], "weight_decay": wd, "lr": recipe["lr"] * scale})
        g["params"].append(p)
    return list(groups.values())


def seed_all(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, amp: bool) -> dict:
    import torch
    from cnn_models import CLASS_NAMES
    model.eval()
    n = len(CLASS_NAMES)
    cm = [[0] * n for _ in range(n)]
    preds = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, enabled=amp):
                p = model(x).argmax(1).cpu().tolist()
            for t, q in zip(y.tolist(), p):
                cm[t][q] += 1
            preds += p
    total = sum(map(sum, cm))
    per = {CLASS_NAMES[i]: cm[i][i] / max(1, sum(cm[i])) for i in range(n)}
    return {"accuracy": sum(cm[i][i] for i in range(n)) / max(1, total),
            "mean_class_accuracy": sum(per.values()) / n, "per_class_accuracy": per,
            "confusion_matrix_rows_true_cols_pred": cm, "predictions": preds}


def load_teachers(root: Path, recipe: dict, s_mean, s_std, device) -> list:
    """蒸馏的老师: [(模型, 学生归一化 -> 老师归一化 的 scale, shift)]。老师固定不训练（eval，不求梯度）。"""
    import torch
    from cnn_models import load_exported
    out = []
    sm = torch.tensor(s_mean, device=device).view(1, 3, 1, 1)
    ss = torch.tensor(s_std, device=device).view(1, 3, 1, 1)
    for t in recipe["kd_teachers"]:
        p = find_teacher(root, t)
        if p is None:
            raise SystemExit(f"找不到蒸馏的老师 {EXPORT_PREFIX}{t}_best.pt（在 {root / 'export'} 或 {root.parent / 'teachers'}）")
        m, ck = load_exported(p, device)
        m = m.to(memory_format=torch.channels_last).eval()
        for q in m.parameters():
            q.requires_grad_(False)
        if ck.get("img_size", 224) != 224:
            raise SystemExit(f"老师 {t} 的输入尺寸是 {ck.get('img_size')}，只支持 224")
        tm = torch.tensor(ck["mean"], device=device).view(1, 3, 1, 1)
        ts = torch.tensor(ck["std"], device=device).view(1, 3, 1, 1)
        # x_t = (x_s * ss + sm - tm) / ts = x_s * scale + shift
        out.append((m, ss / ts, (sm - tm) / ts))
        print(f"  teacher {t}: {p} (val acc {ck.get('val_accuracy')})", flush=True)
    return out


def teacher_probs(teachers: list, x, T: float, amp: bool):
    """各老师 softmax(z / T) 取平均。"""
    import torch
    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=amp):
        ps = [torch.softmax(m(x * scale + shift).float() / T, dim=1) for m, scale, shift in teachers]
    return torch.stack(ps).mean(0)


def train_one(root: Path, data_dir: Path, name: str, workers: int, recipe: dict, limit: int | None,
              ckpt_root: Path | None = None) -> None:
    import torch
    from torch.utils.data import DataLoader
    from cnn_models import CLASS_NAMES, IMG_SIZE, build_model, norm_stats

    arch, init, seed, recipe_name = RUNS[name]
    rdir = root / "runs" / name
    rdir.mkdir(parents=True, exist_ok=True)
    # last.pt / best.pt 放 cdir；config / history / DONE / export 仍写 rdir（ROOT 下）
    cdir = ckpt_root / name if ckpt_root is not None else rdir
    cdir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 出现过 NaN 的任务会留下 AMP_DISABLED 标记，之后（包括断线续训）一直用 fp32
    amp = recipe["amp"] and device.type == "cuda" and not (rdir / "AMP_DISABLED").exists()
    seed_all(seed)
    torch.backends.cudnn.benchmark = True  # 速度优先；结果不保证逐位可复现

    model, init_info = build_model(arch, init, msceleb_path=root / MSCELEB_NAME)
    print(f"[{name}] {arch} init={init} recipe={recipe_name} batch={recipe['batch']} lr={recipe['lr']:g} {json.dumps({k: v for k, v in init_info.items() if k != 'not_loaded'})}",
          flush=True)
    model = model.to(device).to(memory_format=torch.channels_last)

    mean, std = norm_stats(arch)
    train_tf, eval_tf = build_transforms(recipe, mean, std)
    train_s, val_s = list_samples(data_dir, "train"), list_samples(data_dir, "val")
    if limit:  # 仅调试
        random.Random(0).shuffle(train_s)
        random.Random(0).shuffle(val_s)
        train_s, val_s = train_s[:limit], val_s[: max(64, limit // 4)]
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    gp = gray_probs(recipe)
    train_loader = DataLoader(ImageListDataset(train_s, train_tf, gp), batch_size=recipe["batch"], shuffle=True,
                              drop_last=True, generator=g, **kw)  # drop_last: modulator 里有 BatchNorm1d
    val_loader = DataLoader(ImageListDataset(val_s, eval_tf), batch_size=recipe["batch"], shuffle=False, **kw)

    opt = torch.optim.AdamW(param_groups(model, recipe), lr=recipe["lr"])
    steps_per_epoch = len(train_loader)
    total, warm = recipe["epochs"] * steps_per_epoch, recipe["warmup_epochs"] * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return recipe["min_lr_ratio"] + (1 - recipe["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = ModelEMA(model, recipe["ema"], recipe["ema_tau"]) if recipe.get("ema") else None
    n_cls = len(CLASS_NAMES)
    # logit adjustment: 训练时 logits + tau * log(先验)，先验按（本次用到的）训练集张数；推理时不加
    counts = [sum(1 for _, y in train_s if y == k) for k in range(n_cls)]
    tau = recipe.get("logit_adjust_tau", 0.0)
    log_prior = torch.log(torch.tensor(counts, dtype=torch.float32).clamp(min=1) / sum(counts)).to(device)
    teachers = load_teachers(root, recipe, mean, std, device) if recipe.get("kd_teachers") else None
    kd_alpha, kd_T = recipe.get("kd_alpha", 0.0), recipe.get("kd_T", 1.0)

    state = {"epoch": -1, "best_acc": -1.0, "best_epoch": -1, "history": []}
    last = cdir / "last.pt"
    # 旧版把 last.pt 写在 ROOT/runs/<任务>/；本地没有时从那里接着训（只读，不再往那里写）
    resume_from = last if last.exists() else (rdir / "last.pt" if (rdir / "last.pt").exists() else None)
    if resume_from is not None:
        ck = torch.load(resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None:
            ema.ema.load_state_dict(ck["ema"])
            ema.updates = ck["ema_updates"]
        state = ck["state"]
        print(f"[{name}] resume after epoch {state['epoch']} (best {state['best_acc']:.4f} @ {state['best_epoch']}) from {resume_from}")
        if resume_from != last and (rdir / "best.pt").exists() and not (cdir / "best.pt").exists():
            shutil.copy(rdir / "best.pt", cdir / "best.pt")

    meta = {"arch": arch, "init": init, "seed": seed, "recipe_name": recipe_name, "class_names": CLASS_NAMES, "img_size": recipe.get("img_size", IMG_SIZE),
            "mean": mean, "std": std, "recipe": recipe, "init_info": init_info,
            "data": DATA_DIR_NAME, "num_train": len(train_s), "num_val": len(val_s),
            "amp_used": amp, "amp_fallback_fp32": bool(recipe["amp"] and not amp and device.type == "cuda"),
            "gray_p_per_class": gp, "logit_adjust_tau": tau, "train_class_counts": counts}
    (rdir / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    t0 = time.time()
    for epoch in range(state["epoch"] + 1, recipe["epochs"]):
        if epoch - state["best_epoch"] > recipe["patience"] and state["best_epoch"] >= 0:
            print(f"[{name}] early stop at epoch {epoch} (no improvement for {recipe['patience']} epochs)")
            break
        model.train()
        te = time.time()
        loss_sum = correct = seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            x, t = mix_batch(x, soft_targets(y, n_cls, recipe["label_smoothing"]), recipe)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(x)
            # 软标签交叉熵；不做 mix 时与 CrossEntropyLoss(label_smoothing) 完全相同
            logits = out.float() + tau * log_prior if tau else out.float()
            loss = -(t * torch.log_softmax(logits, dim=1)).sum(1).mean()
            if teachers is not None:  # 蒸馏: 老师看的是同一个增强后的 batch
                pt = teacher_probs(teachers, x, kd_T, amp)
                kd = -(pt * torch.log_softmax(out.float() / kd_T, dim=1)).sum(1).mean() * kd_T ** 2
                loss = (1 - kd_alpha) * loss + kd_alpha * kd
            if not torch.isfinite(loss):
                # 前向出现 NaN 时 BN 的 running 统计量已被污染，继续训练只会得到常数预测。立即停止这个 epoch，
                # 不覆盖上一个 epoch 的 last.pt；main() 会从 last.pt 改用 fp32 续训。
                # （本机 GTX 1660S 的 cuDNN fp16 卷积在 ResNet-50 / EfficientNet-B0 上会间歇性出这个问题）
                if not amp:
                    raise SystemExit(f"[{name}] epoch {epoch} fp32 下 loss 仍非有限值，停止此任务")
                (rdir / "AMP_DISABLED").write_text(f"NaN at epoch {epoch}\n", encoding="utf-8")
                raise NonFiniteLoss(f"[{name}] epoch {epoch} AMP fp16 下 loss 非有限值")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if recipe.get("clip_grad"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["clip_grad"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += y.size(0)
        eval_model = ema.ema if ema is not None else model  # 有 EMA 时用 EMA 权重评估和保存
        val = evaluate(eval_model, val_loader, device, amp)
        row = {"epoch": epoch, "lr": max(g["lr"] for g in opt.param_groups), "train_loss": loss_sum / seen,
               "train_acc": correct / seen, "val_acc": val["accuracy"], "val_mean_class": val["mean_class_accuracy"],
               "seconds": round(time.time() - te, 1)}
        state["history"].append(row)
        improved = val["accuracy"] > state["best_acc"]
        if improved:
            state["best_acc"], state["best_epoch"] = val["accuracy"], epoch
            torch.save({**meta, "state_dict": eval_model.state_dict(), "epoch": epoch, "val_accuracy": val["accuracy"],
                        "val_mean_class_accuracy": val["mean_class_accuracy"]}, cdir / "best.pt")
        state["epoch"] = epoch
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state,
                    "ema": ema.ema.state_dict() if ema is not None else None,
                    "ema_updates": ema.updates if ema is not None else 0}, cdir / "last.tmp")
        os.replace(cdir / "last.tmp", last)  # 原子替换，断线时不会留下半个文件
        print(f"[{name}] ep {epoch:3d} loss {row['train_loss']:.4f} train {row['train_acc']:.4f} "
              f"val {row['val_acc']:.4f} mc {row['val_mean_class']:.4f} {row['seconds']}s{' *' if improved else ''}",
              flush=True)

    with (rdir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(state["history"][0]))
        w.writeheader()
        w.writerows(state["history"])
    info = {"name": name, "arch": arch, "init": init, "seed": seed, "recipe": recipe_name, "best_val_acc": round(state["best_acc"], 6),
            "best_epoch": state["best_epoch"], "epochs_run": len(state["history"]),
            "session_seconds": round(time.time() - t0)}
    export = root / "export"
    export.mkdir(parents=True, exist_ok=True)
    for src, suffix in [(cdir / "best.pt", "best.pt"), (rdir / "history.csv", "history.csv"), (rdir / "config.json", "config.json")]:
        shutil.copy(src, export / f"rafdb_detcrop_m20_224_{name}_{suffix}")
    (rdir / "DONE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if cdir != rdir:
        shutil.rmtree(cdir, ignore_errors=True)  # best.pt 已复制到 export；本地盘的 checkpoint 不再需要
    write_summary(root)
    print(f"[{name}] done: {info}", flush=True)


def write_summary(root: Path) -> None:
    rows = [json.loads((root / "runs" / n / "DONE.json").read_text(encoding="utf-8"))
            for n in RUNS if (root / "runs" / n / "DONE.json").exists()]
    (root / "export").mkdir(parents=True, exist_ok=True)
    (root / "export" / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def list_runs(root: Path, ckpt_root: Path | None = None) -> None:
    for name, (arch, init, seed, recipe_name) in RUNS.items():
        rdir = root / "runs" / name
        done = (rdir / "DONE.json").exists()
        hist, best = 0, None
        lasts = [p for p in ([ckpt_root / name / "last.pt"] if ckpt_root is not None else []) + [rdir / "last.pt"] if p.exists()]
        if lasts or done:
            if done:
                d = json.loads((rdir / "DONE.json").read_text(encoding="utf-8"))
                hist, best = d["epochs_run"], f"{d['best_val_acc']:.4f} @ {d['best_epoch']}"
            else:
                import torch
                st = torch.load(lasts[0], map_location="cpu", weights_only=False)["state"]
                hist, best = len(st["history"]), f"{st['best_acc']:.4f} @ {st['best_epoch']}"
        state = "DONE" if done else ("partial" if hist else "-")
        flag = "*" if name in DEFAULT_RUNS else " "
        print(f"{flag} {name:17s} {arch:20s} {init:9s} {recipe_name:7s} seed={seed} {state:8s} epochs={hist:3d} best_val_acc={best}")
    print("(* = 默认任务；ef_msceleb_s0 需要同文件夹里有 Pretrained_EfficientFace.tar)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="工作目录（默认: 脚本所在文件夹）")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, choices=list(RUNS))
    p.add_argument("--list", action="store_true")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    p.add_argument("--local-data", type=Path, default=LOCAL_DATA_ROOT, help="解压目标（本地盘）")
    p.add_argument("--batch", type=int, default=None, help="覆盖 batch（lr 按线性缩放）")
    p.add_argument("--epochs", type=int, default=None, help="仅调试用")
    p.add_argument("--limit", type=int, default=None, help="仅调试用: 只用前 N 张训练图")
    p.add_argument("--ckpt-dir", type=Path, default=None,
                   help=f"每个 epoch 的 last.pt / best.pt 放哪里。默认: ROOT 在 Google Drive 上时用 VM 本地盘 {LOCAL_CKPT_ROOT}"
                        "（大模型每个 epoch 往 Drive 写 1.3 GB 会卡住几个小时），否则放 ROOT/runs/<任务>/")
    p.add_argument("--ckpt-on-root", action="store_true",
                   help="照旧把 checkpoint 写在 ROOT/runs/<任务>/（断线后能接着训，但 ROOT 在 Drive 上时可能很慢）")
    args = p.parse_args()

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.ckpt_on_root:
        ckpt_root = None
    elif args.ckpt_dir is not None:
        ckpt_root = args.ckpt_dir.resolve()
    elif str(root).startswith("/content/drive"):
        ckpt_root = LOCAL_CKPT_ROOT
    else:
        ckpt_root = None
    print(f"ROOT = {root}")
    print(f"checkpoint 目录 = {ckpt_root if ckpt_root is not None else root / 'runs'}")
    if args.list:
        list_runs(root, ckpt_root)
        return
    import torch
    if not torch.cuda.is_available():
        print("警告: 没有检测到 GPU，Colab 里要把运行时类型改成 GPU")
    else:
        print("GPU:", torch.cuda.get_device_name(0),
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")

    def recipe_for(name: str) -> dict:
        base = RECIPES[RUNS[name][3]]
        recipe = dict(base)
        if args.batch:
            recipe["batch"] = args.batch
            recipe["lr"] = base["lr"] * args.batch / base["batch"]  # 线性缩放
        if args.epochs:
            recipe["epochs"] = args.epochs
            recipe["warmup_epochs"] = min(recipe["warmup_epochs"], max(1, args.epochs // 3))
        return recipe

    data_dir = ensure_data(root, args.local_data)
    for name in args.runs:
        if (root / "runs" / name / "DONE.json").exists():
            print(f"[{name}] already done, skip")
            continue
        if RUNS[name][1] == "msceleb" and not (root / MSCELEB_NAME).exists():
            print(f"[{name}] 跳过: 同文件夹里没有 {MSCELEB_NAME}（MS-Celeb 预训练的 EfficientFace，可选）")
            continue
        try:
            train_one(root, data_dir, name, args.workers, recipe_for(name), args.limit, ckpt_root)
            continue
        except NonFiniteLoss as e:
            print(f"{e}；从上一个 last.pt 改用 fp32 续训（AMP 关闭，会慢一些）", flush=True)
        train_one(root, data_dir, name, args.workers, recipe_for(name), args.limit, ckpt_root)  # 在 except 外重试，释放旧模型显存
    list_runs(root, ckpt_root)


if __name__ == "__main__":
    main()
