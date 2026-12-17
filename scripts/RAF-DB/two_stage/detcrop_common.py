"""真两阶段（WiderFace 检测 -> 裁脸 -> 表情分类）的共用函数。

数据生成、benchmark、摄像头 demo 都用这里的裁剪函数，保证训练和推理的裁法完全一致。
benchmark 和 demo 也共用这里的 Classifier（Ultralytics 分类模型，或一个/多个 cnn_baselines 导出的模型取平均）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
COMMON_DIR = PACKAGE_ROOT / "scripts" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from rafdb_protocol import CLASS_NAMES, load_paths, load_split  # noqa: E402,F401

DEFAULT_DETECTOR = PACKAGE_ROOT / "models" / "WiderFace" / "widerface_yolov8n_300_for_rafdb_detector.pt"
CNN_DIR = PACKAGE_ROOT / "scripts" / "RAF-DB" / "cnn_baselines"

# 裁脸参数 v1（训练数据和推理共用）
CROP_SIZE = 224          # 输出正方形边长
CROP_MARGIN = 0.20       # 以检测框长边为基准，每边外扩 20%
DET_IMGSZ = 640
DET_CONF = 0.05          # 生成数据时保留的最低置信度；benchmark 可再提高阈值
DET_MAX_DET = 20
MATCH_IOU = 0.40         # 训练数据: 与官方框 IoU >= 此值的检测框才算"检到了被标注的那张脸"


def read_official_bbox(bbox_dir: Path, image_name: str) -> tuple[float, float, float, float]:
    """官方 boundingbox 文件: x1 y1 x2 y2。"""
    path = bbox_dir / image_name.replace(".jpg", "_boundingbox.txt")
    values = [float(v) for v in path.read_text(encoding="utf-8").split()]
    if len(values) != 4:
        raise ValueError(f"Unexpected bbox format: {path}")
    return tuple(values)  # type: ignore[return-value]


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def square_crop_box(box, image_w: int, image_h: int, margin: float = CROP_MARGIN) -> tuple[int, int, int, int]:
    """以框中心为中心、长边*(1+2*margin) 为边长取正方形；超出图像时先平移回图内，图像本身不够大时再截断。"""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * margin)
    side = max(side, 2.0)
    nx1, ny1 = cx - side / 2.0, cy - side / 2.0
    nx2, ny2 = nx1 + side, ny1 + side
    # 平移回图内
    if nx1 < 0:
        nx2 -= nx1
        nx1 = 0.0
    if ny1 < 0:
        ny2 -= ny1
        ny1 = 0.0
    if nx2 > image_w:
        nx1 -= nx2 - image_w
        nx2 = float(image_w)
    if ny2 > image_h:
        ny1 -= ny2 - image_h
        ny2 = float(image_h)
    # 图比正方形还小时截断
    nx1, ny1 = max(0.0, nx1), max(0.0, ny1)
    return int(round(nx1)), int(round(ny1)), int(round(nx2)), int(round(ny2))


def crop_face(image: Image.Image, box, margin: float = CROP_MARGIN, size: int = CROP_SIZE) -> Image.Image:
    region = square_crop_box(box, image.width, image.height, margin)
    return image.crop(region).resize((size, size), Image.BILINEAR)


def full_image_as_crop(image: Image.Image, size: int = CROP_SIZE) -> Image.Image:
    """没检到脸时的兜底：整图按同样方式缩放（以整图为框）。"""
    return crop_face(image, (0, 0, image.width, image.height), margin=0.0, size=size)


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Ultralytics 对 numpy 输入按 BGR (cv2) 处理。"""
    return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])


def detect(model, sources: list, imgsz: int = DET_IMGSZ, conf: float = DET_CONF, batch: int = 32, device=0):
    """返回每张图的 (boxes[N,4] xyxy, confs[N])，按置信度从高到低排序。"""
    outputs = []
    for start in range(0, len(sources), batch):
        chunk = sources[start:start + batch]
        results = model.predict(chunk, imgsz=imgsz, conf=conf, max_det=DET_MAX_DET, device=device, verbose=False)
        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy().astype(float)
            confs = result.boxes.conf.cpu().numpy().astype(float)
            order = np.argsort(-confs)
            outputs.append((boxes[order], confs[order]))
    return outputs


def classifier_name_to_index(classifier) -> dict[int, int]:
    """分类模型 class id（字母序）-> RAF-DB 顺序 index。按名字映射。"""
    names = classifier.names
    mapping = {}
    for cid, name in names.items():
        name = str(name).strip().lower()
        if name not in CLASS_NAMES:
            raise ValueError(f"Unknown classifier class name: {name}")
        mapping[int(cid)] = CLASS_NAMES.index(name)
    return mapping


BOX_RULES = ("conf", "area", "area_conf")


def pick_box(boxes, confs, rule: str, min_conf: float):
    """多张脸时选一个框，返回下标或 None。boxes 已按置信度降序。"""
    cand = [j for j in range(len(confs)) if confs[j] >= min_conf]
    if not cand:
        return None
    if rule == "conf":
        return cand[0]
    area = lambda j: max(0.0, boxes[j][2] - boxes[j][0]) * max(0.0, boxes[j][3] - boxes[j][1])
    if rule == "area":
        return max(cand, key=area)
    if rule == "area_conf":
        return max(cand, key=lambda j: area(j) * confs[j])
    raise ValueError(rule)


def classify(model, images: list, imgsz: int, mapping: dict, device, batch: int) -> tuple[list[int], list[float]]:
    """Ultralytics 分类模型批量推理，返回 RAF 官方顺序的类别下标和 top-1 概率。"""
    preds, confs = [], []
    for s in range(0, len(images), batch):
        for r in model.predict(images[s:s + batch], imgsz=imgsz, device=device, verbose=False):
            preds.append(mapping[int(r.probs.top1)])
            confs.append(float(r.probs.top1conf))
    return preds, confs


def torch_device(device):
    """Ultralytics 风格的 device（None、"0"、"cuda:0"、"cpu"）-> torch.device。None 表示有 GPU 就用 0 号。"""
    import torch
    d = "" if device is None else str(device).strip()
    if d.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if not d:
        return torch.device("cuda:0")
    return torch.device(d if d.startswith("cuda") else f"cuda:{d}")


class Classifier:
    """统一接口: predict(PIL 图列表) -> (RAF 官方顺序的类别下标, top-1 概率)。

    kind="yolo": 一个 Ultralytics 分类模型，输入尺寸 imgsz。
    kind="cnn": 一个或多个 cnn_baselines 导出的 *_best.pt（ConvNeXt、CLIP 等），每个模型按自己记录的
    img_size / mean / std 预处理（和 eval_cnn_baselines.py 相同），fp32 推理；多个模型时 softmax 概率取平均。
    """

    def __init__(self, paths: list[Path], kind: str, imgsz: int, device, batch: int):
        self.kind, self.imgsz, self.device, self.batch = kind, imgsz, device, batch
        if kind == "yolo":
            if len(paths) != 1:
                raise SystemExit("yolo 分类器只支持一个模型；要做集成请用 cnn 类型")
            from ultralytics import YOLO
            self.model = YOLO(str(Path(paths[0]).resolve()))
            self.mapping = classifier_name_to_index(self.model)
            return
        if kind != "cnn":
            raise ValueError(kind)
        import torch
        from torchvision import transforms as T
        if str(CNN_DIR) not in sys.path:
            sys.path.insert(0, str(CNN_DIR))
        from cnn_models import CLASS_NAMES as CNN_CLASSES, load_exported
        if list(CNN_CLASSES) != list(CLASS_NAMES):
            raise SystemExit(f"cnn_models 的类别顺序和 RAF-DB 不一致: {CNN_CLASSES}")
        self.torch = torch
        self.dev = torch_device(device)
        self.models = []
        for p in paths:
            m, ck = load_exported(Path(p).resolve(), self.dev)  # 会检查类别顺序
            tf = T.Compose([T.Resize((ck["img_size"], ck["img_size"])), T.ToTensor(), T.Normalize(ck["mean"], ck["std"])])
            self.models.append((m, tf))

    def predict_proba(self, images: list) -> np.ndarray:
        """(N, 7) 概率，列按 RAF 官方顺序。cnn 多个模型时是 softmax 概率的平均。"""
        prob = np.zeros((len(images), len(CLASS_NAMES)), dtype=np.float64)
        if self.kind == "yolo":
            cols = [self.mapping[k] for k in range(len(CLASS_NAMES))]  # 模型第 k 类 -> RAF 下标
            row = 0
            for s in range(0, len(images), self.batch):
                for r in self.model.predict(images[s:s + self.batch], imgsz=self.imgsz, device=self.device, verbose=False):
                    prob[row, cols] = r.probs.data.float().cpu().numpy()
                    row += 1
            return prob
        with self.torch.no_grad():  # fp32（1660S 的 cuDNN fp16 卷积会出 NaN）
            for m, tf in self.models:
                for s in range(0, len(images), self.batch):
                    x = self.torch.stack([tf(im) for im in images[s:s + self.batch]]).to(self.dev)
                    prob[s:s + len(x)] += m(x).float().softmax(1).cpu().numpy()
        prob /= len(self.models)
        return prob

    def predict(self, images: list, bias: np.ndarray | None = None) -> tuple[list[int], list[float]]:
        """bias: 可选的 (7,) 按类偏置，加在 log 概率上再取 argmax（见 apply_class_bias）；返回的概率仍是原始概率。"""
        if self.kind == "yolo" and bias is None:
            return classify(self.model, images, self.imgsz, self.mapping, self.device, self.batch)
        prob = self.predict_proba(images)
        pred = apply_class_bias(prob, bias)
        return pred.tolist(), prob[np.arange(len(pred)), pred].tolist()


def class_bias_vector(bias: dict[str, float] | None) -> np.ndarray | None:
    """{"fear": 0.5, ...} -> (7,) 数组，按 RAF 官方顺序；None 或空 -> None。"""
    if not bias:
        return None
    unknown = set(bias) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"unknown classes in bias: {sorted(unknown)}")
    return np.array([float(bias.get(c, 0.0)) for c in CLASS_NAMES])


def apply_class_bias(prob: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    """argmax(log p + bias)。bias 为 None 时就是 argmax(p)。"""
    if bias is None:
        return prob.argmax(1)
    return (np.log(np.clip(prob, 1e-12, None)) + bias).argmax(1)
