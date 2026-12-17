"""真两阶段 demo: WiderFace 检测每张脸 -> 按训练时同样的方式裁脸 -> 裁脸分类器逐脸给表情。

与 webcam_twostage_widerface_cls_original.py 的区别: 那个是整帧分类（所有人同一个表情），这个是逐脸分类。
裁法和分类器加载都来自 scripts/RAF-DB/two_stage/detcrop_common.py，与训练数据、benchmark 一致。

分类器（--classifier）:
  y11s   YOLO11s-cls，轻量，两阶段 test 0.866（默认）
  clip   CLIP ViT-B/16 单个（seed 2，按 val 选出的单模型最佳），两阶段 test 0.904
  clip3  3 个 CLIP ViT-B/16 取平均，两阶段 test 0.913，推理量是 3 个 ViT-B/16
  clip3gray  第八轮训练时 20% 随机转灰度的 3 个 CLIP，两阶段 val 0.907（最好）/ test 0.913、mean-class 0.842，
         fear 0.62；推理量和 clip3 一样，两阶段推荐用它（val 最好）
  clipkd 第九轮把 gray20 x3 蒸馏成的单个 CLIP（clipb16_kd_s0），两阶段 val 0.900 / test 0.917，
         推理量和 clip 一样；要速度时用它代替 clip
  cnxtkd 第九轮蒸馏的 ConvNeXt-T 22k（cnxt22k_kd_s2），两阶段 val 0.892 / test 0.899
  mnv3kd 第九轮蒸馏的 MobileNetV3-L（mnv3l_kd_s2），两阶段 val 0.851 / test 0.862（不如 y11s）
也可以用 --cls-weights 指定自己的模型（--cls-kind yolo 或 cnn；cnn 可以给多个，概率取平均）。

--class-bias 给某些类的 log 概率加偏置再取最大，用来多报 fear / disgust。CLIP x3 在 val 上选出的是
fear=2.25,disgust=0.75：两阶段 test 上 mean-class 0.837 -> 0.870，fear recall 0.59 -> 0.84，
但总准确率 0.9126 -> 0.9100，被误判成 fear 的也变多（fear precision 0.92 -> 0.57）。默认不加。
这组值只对 clip3 选过（clip3gray 没选过），别的分类器要自己在 val 上选（scripts/RAF-DB/two_stage/select_class_bias.py）。

例:
  python webcam_twostage_detcrop.py                       # 摄像头 + YOLO11s
  python webcam_twostage_detcrop.py --classifier clip3    # 摄像头 + 3 个 CLIP
  python webcam_twostage_detcrop.py --classifier clip3gray   # 摄像头 + 第八轮 gray20 的 3 个 CLIP
  python webcam_twostage_detcrop.py --classifier clip3 --image group.jpg --out group_clip3.jpg
  python webcam_twostage_detcrop.py --classifier clip3 --image group.jpg --bench 30   # 测每帧耗时
  python webcam_twostage_detcrop.py --classifier clip3 --class-bias fear=2.25,disgust=0.75
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PACKAGE_ROOT / "scripts" / "RAF-DB" / "two_stage"))
import detcrop_common as dc  # noqa: E402

from ultralytics import YOLO  # noqa: E402

CNN_EXPORT = PACKAGE_ROOT / "runs" / "RAF-DB" / "colab_cnn_export" / "export"
CLIP = [CNN_EXPORT / f"rafdb_detcrop_m20_224_clipb16_ft_s{s}_best.pt" for s in (0, 1, 2)]
CLIP_GRAY20 = [CNN_EXPORT / f"rafdb_detcrop_m20_224_clipb16_ftgray20_s{s}_best.pt" for s in (0, 1, 2)]
KD = {k: CNN_EXPORT / f"rafdb_detcrop_m20_224_{k}_best.pt" for k in ("clipb16_kd_s0", "cnxt22k_kd_s2", "mnv3l_kd_s2")}

# 名字: (类型, 权重, 默认 margin, 显示名)。margin 是两阶段 benchmark 在 val 上选出的值
# （y11s 0.10；单个 CLIP、CLIP x3、gray20 x3、CLIP 蒸馏学生都是 0.20，也就是训练数据的裁法；
# ConvNeXt-T、MobileNetV3-L 蒸馏学生 0.10）。
PRESETS = {
    "y11s": ("yolo", [PACKAGE_ROOT / "models" / "RAF-DB" / "rafdb_yolo11s_cls_detcrop_m20_224_best_acc0.866362.pt"], 0.10, "YOLO11s-cls"),
    "clip": ("cnn", [CLIP[2]], 0.20, "CLIP ViT-B/16"),
    "clip3": ("cnn", CLIP, 0.20, "CLIP ViT-B/16 x3"),
    "clip3gray": ("cnn", CLIP_GRAY20, 0.20, "CLIP ViT-B/16 gray20 x3"),
    "clipkd": ("cnn", [KD["clipb16_kd_s0"]], 0.20, "CLIP ViT-B/16 KD"),
    "cnxtkd": ("cnn", [KD["cnxt22k_kd_s2"]], 0.10, "ConvNeXt-T 22k KD"),
    "mnv3kd": ("cnn", [KD["mnv3l_kd_s2"]], 0.10, "MobileNetV3-L KD"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", choices=sorted(PRESETS), default="y11s", help="分类器预设，见上面的说明")
    p.add_argument("--cls-weights", type=Path, nargs="+", default=None, help="自定义分类器权重，会覆盖 --classifier")
    p.add_argument("--cls-kind", choices=["yolo", "cnn"], default="yolo", help="--cls-weights 的类型")
    p.add_argument("--face-weights", type=Path, default=dc.DEFAULT_DETECTOR)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", type=Path, default=None, help="处理一张图片而不是摄像头")
    p.add_argument("--out", type=Path, default=None, help="--image 模式下保存标注结果的路径")
    p.add_argument("--bench", type=int, default=0, help="--image 模式下重复跑 N 次，报告每帧平均耗时")
    p.add_argument("--device", default=None, help="不填时有 GPU 就用 0 号")
    p.add_argument("--face-conf", type=float, default=0.25, help="实时画面用 0.25 减少误检")
    p.add_argument("--face-imgsz", type=int, default=dc.DET_IMGSZ)
    p.add_argument("--margin", type=float, default=None, help="不填时用预设的值（y11s 0.10，CLIP 0.20）")
    p.add_argument("--max-det", type=int, default=10)
    p.add_argument("--class-bias", default=None, help="例如 fear=2.25,disgust=0.75（clip3 在 val 上选出的值）")
    p.add_argument("--mirror", action="store_true")
    return p.parse_args()


def resolve_classifier(args) -> tuple[str, list[Path], float, str]:
    if args.cls_weights:
        kind, paths = args.cls_kind, args.cls_weights
        margin = 0.20 if kind == "cnn" else 0.10
        title = " + ".join(p.stem for p in paths)
    else:
        kind, paths, margin, title = PRESETS[args.classifier]
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit("找不到分类器权重:\n  " + "\n  ".join(missing))
    return kind, paths, (args.margin if args.margin is not None else margin), title


def parse_bias(text: str | None):
    if not text:
        return None
    try:
        pairs = dict((k.strip(), float(v)) for k, v in (kv.split("=") for kv in text.split(",")))
    except ValueError:
        raise SystemExit(f"--class-bias 格式应为 fear=2.25,disgust=0.75，收到: {text}")
    try:
        return dc.class_bias_vector(pairs)
    except ValueError as e:
        raise SystemExit(str(e))


def sync(device) -> None:
    """计时前等 GPU 做完，否则测到的只是提交时间。"""
    import torch
    if torch.cuda.is_available() and str(device).lower() != "cpu":
        torch.cuda.synchronize()


def annotate(frame, face_model, clf: dc.Classifier, args, margin: float) -> list[tuple[list[float], str, float]]:
    """在 BGR 帧上画出每张脸的框和表情，返回 [(框, 表情, 概率)]。"""
    det = face_model.predict(frame, imgsz=args.face_imgsz, conf=args.face_conf,
                             max_det=args.max_det, device=args.device, verbose=False)[0]
    boxes = det.boxes.xyxy.cpu().tolist() if det.boxes is not None else []
    if not boxes:
        cv2.putText(frame, "No face detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        return []
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    crops = [dc.crop_face(pil, b, margin=margin) for b in boxes]
    preds, confs = clf.predict(crops, bias=args.bias)
    faces = []
    for b, k, c in zip(boxes, preds, confs):
        name = dc.CLASS_NAMES[k]
        faces.append((b, name, c))
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        label = f"{name} {c:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ty = max(0, y1 - th - 10)
        cv2.rectangle(frame, (x1, ty), (x1 + tw + 8, ty + th + 8), (0, 220, 0), -1)
        cv2.putText(frame, label, (x1 + 4, ty + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return faces


def run_image(args, face_model, clf, margin: float, title: str) -> None:
    src = cv2.imread(str(args.image))
    if src is None:
        raise SystemExit(f"读不了图片: {args.image}")
    frame = src.copy()
    faces = annotate(frame, face_model, clf, args, margin)
    print(f"{args.image.name}: {len(faces)} 张脸（{title}，margin {margin}）")
    for b, name, c in faces:
        print(f"  [{', '.join(f'{v:.0f}' for v in b)}]  {name} {c:.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), frame)
        print(f"已保存 {args.out}")
    if args.bench > 0:
        for _ in range(3):  # 预热
            annotate(src.copy(), face_model, clf, args, margin)
        sync(args.device)
        t0 = time.perf_counter()
        for _ in range(args.bench):
            annotate(src.copy(), face_model, clf, args, margin)
        sync(args.device)
        ms = (time.perf_counter() - t0) / args.bench * 1000
        print(f"每帧平均 {ms:.1f} ms（约 {1000 / ms:.1f} FPS，{len(faces)} 张脸，{args.bench} 次，含检测、裁脸、分类和画框）")


def run_camera(args, face_model, clf, margin: float, title: str) -> None:
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")
    window = f"WiderFace + {title} (per face)"
    prev = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            annotate(frame, face_model, clf, args, margin)
            now = time.perf_counter()
            cv2.putText(frame, f"FPS: {1.0 / max(now - prev, 1e-6):.1f}  {title}", (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
            prev = now
            cv2.imshow(window, frame)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    args.bias = parse_bias(args.class_bias)
    kind, paths, margin, title = resolve_classifier(args)
    if args.bias is not None:
        title += f" + bias {args.class_bias}"
    face_model = YOLO(str(args.face_weights.resolve()))
    clf = dc.Classifier(paths, kind, dc.CROP_SIZE, args.device, batch=max(args.max_det, 1))
    if args.image:
        run_image(args, face_model, clf, margin, title)
    else:
        run_camera(args, face_model, clf, margin, title)


if __name__ == "__main__":
    main()
