from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


# 整理包: 默认使用包内权重。原始 best.pt 的 names 是字母序、与训练标签(RAF-DB 顺序)错位，
# 会把 sadness 显示成 neutral 等，必须用 namesfixed 版本。
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EMOTION_WEIGHTS = PACKAGE_ROOT / "models" / "RAF-DB" / "rafdb_single_yolov8n_detection_namesfixed.pt"
DEFAULT_FACE_WEIGHTS = PACKAGE_ROOT / "models" / "WiderFace" / "widerface_yolov8n_300_for_rafdb_detector.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use WiderFace YOLO for face boxes and single_yolov8n for emotion labels on webcam input."
    )
    parser.add_argument("--emotion-weights", type=Path, default=DEFAULT_EMOTION_WEIGHTS)
    parser.add_argument("--face-weights", type=Path, default=DEFAULT_FACE_WEIGHTS)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--face-conf", type=float, default=0.35, help="Face detector confidence threshold.")
    parser.add_argument("--emotion-conf", type=float, default=0.25, help="Emotion model confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu, cuda, 0.")
    parser.add_argument("--mirror", action="store_true", help="Mirror the preview horizontally.")
    parser.add_argument("--max-det", type=int, default=5, help="Maximum face detections per frame.")
    return parser.parse_args()


def choose_best_box(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    best = None
    for coords, conf in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = coords
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        score = float(conf) * area
        candidate = (score, float(conf), [int(round(v)) for v in coords])
        if best is None or candidate > best:
            best = candidate
    return best


def choose_best_emotion(result):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    best = None
    names = result.names
    for coords, conf, cls_id in zip(
        boxes.xyxy.cpu().tolist(),
        boxes.conf.cpu().tolist(),
        boxes.cls.cpu().tolist(),
    ):
        x1, y1, x2, y2 = coords
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        score = float(conf) * area
        candidate = (score, names[int(cls_id)], float(conf))
        if best is None or candidate > best:
            best = candidate
    return best


def draw_face_box(frame, box_coords, label: str | None) -> None:
    x1, y1, x2, y2 = box_coords
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
    if not label:
        return
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    text_w, text_h = text_size
    text_y1 = max(0, y1 - text_h - 10)
    text_y2 = text_y1 + text_h + 8
    cv2.rectangle(frame, (x1, text_y1), (x1 + text_w + 8, text_y2), (0, 220, 0), -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, text_y2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    emotion_weights = args.emotion_weights.resolve()
    face_weights = args.face_weights.resolve()
    if not emotion_weights.exists():
        raise FileNotFoundError(f"Emotion weights not found: {emotion_weights}")
    if not face_weights.exists():
        raise FileNotFoundError(f"Face detector weights not found: {face_weights}")

    emotion_model = YOLO(str(emotion_weights))
    face_model = YOLO(str(face_weights))

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    window_name = "RAF-DB Emotion Webcam Demo"
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from camera.")
                break

            if args.mirror:
                frame = cv2.flip(frame, 1)

            face_result = face_model.predict(
                source=frame,
                conf=args.face_conf,
                imgsz=args.imgsz,
                max_det=args.max_det,
                verbose=False,
                device=args.device,
            )[0]
            emotion_result = emotion_model.predict(
                source=frame,
                conf=args.emotion_conf,
                imgsz=args.imgsz,
                max_det=1,
                verbose=False,
                device=args.device,
            )[0]

            face_info = choose_best_box(face_result)
            emotion_info = choose_best_emotion(emotion_result)

            if face_info is None:
                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                _, face_conf, face_box = face_info
                label = None
                if emotion_info is not None:
                    _, emotion_name, emotion_conf = emotion_info
                    label = f"{emotion_name} {emotion_conf:.2f}"
                else:
                    label = f"face {face_conf:.2f}"
                draw_face_box(frame, face_box, label)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
