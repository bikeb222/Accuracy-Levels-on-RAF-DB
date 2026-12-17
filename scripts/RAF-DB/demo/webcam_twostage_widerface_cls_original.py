from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


DEFAULT_FACE_WEIGHTS = Path(r".\dataset\RAF-DB\yolov8n_widerface_300.pt")
DEFAULT_CLS_WEIGHTS = Path(
    r".\dataset\RAF-DB\yolov8n_cls_original\yolov8_runs\weights\best.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time webcam emotion demo using WiderFace for face detection and YOLOv8n-cls original for emotion classification."
    )
    parser.add_argument("--face-weights", type=Path, default=DEFAULT_FACE_WEIGHTS)
    parser.add_argument("--cls-weights", type=Path, default=DEFAULT_CLS_WEIGHTS)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--device", default=None, help="Inference device, e.g. cpu, cuda, 0.")
    parser.add_argument("--face-conf", type=float, default=0.01, help="Face detector confidence threshold.")
    parser.add_argument("--face-imgsz", type=int, default=1280, help="Face detector image size.")
    parser.add_argument("--cls-imgsz", type=int, default=640, help="Classifier image size.")
    parser.add_argument("--max-det", type=int, default=10, help="Maximum face detections per frame.")
    parser.add_argument("--mirror", action="store_true", help="Mirror the preview horizontally.")
    parser.add_argument(
        "--show-all-faces",
        action="store_true",
        help="Draw all detected faces. Default behavior only draws the largest face.",
    )
    return parser.parse_args()


def pick_face_boxes(result, show_all_faces: bool) -> list[tuple[int, int, int, int, float]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    candidates: list[tuple[float, tuple[int, int, int, int, float]]] = []
    for coords, conf in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = [int(round(v)) for v in coords]
        area = max(0, x2 - x1) * max(0, y2 - y1)
        candidates.append((area, (x1, y1, x2, y2, float(conf))))

    candidates.sort(key=lambda item: item[0], reverse=True)
    if show_all_faces:
        return [item[1] for item in candidates]
    return [candidates[0][1]]


def classify_frame(model: YOLO, frame, imgsz: int, device: str | None) -> tuple[str, float]:
    result = model.predict(
        source=frame,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )[0]
    class_id = int(result.probs.top1)
    confidence = float(result.probs.top1conf)
    class_name = str(result.names[class_id]).strip()
    return class_name, confidence


def draw_label(frame, box: tuple[int, int, int, int], label: str) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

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
    face_weights = args.face_weights.resolve()
    cls_weights = args.cls_weights.resolve()

    if not face_weights.exists():
        raise FileNotFoundError(f"Face detector weights not found: {face_weights}")
    if not cls_weights.exists():
        raise FileNotFoundError(f"Classifier weights not found: {cls_weights}")

    face_model = YOLO(str(face_weights))
    cls_model = YOLO(str(cls_weights))

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")

    window_name = "WiderFace + YOLOv8n-cls Original"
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
                imgsz=args.face_imgsz,
                conf=args.face_conf,
                iou=0.7,
                max_det=args.max_det,
                device=args.device,
                verbose=False,
            )[0]

            face_boxes = pick_face_boxes(face_result, show_all_faces=args.show_all_faces)

            if face_boxes:
                emotion_name, emotion_conf = classify_frame(
                    model=cls_model,
                    frame=frame,
                    imgsz=args.cls_imgsz,
                    device=args.device,
                )
                label = f"{emotion_name} {emotion_conf:.2f}"
                for x1, y1, x2, y2, det_conf in face_boxes:
                    draw_label(frame, (x1, y1, x2, y2), label)
                    cv2.putText(
                        frame,
                        f"face {det_conf:.2f}",
                        (x1, min(frame.shape[0] - 8, y2 + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
            else:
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
