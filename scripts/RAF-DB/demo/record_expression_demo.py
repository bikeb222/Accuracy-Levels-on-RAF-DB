"""表情识别录制 demo: 摄像头实时两阶段表情识别（WiderFace 检测 -> 裁脸 -> 表情分类），按键开始/结束录制，可以录很多段。

操作（窗口要在前台）:
  空格 / R / 点左上角按钮   开始录制；再按一次（或点"Stop Recording"）结束，这一段马上存成一个 mp4
  Q / Esc / 关窗口          退出（正在录的会先存好）
每段存到 demo_recordings/expression_demo_<日期_时间>.mp4。录不满意就再录一段，挑好的用。
窗口、视频、控制台输出全是英文（2026-12-07 按用户要求改的）。

录进视频的是: 摄像头画面 + 每张脸的框和表情 + 右侧主脸（最大的那张）的 7 类概率条。
左上角按钮、REC 计时、提示文字只在窗口里显示，不录进视频。
窗口最上面一排是 7 类参考表情（本地提供的，当前识别出的那一类高亮），给录的人照着做，也不录进视频；
图片在 expression_refs/，--make-refs 重新生成，--no-refs 不显示。
视频按真实时间写入（推理慢于 30 FPS 时重复上一帧补齐），回放速度和录的时候一样。

分类器预设和 webcam_twostage_detcrop.py 相同，默认 clipkd（裁脸单模型最准，两阶段 test 0.917）。
主脸的概率做了指数平滑（--smooth，默认 0.5，0 = 不平滑），减少表情标签逐帧跳动；其他脸用原始结果。

例:
  python record_expression_demo.py                        # clipkd
  python record_expression_demo.py --classifier clip3gray # 3 个 CLIP，更准但更慢
  python record_expression_demo.py --classifier cnxtkd    # 更快
"""
from __future__ import annotations

import argparse
import queue
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEMO_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = DEMO_DIR.parents[2]
sys.path.insert(0, str(DEMO_DIR))
import webcam_twostage_detcrop as wd  # noqa: E402  (会顺带加载 detcrop_common 和 ultralytics)

dc = wd.dc
YOLO = wd.YOLO

EN = {"surprise": "Surprise", "fear": "Fear", "disgust": "Disgust", "happiness": "Happy",
      "sadness": "Sad", "anger": "Angry", "neutral": "Neutral"}
# BGR
COLOR = {"surprise": (212, 188, 0), "fear": (200, 104, 186), "disgust": (74, 195, 139),
         "happiness": (7, 193, 255), "sadness": (244, 133, 66), "anger": (54, 67, 244),
         "neutral": (189, 189, 189)}
# 界面和视频里只用英文（用户要求），字体用 Segoe UI
FONT_FILES = [Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/arial.ttf")]
FONT_BOLD_FILES = [Path("C:/Windows/Fonts/segoeuib.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")] + FONT_FILES
WINDOW = "Expression Demo Recorder"

# Optional, locally supplied examples. Neither inputs nor cropped references are distributed.
REF_DIR = DEMO_DIR / "expression_refs"
REF_IMAGES = {name: f"{name}.jpg" for name in dc.CLASS_NAMES}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Webcam facial expression recognition demo with recording. "
                    "Space / R / click the button: start or stop a recording. Q / Esc: quit.")
    p.add_argument("--classifier", choices=sorted(wd.PRESETS), default="clipkd")
    p.add_argument("--cls-weights", type=Path, nargs="+", default=None, help="custom classifier weights (overrides --classifier)")
    p.add_argument("--cls-kind", choices=["yolo", "cnn"], default="yolo")
    p.add_argument("--face-weights", type=Path, default=dc.DEFAULT_DETECTOR)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--device", default=None, help="default: GPU 0 if available")
    p.add_argument("--face-conf", type=float, default=0.25)
    p.add_argument("--face-imgsz", type=int, default=dc.DET_IMGSZ)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--max-det", type=int, default=10)
    p.add_argument("--class-bias", default=None, help="e.g. fear=2.25,disgust=0.75")
    p.add_argument("--smooth", type=float, default=0.5, help="EMA factor for the main face probabilities, 0 = off")
    p.add_argument("--no-mirror", action="store_true", help="disable the mirrored (selfie) view")
    p.add_argument("--out-dir", type=Path, default=PACKAGE_ROOT / "demo_recordings")
    p.add_argument("--out-fps", type=float, default=30.0)
    p.add_argument("--codec", choices=["auto", "h264", "mp4v"], default="auto",
                   help="auto: Windows built-in H.264 encoder, falling back to mp4v")
    p.add_argument("--no-refs", action="store_true", help="hide the reference expression strip at the top")
    p.add_argument("--make-refs", action="store_true", help="crop locally supplied reference_inputs/<class>.jpg files and exit")
    return p.parse_args()


# ---------------------------------------------------------------- 文字

def _first_font(files) -> Path | None:
    return next((f for f in files if f.exists()), None)


FONT_PATH = _first_font(FONT_FILES)
FONT_BOLD_PATH = _first_font(FONT_BOLD_FILES)


@lru_cache(maxsize=1024)
def _text_patch(text: str, size: int, color: tuple[int, int, int], bold: bool):
    """把一段文字渲染成 (BGR, alpha) 小图并缓存；中文用 PIL 画，cv2.putText 画不了中文。"""
    path = FONT_BOLD_PATH if bold else FONT_PATH
    font = ImageFont.truetype(str(path), size) if path else ImageFont.load_default()
    x0, y0, x1, y1 = font.getbbox(text)
    w, h = max(1, x1 - min(0, x0)), max(1, y1 - min(0, y0))
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((-min(0, x0), -min(0, y0)), text, font=font, fill=(color[2], color[1], color[0], 255))
    a = np.asarray(im)
    bgr = a[:, :, 2::-1].astype(np.float32)
    alpha = (a[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def text_size(text: str, size: int, bold: bool = False) -> tuple[int, int]:
    bgr, _ = _text_patch(text, size, (255, 255, 255), bold)
    return bgr.shape[1], bgr.shape[0]


def put_text(img: np.ndarray, text: str, x: int, y: int, size: int, color=(255, 255, 255), bold: bool = False) -> int:
    """在 (x, y) 左上角写字，返回文字宽度。超出画面的部分裁掉。"""
    bgr, alpha = _text_patch(text, size, tuple(int(c) for c in color), bold)
    h, w = alpha.shape[:2]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return w
    pb, pa = bgr[y0 - y:y1 - y, x0 - x:x1 - x], alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - pa) + pb * pa).astype(np.uint8)
    return w


def fill_rect(img, p1, p2, color, alpha: float = 1.0) -> None:
    if alpha >= 1.0:
        cv2.rectangle(img, p1, p2, color, -1)
        return
    x1, y1 = max(p1[0], 0), max(p1[1], 0)
    x2, y2 = min(p2[0], img.shape[1]), min(p2[1], img.shape[0])
    if x1 >= x2 or y1 >= y2:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi.astype(np.float32) * (1 - alpha) + np.array(color, np.float32) * alpha).astype(np.uint8)


# ---------------------------------------------------------------- 识别

class ExpressionRecognizer:
    def __init__(self, args):
        self.args = args
        self.bias = wd.parse_bias(args.class_bias)
        kind, paths, self.margin, self.title = wd.resolve_classifier(args)
        if self.bias is not None:
            self.title += f" + bias {args.class_bias}"
        print(f"Loading face detector {args.face_weights.name} ...")
        self.face_model = YOLO(str(args.face_weights.resolve()))
        print(f"Loading expression classifier {self.title} ...")
        self.clf = dc.Classifier(paths, kind, dc.CROP_SIZE, args.device, batch=max(args.max_det, 1))
        self.smooth_prob = None
        self.miss = 0

    def __call__(self, frame: np.ndarray):
        """返回 [(框, 概率(7,), 是否主脸)]，主脸的概率是平滑过的。"""
        a = self.args
        det = self.face_model.predict(frame, imgsz=a.face_imgsz, conf=a.face_conf, max_det=a.max_det,
                                      device=a.device, verbose=False)[0]
        boxes = det.boxes.xyxy.cpu().numpy().astype(float) if det.boxes is not None else np.zeros((0, 4))
        if len(boxes) == 0:
            self.miss += 1
            if self.miss > 5:
                self.smooth_prob = None
            return []
        self.miss = 0
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        crops = [dc.crop_face(pil, b, margin=self.margin) for b in boxes]
        probs = self.clf.predict_proba(crops)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        main = int(np.argmax(areas))
        if self.smooth_prob is None or a.smooth <= 0:
            self.smooth_prob = probs[main].copy()
        else:
            self.smooth_prob = a.smooth * self.smooth_prob + (1 - a.smooth) * probs[main]
        probs[main] = self.smooth_prob
        return [(boxes[i], probs[i], i == main) for i in range(len(boxes))]

    def label(self, prob: np.ndarray) -> int:
        return int(dc.apply_class_bias(prob[None], self.bias)[0])


# ---------------------------------------------------------------- 画面

def draw_faces(frame: np.ndarray, faces, rec: ExpressionRecognizer) -> None:
    s = frame.shape[0] / 720
    for box, prob, is_main in faces:
        k = rec.label(prob)
        name = dc.CLASS_NAMES[k]
        color = COLOR[name]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, int(3 * s)) if is_main else 2, cv2.LINE_AA)
        text = f"{EN[name]} {prob[k] * 100:.0f}%"
        size = int((30 if is_main else 22) * s)
        tw, th = text_size(text, size, bold=True)
        pad = int(6 * s)
        ty = y1 - th - 2 * pad
        if ty < 0:
            ty = y2
        fill_rect(frame, (x1, ty), (x1 + tw + 2 * pad, ty + th + 2 * pad), color)
        put_text(frame, text, x1 + pad, ty + pad, size, (20, 20, 20), bold=True)


def draw_panel(h: int, w: int, faces, rec: ExpressionRecognizer, fps: float) -> np.ndarray:
    s = h / 720
    panel = np.full((h, w, 3), (32, 28, 26), np.uint8)
    m = int(24 * s)
    y = int(22 * s)
    put_text(panel, "Facial Expression", m, y, int(30 * s), (255, 255, 255), bold=True)
    y += int(44 * s)
    put_text(panel, "Face detection → crop → classification", m, y, int(16 * s), (170, 170, 170))
    y += int(26 * s)
    put_text(panel, rec.title, m, y, int(16 * s), (170, 170, 170))
    y += int(40 * s)
    cv2.line(panel, (m, y), (w - m, y), (70, 70, 70), 1)
    y += int(22 * s)

    main = next((f for f in faces if f[2]), None)
    if main is None:
        put_text(panel, "No face detected", m, y + int(10 * s), int(32 * s), (120, 120, 120), bold=True)
        prob, top = np.zeros(len(dc.CLASS_NAMES)), -1
    else:
        prob = main[1]
        top = rec.label(prob)
        name = dc.CLASS_NAMES[top]
        tw = put_text(panel, EN[name], m, y - int(6 * s), int(52 * s), COLOR[name], bold=True)
        put_text(panel, f"{prob[top] * 100:.0f}%", m + tw + int(14 * s), y + int(16 * s), int(28 * s), COLOR[name])
    y += int(92 * s)

    row = int(54 * s)
    bar_x, bar_w, bar_h = m, w - 2 * m, int(12 * s)
    for k, name in enumerate(dc.CLASS_NAMES):
        hi = k == top
        c = COLOR[name] if hi or main is None else tuple(int(v * 0.75) for v in COLOR[name])
        put_text(panel, EN[name], bar_x, y, int(19 * s), (255, 255, 255) if hi else (190, 190, 190), bold=hi)
        pct = f"{prob[k] * 100:5.1f}%"
        pw, _ = text_size(pct, int(19 * s), bold=hi)
        put_text(panel, pct, bar_x + bar_w - pw, y, int(19 * s), (255, 255, 255) if hi else (190, 190, 190), bold=hi)
        by = y + int(28 * s)
        cv2.rectangle(panel, (bar_x, by), (bar_x + bar_w, by + bar_h), (60, 56, 54), -1)
        fill = int(round(bar_w * float(prob[k])))
        if fill > 0:
            cv2.rectangle(panel, (bar_x, by), (bar_x + fill, by + bar_h), c, -1)
        y += row

    n_faces = len(faces)
    foot = f"{n_faces} face{'' if n_faces == 1 else 's'}   ·   {fps:4.1f} FPS"
    put_text(panel, foot, m, h - int(40 * s), int(17 * s), (150, 150, 150))
    return panel


# ---------------------------------------------------------------- 参考表情

def make_reference_faces(face_model, device) -> None:
    """按 REF_IMAGES 从 reference_inputs 原图检测、裁脸（和分类器训练数据同样的裁法），存到 REF_DIR。"""
    src = DEMO_DIR / "reference_inputs"
    REF_DIR.mkdir(exist_ok=True)
    for name, fn in REF_IMAGES.items():
        im = Image.open(src / fn).convert("RGB")
        boxes, _ = dc.detect(face_model, [im], conf=0.25, device=device)[0]
        if len(boxes) == 0:
            raise SystemExit(f"No face found in reference image {fn}")
        dc.crop_face(im, boxes[0], margin=0.2).save(REF_DIR / f"{name}.jpg", quality=92)  # PIL 能写中文路径
        print(f"  {name:10s} <- {fn}")
    print(f"Reference faces saved to {REF_DIR}")


def load_reference_faces() -> dict[str, np.ndarray] | None:
    files = {c: REF_DIR / f"{c}.jpg" for c in dc.CLASS_NAMES}
    if not all(f.exists() for f in files.values()):
        return None
    return {c: cv2.cvtColor(np.asarray(Image.open(f).convert("RGB")), cv2.COLOR_RGB2BGR) for c, f in files.items()}


class ReferenceStrip:
    """窗口顶部一排 7 张参考表情，当前主脸识别出的那一类加彩色框高亮。按高亮的类缓存，每帧不用重画。"""

    def __init__(self, refs: dict[str, np.ndarray], width: int, scale: float):
        self.refs, self.width, self.s = refs, width, scale
        self.side = int(136 * scale)
        self.height = int(12 * scale) + self.side + int(40 * scale)
        self.cache: dict[int, np.ndarray] = {}

    def render(self, top: int) -> np.ndarray:
        if top in self.cache:
            return self.cache[top]
        s, side = self.s, self.side
        strip = np.full((self.height, self.width, 3), (22, 20, 19), np.uint8)
        cell = self.width / len(dc.CLASS_NAMES)
        y0 = int(12 * s)
        for k, name in enumerate(dc.CLASS_NAMES):
            x0 = int(cell * k + (cell - side) / 2)
            strip[y0:y0 + side, x0:x0 + side] = cv2.resize(self.refs[name], (side, side), interpolation=cv2.INTER_AREA)
            hi = k == top
            bw = max(3, int(4 * s)) if hi else 1
            cv2.rectangle(strip, (x0 - bw, y0 - bw), (x0 + side + bw - 1, y0 + side + bw - 1),
                          COLOR[name] if hi else (90, 90, 90), bw if hi else 1)
            if not hi and top >= 0:
                strip[y0:y0 + side, x0:x0 + side] = (strip[y0:y0 + side, x0:x0 + side] * 0.55).astype(np.uint8)
            label = EN[name]
            size = int(20 * s)
            tw, _ = text_size(label, size, bold=True)
            put_text(strip, label, x0 + (side - tw) // 2, y0 + side + int(8 * s), size,
                     COLOR[name] if hi or top < 0 else (150, 150, 150), bold=True)
        self.cache[top] = strip
        return strip


# ---------------------------------------------------------------- 录制

class Recorder:
    """一段录像: 先写到临时目录（路径纯英文，OpenCV 写中文路径会失败），结束后挪到输出目录。
    按真实时间补帧，回放速度和录的时候一样。写文件在后台线程，不拖慢画面。"""

    def __init__(self, out_dir: Path, fps: float, codec: str):
        self.out_dir, self.fps, self.codec = out_dir, fps, codec
        self.writer = None
        self.saved: list[Path] = []

    @property
    def active(self) -> bool:
        return self.writer is not None

    def _open(self, path: Path, size):
        tries = []
        if self.codec in ("auto", "h264"):
            tries.append(("H.264", cv2.CAP_MSMF, "H264"))
        if self.codec in ("auto", "mp4v"):
            tries.append(("mp4v", cv2.CAP_FFMPEG, "mp4v"))
        for label, api, cc in tries:
            w = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*cc), self.fps, size)
            if w.isOpened():
                return w, label
            w.release()
        raise RuntimeError(f"Could not open a video writer (tried {[t[0] for t in tries]})")

    def start(self, size) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.final = self.out_dir / f"expression_demo_{stamp}.mp4"
        self.tmp = Path(tempfile.gettempdir()) / f"expression_demo_{stamp}.mp4"
        self.writer, self.codec_used = self._open(self.tmp, size)
        self.t0 = time.perf_counter()
        self.written = 0
        self.q: queue.Queue = queue.Queue(maxsize=90)
        self.thread = threading.Thread(target=self._loop, args=(self.writer, self.q), daemon=True)
        self.thread.start()
        print(f"● Recording started ({self.codec_used})")

    @staticmethod
    def _loop(writer, q) -> None:
        while True:
            item = q.get()
            if item is None:
                return
            frame, n = item
            for _ in range(n):
                writer.write(frame)

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0 if self.active else 0.0

    def write(self, frame: np.ndarray) -> None:
        target = int(self.elapsed() * self.fps) + 1
        n = target - self.written
        if n > 0:
            self.q.put((frame, n))
            self.written = target

    def stop(self) -> Path | None:
        if not self.active:
            return None
        dur = self.elapsed()
        self.q.put(None)
        self.thread.join()
        self.writer.release()
        self.writer = None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.tmp), str(self.final))
        self.saved.append(self.final)
        mb = self.final.stat().st_size / 1e6
        print(f"■ Saved clip {len(self.saved)}: {self.final}  ({dur:.1f} s, {mb:.1f} MB)")
        return self.final


# ---------------------------------------------------------------- 主循环

def open_camera(index: int, width: int, height: int):
    # MSMF 能用 MJPG 跑满 720p 30 FPS；DirectShow 在 C920 上只给 YUY2，720p 只有 10 FPS
    for api, name in ((cv2.CAP_MSMF, "MSMF"), (cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_ANY, "default")):
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = cap.read()
        if ok and frame is not None:
            print(f"Camera {index} opened ({name}, {frame.shape[1]}x{frame.shape[0]})")
            return cap
        cap.release()
    raise SystemExit(f"Could not open camera {index}")


BUTTON_START = "Start Recording  [Space]"
BUTTON_STOP = "Stop Recording  [Space]"


def draw_overlay(view: np.ndarray, rec: Recorder, button, toast, dark: bool, cam_w: int) -> None:
    """只画在窗口里、不录进视频的东西: 按钮、REC 计时、提示。"""
    s = view.shape[0] / 720
    (bx1, by1), (bx2, by2) = button
    if rec.active:
        fill_rect(view, (bx1, by1), (bx2, by2), (40, 40, 220))
        sq = int(16 * s)
        cy = (by1 + by2) // 2
        cv2.rectangle(view, (bx1 + int(18 * s), cy - sq // 2), (bx1 + int(18 * s) + sq, cy + sq // 2), (255, 255, 255), -1)
        put_text(view, BUTTON_STOP, bx1 + int(46 * s), by1 + int(12 * s), int(22 * s), (255, 255, 255), bold=True)
        t = rec.elapsed()
        if int(t * 2) % 2 == 0:
            cv2.circle(view, (bx2 + int(28 * s), cy), int(9 * s), (40, 40, 230), -1, cv2.LINE_AA)
        put_text(view, f"REC {int(t) // 60:02d}:{int(t) % 60:02d}", bx2 + int(44 * s), by1 + int(10 * s),
                 int(26 * s), (60, 60, 240), bold=True)
    else:
        fill_rect(view, (bx1, by1), (bx2, by2), (30, 30, 30), 0.75)
        cy = (by1 + by2) // 2
        cv2.circle(view, (bx1 + int(26 * s), cy), int(10 * s), (40, 40, 230), -1, cv2.LINE_AA)
        put_text(view, BUTTON_START, bx1 + int(46 * s), by1 + int(12 * s), int(22 * s), (255, 255, 255), bold=True)

    n = len(rec.saved)
    hint = f"Space / R / click button: start · stop recording     Q / Esc: quit     Saved: {n} clip{'' if n == 1 else 's'}"
    hw, hh = text_size(hint, int(17 * s))
    hy = view.shape[0] - hh - int(18 * s)
    fill_rect(view, (int(12 * s), hy - int(8 * s)), (int(12 * s) + hw + int(20 * s), hy + hh + int(8 * s)), (0, 0, 0), 0.55)
    put_text(view, hint, int(22 * s), hy, int(17 * s), (230, 230, 230))

    if toast and time.perf_counter() < toast[1]:
        tw, th = text_size(toast[0], int(20 * s), bold=True)
        tx, ty = (cam_w - tw) // 2, int(90 * s)
        fill_rect(view, (tx - int(14 * s), ty - int(10 * s)), (tx + tw + int(14 * s), ty + th + int(10 * s)), (40, 140, 40), 0.9)
        put_text(view, toast[0], tx, ty, int(20 * s), (255, 255, 255), bold=True)

    if dark:
        msg = "Image too dark: turn on a light, or check the camera is not covered"
        tw, th = text_size(msg, int(24 * s), bold=True)
        tx, ty = (cam_w - tw) // 2, view.shape[0] // 2 - th
        fill_rect(view, (tx - int(14 * s), ty - int(10 * s)), (tx + tw + int(14 * s), ty + th + int(10 * s)), (0, 0, 0), 0.7)
        put_text(view, msg, tx, ty, int(24 * s), (80, 200, 255), bold=True)


def screen_size() -> tuple[int, int]:
    try:
        import ctypes
        u = ctypes.windll.user32
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


def main() -> None:
    args = parse_args()
    if args.make_refs:
        make_reference_faces(YOLO(str(args.face_weights.resolve())), args.device)
        return
    refs = None
    if not args.no_refs:
        refs = load_reference_faces()
    rec_model = ExpressionRecognizer(args)
    cap = open_camera(args.camera, args.width, args.height)
    ok, frame = cap.read()
    h, w = frame.shape[:2]
    rec_model(frame)  # 预热，避免第一帧卡顿

    s = h / 720
    panel_w = int(round(360 * s / 2)) * 2
    strip = ReferenceStrip(refs, w + panel_w, s) if refs else None
    strip_h = strip.height if strip else 0  # 参考表情在窗口最上面，录像里没有
    label_w = max(text_size(t, int(22 * s), bold=True)[0] for t in (BUTTON_START, BUTTON_STOP))
    button = ((int(16 * s), int(16 * s)), (int(16 * s) + int(64 * s) + label_w, int(16 * s) + int(52 * s)))
    recorder = Recorder(args.out_dir, args.out_fps, args.codec)
    clicked = {"toggle": False}

    def on_mouse(event, x, y, flags, param):
        (x1, y1), (x2, y2) = button
        y -= strip_h  # 按钮的坐标是相对于录像画面的
        if event == cv2.EVENT_LBUTTONDOWN and x1 <= x <= x2 and y1 <= y <= y2:
            clicked["toggle"] = True

    win_w, win_h = w + panel_w, h + strip_h
    sw, sh = screen_size()
    fit = min(1.0, 0.95 * sw / win_w, 0.88 * sh / win_h)  # 屏幕放不下就整体缩小（鼠标坐标 OpenCV 会换算回来）
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, int(win_w * fit), int(win_h * fit))
    cv2.setMouseCallback(WINDOW, on_mouse)

    fps, prev, toast, dark_count = 0.0, time.perf_counter(), None, 0
    print("Window open: Space / R / click the top-left button to start or stop recording; Q / Esc to quit")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped returning frames")
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            dark_count = dark_count + 1 if frame.mean() < 25 else 0

            faces = rec_model(frame)
            draw_faces(frame, faces, rec_model)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6)) if fps else 1.0 / max(now - prev, 1e-6)
            prev = now
            composite = np.hstack([frame, draw_panel(h, panel_w, faces, rec_model, fps)])

            if recorder.active:
                recorder.write(composite)

            view = composite.copy()
            draw_overlay(view, recorder, button, toast, dark_count > 15, w)
            if strip is not None:
                main_face = next((f for f in faces if f[2]), None)
                top = rec_model.label(main_face[1]) if main_face is not None else -1
                view = np.vstack([strip.render(top), view])
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (32, ord("r"), ord("R")) or clicked["toggle"]:
                clicked["toggle"] = False
                if recorder.active:
                    path = recorder.stop()
                    toast = (f"Saved clip {len(recorder.saved)}: {path.name}", time.perf_counter() + 4)
                else:
                    recorder.start((composite.shape[1], composite.shape[0]))
                    toast = None
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if recorder.active:
            recorder.stop()
        cap.release()
        cv2.destroyAllWindows()
    if recorder.saved:
        print(f"\nSaved {len(recorder.saved)} clip(s) in {args.out_dir}:")
        for p in recorder.saved:
            print(f"  {p.name}")
    else:
        print("No clips recorded.")


if __name__ == "__main__":
    main()
