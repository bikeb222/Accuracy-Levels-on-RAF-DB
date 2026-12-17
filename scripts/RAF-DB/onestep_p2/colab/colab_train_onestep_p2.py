"""Colab 批量训练: one-step 表情检测，比较 YOLOv8n 加不加 P2（stride 4）高分辨率检测层。

想回答的问题: 表情差别细微，用更高分辨率的特征图来检测并分类，表情识别能不能更准。

两组（除了检测层，其余全部相同）:
  v8n_bb    yolov8n.yaml，检测层 P3/P4/P5（stride 8/16/32）
  v8np2_bb  yolov8n-p2.yaml，检测层 P2/P3/P4/P5（多一个 stride 4）
  - 初始化: 两组都只从 yolov8n.pt 加载 backbone（model.0–model.9，两份配置这部分完全相同），neck 和检测头随机初始化。
    P2 版在 neck 里插了新层，层号整体后移，所以除了 backbone 别的都对不上；对照组也只加载 backbone，比较才公平。
    开始训练时会再核对一遍 backbone 的每个张量都和 yolov8n.pt 一致，不一致就停止。
  - 分类分支宽度: Ultralytics 的检测头分类分支宽度 = max(第一个检测层的通道数, 类别数)。官方 p2 配置的第一个检测层
    是 P2（n 号只有 32 通道），会把所有检测层的分类分支从 64 降到 32，等于多改了一个变量。这里把 P2 版的分类分支
    固定成 64，和对照组一样（写在模型 yaml 的 head_cls_width 里，续训和导出后都保留）。
  - 参照（可选）: v8n_full = yolov8n.pt 全部可对上的权重都加载（常规做法），用来看只加载 backbone 损失多少。

数据: rafdb_onestep_det_v1.zip（官方人脸框 + 表情类别，统一划分 v1，只含 train/val；长边大于 640 的图已缩到 640）。
超参数: 沿用原 one-step 的 imgsz 640、mosaic 0、scale 0.5、fliplr 0.5、translate 0.1，optimizer auto（Ultralytics
8.4.13 在这个步数下选 MuSGD lr 0.01，并把 warmup_bias_lr 改成 0；args.yaml 是在这之前写的，所以新任务的 args.yaml
里仍显示 0.1，续训的显示 0.0，实际都是 0）。为了一晚能跑完，epochs 从 300 改成 100、patience 30（原来那次在第 82 个 epoch 达到最好），
batch 64（P2 显存更大，两组统一用 64）。best.pt 按 val 上的 fitness 选；test 不参与训练。

工作目录 ROOT 默认是脚本所在文件夹；通宵脚本 colab_overnight_seeds.py 会用 --root <Drive>/onestep_p2 调用它。
    python colab_train_onestep_p2.py --list
    python colab_train_onestep_p2.py --runs v8np2_bb_s0 v8n_bb_s0
重新运行同一命令: 已完成的任务跳过，没跑完的从 last.pt 续训。每个任务结束后把 best.pt 等复制到 ROOT/export/。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent
DATA_ZIP_NAME = "rafdb_onestep_det_v1.zip"
EXPECTED_ZIP_BYTES = 420763409  # prepare_onestep_det_v1.py 2026-12-03 打包，MD5 0343f5de9f1cb6687a34a011643336fc
DATA_DIR_NAME = "rafdb_onestep_det_v1"
LOCAL_DATA_ROOT = Path("/content/data")
ULTRALYTICS_VERSION = "8.4.13"  # 与本机 yolo 环境一致
CLASS_NAMES = ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]  # RAF-DB 官方顺序
BACKBONE_WEIGHTS = "yolov8n.pt"
BACKBONE_LAYERS = 10  # model.0 – model.9
HEAD_CLS_WIDTH = 64  # yolov8n 原版检测头的分类分支宽度

COMMON = dict(imgsz=640, epochs=100, patience=30, batch=64, optimizer="auto", lr0=0.01, lrf=0.01,
              mosaic=0.0, close_mosaic=0, scale=0.5, fliplr=0.5, translate=0.1,
              deterministic=True, amp=True, plots=True, pretrained=False)

# 名字 -> (模型, 初始化方式, seed)。按顺序执行；两组按 seed 交错，中途停下也是成对的结果。
RUNS: dict[str, tuple[str, str, int]] = {
    "v8np2_bb_s0": ("yolov8n-p2.yaml", "backbone", 0),
    "v8n_bb_s0": ("yolov8n.yaml", "backbone", 0),
    "v8np2_bb_s1": ("yolov8n-p2.yaml", "backbone", 1),
    "v8n_bb_s1": ("yolov8n.yaml", "backbone", 1),
    "v8np2_bb_s2": ("yolov8n-p2.yaml", "backbone", 2),
    "v8n_bb_s2": ("yolov8n.yaml", "backbone", 2),
    "v8n_full_s0": ("yolov8n.pt", "full", 0),  # 参照，可选
}
DEFAULT_RUNS = [n for n in RUNS if "_bb_" in n]


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def ensure_ultralytics() -> None:
    from importlib.metadata import PackageNotFoundError, version
    try:
        if version("ultralytics") == ULTRALYTICS_VERSION:
            return
    except PackageNotFoundError:
        pass
    sh([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS_VERSION}"])


# ---------------------------------------------------------------- 数据
def ensure_data(zip_path: Path, local_root: Path) -> Path:
    data_dir = local_root / DATA_DIR_NAME
    if not (data_dir / "images" / "val").is_dir():
        if not zip_path.exists():
            raise SystemExit(f"找不到数据 zip: {zip_path}")
        if EXPECTED_ZIP_BYTES and zip_path.stat().st_size != EXPECTED_ZIP_BYTES:
            raise SystemExit(f"{zip_path} 大小是 {zip_path.stat().st_size} 字节，应为 {EXPECTED_ZIP_BYTES}: "
                             "上传还没完成或中途失败，等上传完成或删掉重传")
        local_root.mkdir(parents=True, exist_ok=True)
        tmp = local_root / DATA_ZIP_NAME
        t = time.time()
        shutil.copy(zip_path, tmp)
        try:
            with zipfile.ZipFile(tmp) as zf:
                zf.extractall(local_root)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"data ready at {data_dir} ({time.time() - t:.0f}s)", flush=True)
    check = json.loads((data_dir / "bundle_check.json").read_text(encoding="utf-8"))
    if check["class_order"] != CLASS_NAMES:
        raise SystemExit(f"数据的类别顺序 {check['class_order']} 不是 RAF-DB 顺序")
    for split in ("train", "val"):
        n_img = len(list((data_dir / "images" / split).glob("*.jpg")))
        n_lbl = len(list((data_dir / "labels" / split).glob("*.txt")))
        want = sum(check["counts"][split].values())
        if not n_img == n_lbl == want:
            raise SystemExit(f"数据不完整: {split} 图片 {n_img}、标签 {n_lbl}，应为 {want}")
    yaml_path = data_dir / "dataset_local.yaml"
    yaml_path.write_text("\n".join([f"path: {data_dir.as_posix()}", "train: images/train", "val: images/val", "names:"]
                                   + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]) + "\n", encoding="utf-8")
    print("data check ok:", {s: sum(check["counts"][s].values()) for s in ("train", "val")}, flush=True)
    return yaml_path


# ---------------------------------------------------------------- 模型
def backbone_state() -> dict:
    from ultralytics import YOLO
    sd = YOLO(BACKBONE_WEIGHTS).model.float().state_dict()
    return {k: v for k, v in sd.items() if int(k.split(".")[1]) < BACKBONE_LAYERS}


def set_cls_head_width(model, width: int) -> None:
    """把检测头的分类分支（cv3）换成指定宽度，结构和 Ultralytics 的 Detect 一样，重新初始化。"""
    import torch.nn as nn
    from ultralytics.nn.modules import Conv, DWConv
    from ultralytics.utils.torch_utils import initialize_weights
    head = model.model[-1]
    if head.cv3[0][-1].in_channels == width:
        return
    ch = [s[0].conv.in_channels for s in head.cv2]
    legacy = isinstance(head.cv3[0][0], Conv)
    if legacy:
        head.cv3 = nn.ModuleList(nn.Sequential(Conv(x, width, 3), Conv(width, width, 3), nn.Conv2d(width, head.nc, 1))
                                 for x in ch)
    else:
        head.cv3 = nn.ModuleList(nn.Sequential(nn.Sequential(DWConv(x, x, 3), Conv(x, width, 1)),
                                               nn.Sequential(DWConv(width, width, 3), Conv(width, width, 1)),
                                               nn.Conv2d(width, head.nc, 1)) for x in ch)
    initialize_weights(head.cv3)
    head.bias_init()


def make_trainer_cls():
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import DetectionModel

    class OneStepTrainer(DetectionTrainer):
        """get_model: 按 yaml 建模型 → 固定分类分支宽度 → 加载权重（续训/全量）或只加载 backbone。"""

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
            width = model.yaml.get("head_cls_width")
            if width:
                set_cls_head_width(model, width)
            if weights:
                model.load(weights)
            else:
                src = backbone_state()
                dst = model.state_dict()
                bad = [k for k, v in src.items() if k not in dst or dst[k].shape != v.shape]
                if bad:
                    raise SystemExit(f"backbone 有 {len(bad)} 个张量对不上，例如 {bad[:3]}")
                model.load_state_dict(src, strict=False)
                print(f"backbone: 从 {BACKBONE_WEIGHTS} 加载了 {len(src)} 个张量（model.0–model.{BACKBONE_LAYERS - 1}），"
                      f"其余随机初始化", flush=True)
            return model

    return OneStepTrainer


def make_backbone_check(rdir: Path):
    """开始训练时（还没走第一步）核对 backbone 和 yolov8n.pt 逐个张量相同，结果写进 init_check.json。"""
    def cb(trainer):
        if trainer.start_epoch > 0:  # 续训，不核对
            return
        import torch
        model = getattr(trainer.model, "module", trainer.model)
        cur = model.state_dict()
        src = backbone_state()
        diff = [k for k, v in src.items() if not torch.equal(cur[k].float().cpu(), v)]
        head = model.model[-1]
        info = {"backbone_tensors": len(src), "backbone_mismatch": diff[:5], "num_mismatch": len(diff),
                "detect_strides": [int(s) for s in head.stride.tolist()],
                "cls_head_width": head.cv3[0][-1].in_channels, "box_head_width": head.cv2[0][-1].in_channels,
                "params": sum(p.numel() for p in model.parameters())}
        (rdir / "init_check.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"init check: {info}", flush=True)
        if diff:
            raise SystemExit(f"backbone 有 {len(diff)} 个张量和 {BACKBONE_WEIGHTS} 不一致，停止")
    return cb


# ---------------------------------------------------------------- 训练
def run_dir(root: Path, name: str) -> Path:
    return root / "runs" / name


def is_done(root: Path, name: str) -> bool:
    return (run_dir(root, name) / "DONE.json").exists()


def read_results(rdir: Path) -> tuple[dict | None, int]:
    path = rdir / "results.csv"
    if not path.exists():
        return None, 0
    with path.open() as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return None, 0
    fit = lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])  # Ultralytics fitness
    best = max(rows, key=fit)
    return {"best_epoch": int(float(best["epoch"])), "val_mAP50": float(best["metrics/mAP50(B)"]),
            "val_mAP50_95": float(best["metrics/mAP50-95(B)"]),
            "train_seconds": float(rows[-1].get("time", 0) or 0)}, len(rows)


def train_one(root: Path, data_yaml: Path, name: str, workers: int, epochs: int | None, batch: int | None,
              fraction: float, amp: bool = True) -> None:
    from ultralytics import YOLO

    base, init, seed = RUNS[name]
    rdir = run_dir(root, name)
    last = rdir / "weights" / "last.pt"
    trainer_cls = make_trainer_cls()
    t = time.time()
    if last.exists():
        print(f"[{name}] resume from {last}", flush=True)
        try:
            YOLO(str(last)).train(resume=True, trainer=trainer_cls)
        except AssertionError as e:  # 已训练完但没写 DONE
            if "nothing to resume" not in str(e):
                raise
            print(f"[{name}] {e}")
    else:
        print(f"[{name}] start: {base} init={init} seed={seed}", flush=True)
        model = YOLO(base)
        if base.endswith(".yaml"):
            model.model.yaml["head_cls_width"] = HEAD_CLS_WIDTH
        rdir.mkdir(parents=True, exist_ok=True)
        model.add_callback("on_train_start", make_backbone_check(rdir) if init == "backbone" else (lambda tr: None))
        args = {**COMMON, **({"epochs": epochs} if epochs else {}), **({"batch": batch} if batch else {}),
                **({} if amp else {"amp": False})}
        model.train(trainer=trainer_cls, data=str(data_yaml), project=str(rdir.parent), name=name, exist_ok=True,
                    seed=seed, device=0, workers=workers, fraction=fraction, **args)

    best = rdir / "weights" / "best.pt"
    names = YOLO(str(best)).names
    if [names[i] for i in range(len(names))] != CLASS_NAMES:
        raise SystemExit(f"[{name}] best.pt 的类别顺序 {names} 不是 RAF-DB 顺序")
    res, n = read_results(rdir)
    export = root / "export"
    export.mkdir(parents=True, exist_ok=True)
    for src, suffix in [("weights/best.pt", "best.pt"), ("results.csv", "results.csv"), ("args.yaml", "args.yaml"),
                        ("init_check.json", "init_check.json")]:
        if (rdir / src).exists():
            shutil.copy(rdir / src, export / f"rafdb_onestep_{name}_{suffix}")
    info = {"name": name, "model": base, "init": init, "seed": seed, **(res or {}), "epochs_run": n,
            "session_seconds": round(time.time() - t)}
    (rdir / "DONE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_summary(root)
    print(f"[{name}] done: {info}", flush=True)


def write_summary(root: Path) -> None:
    rows = [json.loads((run_dir(root, n) / "DONE.json").read_text(encoding="utf-8"))
            for n in RUNS if is_done(root, n)]
    (root / "export").mkdir(parents=True, exist_ok=True)
    (root / "export" / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def list_runs(root: Path) -> None:
    for name, (base, init, seed) in RUNS.items():
        res, n = read_results(run_dir(root, name))
        state = "DONE" if is_done(root, name) else ("partial" if n else "-")
        flag = "*" if name in DEFAULT_RUNS else " "
        extra = f"best@{res['best_epoch']} mAP50-95 {res['val_mAP50_95']:.4f}" if res else ""
        print(f"{flag} {name:12s} {base:16s} {init:8s} {state:8s} epochs={n:3d} {extra}")
    print("(* = 默认任务)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="输出 runs/ 和 export/ 的文件夹")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, choices=list(RUNS))
    p.add_argument("--data-zip", type=Path, default=None, help=f"默认: <脚本所在文件夹>/{DATA_ZIP_NAME}")
    p.add_argument("--local-data", type=Path, default=LOCAL_DATA_ROOT, help="解压目标（VM 本地盘）")
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    p.add_argument("--list", action="store_true")
    p.add_argument("--epochs", type=int, default=None, help="仅调试用")
    p.add_argument("--batch", type=int, default=None, help="仅调试用")
    p.add_argument("--fraction", type=float, default=1.0, help="仅调试用: 只用这个比例的训练图")
    p.add_argument("--no-amp", action="store_true", help="仅调试用（Ultralytics 的 AMP 检查要下载 yolo26n.pt）")
    args = p.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    print(f"ROOT = {args.root}", flush=True)
    if args.list:
        list_runs(args.root)
        return
    ensure_ultralytics()
    data_yaml = ensure_data(args.data_zip or DEFAULT_ROOT / DATA_ZIP_NAME, args.local_data)
    for name in args.runs:
        if is_done(args.root, name):
            print(f"[{name}] already done, skip")
            continue
        train_one(args.root, data_yaml, name, args.workers, args.epochs, args.batch, args.fraction, not args.no_amp)
    list_runs(args.root)


if __name__ == "__main__":
    main()
