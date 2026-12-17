"""本机评测 one-step 表情检测的 P2 对照（Colab 训练完以后）。

对 export 里的每个 rafdb_onestep_<任务>_best.pt:
  1. 在 val 上选 conf（只影响"有没有检出"：置信度最高的框低于 conf 就算没检出、判错），test 只用选出的 conf 跑一次。
  2. 主指标 top1: 置信度最高的那个框的类别 = 真实类别。另报 mean-class、每类准确率、top1_iou50（还要求这个框和
     官方脸框 IoU ≥ 0.5）、没检出的张数。
  3. 统计 top-1 框来自哪个检测层（P2/P3/P4/P5）。注意: P2 版里 P3/P4/P5 的输出也是从 P2 那一层逐级下采样再融合
     得到的，所以 top-1 框不来自 P2，并不说明高分辨率特征没起作用；它只说明是哪一层的检测头在做最终判断。
     （原 one-step 模型 99.9% 的 top-1 框来自 P5，因为 RAF-DB 的脸都很大。）
  4. 参数量、GFLOPs（640×640），本机 GPU 上 batch 1 的推理延迟（fp32 / fp16）。
  5. 按组（去掉 _sN）汇总 seed 均值 ± 标准差，以及同 seed 的成对差（P2 − 对照）。

推理流程（两组完全相同）: 正方形 letterbox 到 640（和训练时一样，灰边 114）→ 模型 → 不做 NMS，直接取所有
anchor 里类别分数最高的那个（NMS 不会去掉分数最高的框，所以和"NMS 后置信度最高的框"是同一个）。
数据用 prepare_onestep_det_v1.py 生成的 rafdb_onestep_det_v1（val/test 和训练数据同样缩图）。

参照: 原来的 one-step 模型（models/RAF-DB/rafdb_single_yolov8n_detection_namesfixed.pt，初始化和训练过程都不同）
也用同一流程算一遍，只用来核对这个评测流程和原 benchmark（top1 0.8276）差不多，不参与比较。

    python scripts/RAF-DB/onestep_p2/eval_onestep_p2.py --export-dir runs/RAF-DB/colab_onestep_p2_export/export
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "scripts" / "common"))
from rafdb_protocol import CLASS_NAMES, check_model_names, load_paths  # noqa: E402

IMGSZ = 640
CONF_GRID = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]
DEFAULT_EXPORT = PACKAGE_ROOT / "runs" / "RAF-DB" / "colab_onestep_p2_export" / "export"
DEFAULT_OUT = PACKAGE_ROOT / "benchmark_results" / "RAF-DB" / "onestep_p2"
REF_MODEL = PACKAGE_ROOT / "models" / "RAF-DB" / "rafdb_single_yolov8n_detection_namesfixed.pt"
LEVEL_NAMES = {4: "P2", 8: "P3", 16: "P4", 32: "P5"}


def load_split(data_dir: Path, split: str) -> list[dict]:
    out = []
    for img in sorted((data_dir / "images" / split).glob("*.jpg")):
        c, cx, cy, w, h = (float(v) for v in (data_dir / "labels" / split / f"{img.stem}.txt").read_text().split())
        out.append({"path": img, "cls": int(c), "box_n": (cx, cy, w, h)})
    if not out:
        raise SystemExit(f"{data_dir / 'images' / split} 里没有图")
    return out


def letterbox(im: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = im.shape[:2]
    r = IMGSZ / max(h, w)
    nw, nh = round(w * r), round(h * r)
    if (nw, nh) != (w, h):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = round((IMGSZ - nh) / 2 - 0.1), round((IMGSZ - nw) / 2 - 0.1)
    im = cv2.copyMakeBorder(im, top, IMGSZ - nh - top, left, IMGSZ - nw - left, cv2.BORDER_CONSTANT,
                            value=(114, 114, 114))
    return im, r, (left, top)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_model(path: Path, device):
    from ultralytics import YOLO
    model = YOLO(str(path)).model
    check_model_names(model.names)
    return model.float().fuse(verbose=False).eval().to(device)


@torch.no_grad()
def predict(model, samples: list[dict], device, batch: int) -> list[dict]:
    strides = [int(s) for s in model.model[-1].stride.tolist()]
    bounds = np.cumsum([(IMGSZ // s) ** 2 for s in strides])
    out = []
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        ims, metas = [], []
        for s in chunk:
            im = cv2.imread(str(s["path"]))
            h, w = im.shape[:2]
            lb, r, pad = letterbox(im)
            ims.append(lb[:, :, ::-1].transpose(2, 0, 1))
            metas.append((h, w, r, pad))
        x = torch.from_numpy(np.ascontiguousarray(np.stack(ims))).to(device).float() / 255
        y = model(x)
        y = y[0] if isinstance(y, (list, tuple)) else y  # (B, 4+nc, A)，框是 xywh（输入图像素）
        assert y.shape[2] == bounds[-1], (y.shape, bounds)
        scores = y[:, 4:, :]
        best_score, best_cls = scores.max(1)  # (B, A)
        conf, anchor = best_score.max(1)
        for j, s in enumerate(chunk):
            a = int(anchor[j])
            cx, cy, bw, bh = y[j, :4, a].tolist()
            h, w, r, (left, top) = metas[j]
            box = [(cx - bw / 2 - left) / r, (cy - bh / 2 - top) / r, (cx + bw / 2 - left) / r, (cy + bh / 2 - top) / r]
            box = [min(max(box[0], 0), w), min(max(box[1], 0), h), min(max(box[2], 0), w), min(max(box[3], 0), h)]
            gx, gy, gw, gh = s["box_n"]
            gt = [(gx - gw / 2) * w, (gy - gh / 2) * h, (gx + gw / 2) * w, (gy + gh / 2) * h]
            out.append({"image": s["path"].name, "true": s["cls"], "pred": int(best_cls[j, a]), "conf": float(conf[j]),
                        "iou": iou(box, gt), "level": LEVEL_NAMES.get(strides[int(np.searchsorted(bounds, a, "right"))], "?")})
    return out


def metrics(preds: list[dict], conf: float) -> dict:
    n = len(preds)
    ok = [p["conf"] >= conf and p["pred"] == p["true"] for p in preds]
    per = {}
    for c, name in enumerate(CLASS_NAMES):
        idx = [i for i, p in enumerate(preds) if p["true"] == c]
        per[name] = round(sum(ok[i] for i in idx) / len(idx), 6) if idx else None
    valid = [p for p in preds if p["conf"] >= conf]
    levels = sorted({p["level"] for p in preds})
    return {
        "conf": conf,
        "top1_accuracy": round(sum(ok) / n, 6),
        "mean_class_accuracy": round(statistics.mean(v for v in per.values() if v is not None), 6),
        "top1_iou50_accuracy": round(sum(o and p["iou"] >= 0.5 for o, p in zip(ok, preds)) / n, 6),
        "num_no_detection": n - len(valid),
        "per_class_accuracy": per,
        "top1_level_share": {lv: round(sum(p["level"] == lv for p in valid) / max(1, len(valid)), 4) for lv in levels},
        "top1_accuracy_by_level": {lv: round(statistics.mean(p["pred"] == p["true"] for p in valid if p["level"] == lv), 4)
                                   for lv in levels if any(p["level"] == lv for p in valid)},
        "num_images": n,
    }


def complexity(model, device, runs: int) -> dict:
    from ultralytics.utils.torch_utils import get_flops
    info = {"params": sum(p.numel() for p in model.parameters()), "gflops_640": round(get_flops(model, IMGSZ), 2)}
    if device.type != "cuda" or runs <= 0:
        return info
    x = torch.zeros(1, 3, IMGSZ, IMGSZ, device=device)
    for name in ("fp32", "fp16"):
        m, xi = (model.half(), x.half()) if name == "fp16" else (model, x)
        with torch.no_grad():
            for _ in range(20):
                m(xi)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(runs):
                m(xi)
            torch.cuda.synchronize()
        info[f"latency_ms_b1_{name}"] = round((time.perf_counter() - t) / runs * 1000, 2)
    model.float()
    info["device"] = torch.cuda.get_device_name(0)
    return info


def group_of(name: str) -> str:
    return name.rsplit("_s", 1)[0] if name.rsplit("_s", 1)[-1].isdigit() else name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    p.add_argument("--data", type=Path, default=None, help="默认: <rafdb_root>/onestep_p2/data/rafdb_onestep_det_v1")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--speed-runs", type=int, default=200, help="测延迟的次数（0 = 不测）")
    p.add_argument("--no-ref", action="store_true", help="不评测原来的 one-step 模型")
    args = p.parse_args()

    data_dir = args.data or load_paths()["rafdb_root"] / "onestep_p2" / "data" / "rafdb_onestep_det_v1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = {s: load_split(data_dir, s) for s in ("val", "test")}
    models = [(m.name.replace("rafdb_onestep_", "").replace("_best.pt", ""), m)
              for m in sorted(args.export_dir.glob("rafdb_onestep_*_best.pt"))]
    if not models:
        raise SystemExit(f"{args.export_dir} 里没有 rafdb_onestep_*_best.pt")
    if not args.no_ref and REF_MODEL.exists():
        models.append(("ref_onestep_namesfixed", REF_MODEL))
    (args.out / "predictions").mkdir(parents=True, exist_ok=True)

    rows = []
    for name, path in models:
        model = load_model(path, device)
        preds = {s: predict(model, samples, device, args.batch) for s, samples in splits.items()}
        val_by_conf = [metrics(preds["val"], c) for c in CONF_GRID]
        best = max(val_by_conf, key=lambda m: (m["top1_accuracy"], m["mean_class_accuracy"], m["conf"]))
        row = {"model": name, "group": group_of(name), "weights": str(path), "val_selected_conf": best["conf"],
               "val": best, "test": metrics(preds["test"], best["conf"]), "val_conf_sweep":
               {m["conf"]: m["top1_accuracy"] for m in val_by_conf}, **complexity(model, device, args.speed_runs)}
        for s, ps in preds.items():
            with (args.out / "predictions" / f"{name}_{s}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["image", "true", "pred", "conf", "iou", "level", "correct_at_selected_conf"])
                for q in ps:
                    w.writerow([q["image"], CLASS_NAMES[q["true"]], CLASS_NAMES[q["pred"]], f"{q['conf']:.5f}",
                                f"{q['iou']:.4f}", q["level"], int(q["conf"] >= best["conf"] and q["pred"] == q["true"])])
        print(f"{name:24s} conf {best['conf']:<5} val {row['val']['top1_accuracy']:.4f} test "
              f"{row['test']['top1_accuracy']:.4f} levels(test) {row['test']['top1_level_share']}", flush=True)
        rows.append(row)
        del model
        torch.cuda.empty_cache()

    # 按组汇总（参照模型不参与）
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if not r["model"].startswith("ref_"):
            groups.setdefault(r["group"], []).append(r)
    agg = {}
    for g, rs in groups.items():
        a = {"n_seeds": len(rs)}
        for s in ("val", "test"):
            for k in ("top1_accuracy", "mean_class_accuracy", "top1_iou50_accuracy"):
                v = [r[s][k] for r in rs]
                a[f"{s}_{k}_mean"] = round(statistics.mean(v), 6)
                a[f"{s}_{k}_std"] = round(statistics.stdev(v), 6) if len(v) > 1 else None
        agg[g] = a
    by = {r["model"]: r for r in rows}
    paired = []
    for r in rows:
        if r["group"] == "v8np2_bb":
            base = by.get(r["model"].replace("v8np2_bb", "v8n_bb"))
            if base:
                paired.append({"seed": r["model"].rsplit("_s", 1)[1],
                               **{f"{s}_{k}_diff": round(r[s][k] - base[s][k], 6) for s in ("val", "test")
                                  for k in ("top1_accuracy", "mean_class_accuracy")}})
    summary = {"protocol": "split v1; official face box; top-1 = highest-scoring anchor (no NMS needed); "
                           "conf selected on val, test run once; square letterbox 640",
               "data": str(data_dir), "rows": rows, "groups": agg, "paired_p2_minus_base": paired}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    pc = lambda r, s: " / ".join(f"{r[s]['per_class_accuracy'][c]:.2f}" for c in CLASS_NAMES)  # noqa: E731
    lines = ["| 模型 | val conf | val top1 | val mean-class | test top1 | test mean-class | test top1+IoU≥0.5 | "
             "test 没检出 | test top-1 框所在层 | 参数量 | GFLOPs | 延迟 fp16 (ms) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lv = ", ".join(f"{k} {v:.0%}" for k, v in r["test"]["top1_level_share"].items() if v > 0)
        lines.append(f"| {r['model']} | {r['val_selected_conf']} | {r['val']['top1_accuracy']:.4f} | "
                     f"{r['val']['mean_class_accuracy']:.4f} | {r['test']['top1_accuracy']:.4f} | "
                     f"{r['test']['mean_class_accuracy']:.4f} | {r['test']['top1_iou50_accuracy']:.4f} | "
                     f"{r['test']['num_no_detection']} | {lv} | {r['params'] / 1e6:.2f}M | {r['gflops_640']} | "
                     f"{r.get('latency_ms_b1_fp16', '—')} |")
    lines += ["", "每类 test 准确率（" + " / ".join(CLASS_NAMES) + "）:", ""]
    lines += [f"- {r['model']}: {pc(r, 'test')}" for r in rows]
    lines += ["", "| 组 | seed 数 | val top1 均值 ± sd | val mean-class 均值 | test top1 均值 ± sd | test mean-class 均值 |",
              "|---|---|---|---|---|---|"]
    for g, a in agg.items():
        sd = lambda v: f" ± {v:.4f}" if v is not None else ""  # noqa: E731
        lines.append(f"| {g} | {a['n_seeds']} | {a['val_top1_accuracy_mean']:.4f}{sd(a['val_top1_accuracy_std'])} | "
                     f"{a['val_mean_class_accuracy_mean']:.4f} | {a['test_top1_accuracy_mean']:.4f}"
                     f"{sd(a['test_top1_accuracy_std'])} | {a['test_mean_class_accuracy_mean']:.4f} |")
    if paired:
        lines += ["", "成对差（P2 − 对照，同 seed）:", ""]
        lines += [f"- seed {d['seed']}: val top1 {d['val_top1_accuracy_diff']:+.4f}, test top1 "
                  f"{d['test_top1_accuracy_diff']:+.4f}, test mean-class {d['test_mean_class_accuracy_diff']:+.4f}"
                  for d in paired]
    lines += ["", "conf 在 val 上选（只影响没检出的张数），test 只跑一次。ref_onestep_namesfixed 是原来的 one-step 模型，"
                  "初始化和训练过程都不同，只用来核对评测流程，不参与比较。延迟是本机 GPU、batch 1、640×640。"]
    (args.out / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
