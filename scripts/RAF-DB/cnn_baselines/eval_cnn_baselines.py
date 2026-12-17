"""本机评测 Colab 导出的 EfficientFace / MobileNetV3，并和同数据训练的 YOLO 分类器放在一张表里。

评测数据: two_stage_detcrop/data/rafdb_detcrop_m20_224 的 val 和 test 文件夹（检测器裁脸、224、统一划分 v1）。
这是“裁脸分类”准确率：裁脸用的是与官方框匹配的检测框（和训练数据同一种生成方式），
相当于两阶段里选框完全正确时的结果；完整两阶段流程（自己选框）的数字见 benchmark_results/RAF-DB/two_stage_detcrop/。

协议: 模型之间按 val accuracy 选；每个模型的 test 只跑这一次，不据此调任何东西。

    python scripts/RAF-DB/cnn_baselines/eval_cnn_baselines.py --export-dir runs/RAF-DB/colab_cnn_export/export
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(PACKAGE_ROOT / "scripts" / "common")]

from cnn_models import CLASS_NAMES, load_exported  # noqa: E402
from rafdb_protocol import load_paths  # noqa: E402

DEFAULT_YOLO_EXPORT = PACKAGE_ROOT / "runs" / "RAF-DB" / "colab_detcrop_export" / "export"
DEFAULT_OUT = PACKAGE_ROOT / "benchmark_results" / "RAF-DB" / "cnn_baselines"


def list_samples(data_dir: Path, split: str) -> list[tuple[Path, int]]:
    out = []
    for idx, cls in enumerate(CLASS_NAMES):
        out += [(p, idx) for p in sorted((data_dir / split / cls).glob("*.jpg"))]
    if not out:
        raise SystemExit(f"{data_dir / split} 里没有图片")
    return out


def metrics(labels: list[int], preds: list[int]) -> dict:
    n = len(CLASS_NAMES)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(labels, preds):
        cm[t][p] += 1
    per = {CLASS_NAMES[i]: round(cm[i][i] / max(1, sum(cm[i])), 6) for i in range(n)}
    return {"num_images": len(labels), "accuracy": round(sum(cm[i][i] for i in range(n)) / max(1, len(labels)), 6),
            "mean_class_accuracy": round(sum(per.values()) / n, 6), "per_class_accuracy": per,
            "confusion_matrix_rows_true_cols_pred": cm}


def predict_cnn(path: Path, samples, device: str, batch: int) -> list[int]:
    import torch
    from PIL import Image
    from torchvision import transforms as T

    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model, ck = load_exported(path, dev)
    tf = T.Compose([T.Resize((ck["img_size"], ck["img_size"])), T.ToTensor(), T.Normalize(ck["mean"], ck["std"])])
    preds = []
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p, _ in samples[i:i + batch]]).to(dev)
            preds += model(x).argmax(1).cpu().tolist()
    return preds


def predict_yolo(path: Path, samples, device: str, batch: int) -> list[int]:
    from ultralytics import YOLO
    model = YOLO(str(path))
    name_to_raf = {i: CLASS_NAMES.index(n) for i, n in model.names.items()}  # Ultralytics 是字母序，按名字映射
    preds = []
    for i in range(0, len(samples), batch):
        res = model.predict([str(p) for p, _ in samples[i:i + batch]], imgsz=224, device=device, verbose=False)
        preds += [name_to_raf[int(r.probs.top1)] for r in res]
    return preds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, required=True, help="Colab 导出的 export/ 文件夹")
    p.add_argument("--yolo-export-dir", type=Path, default=DEFAULT_YOLO_EXPORT, help="同数据训练的 YOLO 分类器，一起列表对照")
    p.add_argument("--no-yolo", action="store_true")
    p.add_argument("--data", type=Path, default=None, help="默认: <rafdb_root>/two_stage_detcrop/data/rafdb_detcrop_m20_224")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()

    data = args.data or load_paths()["rafdb_root"] / "two_stage_detcrop" / "data" / "rafdb_detcrop_m20_224"
    models = [("cnn", m) for m in sorted(args.export_dir.resolve().glob("*_best.pt"))]
    if not args.no_yolo and args.yolo_export_dir.exists():
        models += [("yolo", m) for m in sorted(args.yolo_export_dir.resolve().glob("*_best.pt"))]
    if not models:
        raise SystemExit(f"{args.export_dir} 里没有 *_best.pt")
    splits = {s: list_samples(data, s) for s in ("val", "test")}
    args.out.mkdir(parents=True, exist_ok=True)
    cnn_device = "cuda" if args.device not in ("cpu",) else "cpu"

    rows = []
    for kind, path in models:
        name = path.name.replace("rafdb_detcrop_m20_224_", "").replace("_best.pt", "")
        row = {"model": name, "kind": kind, "weights": str(path)}
        for split, samples in splits.items():
            preds = (predict_cnn(path, samples, cnn_device, args.batch) if kind == "cnn"
                     else predict_yolo(path, samples, args.device, args.batch))
            row[split] = metrics([y for _, y in samples], preds)
            with (args.out / f"{name}_{split}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["image", "true", "pred", "correct"])
                for (img, y), q in zip(samples, preds):
                    w.writerow([img.name, CLASS_NAMES[y], CLASS_NAMES[q], int(y == q)])
        print(f"{name:12s} val {row['val']['accuracy']:.4f} test {row['test']['accuracy']:.4f}", flush=True)
        rows.append(row)

    rows.sort(key=lambda r: (r["val"]["accuracy"], r["val"]["mean_class_accuracy"]), reverse=True)
    best = {k: max((r for r in rows if r["kind"] == k), key=lambda r: r["val"]["accuracy"], default=None)
            for k in ("cnn", "yolo")}
    summary = {"data": str(data), "protocol": "split v1; detector crops (official-matched box); "
               "select models on val; test run once", "rows": rows,
               "val_selected": {k: (v["model"] if v else None) for k, v in best.items()}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["| 模型 | 类型 | val acc | val mean-class | test acc | test mean-class |", "|---|---|---|---|---|---|"]
    for r in rows:
        mark = " ★" if r is best["cnn"] or r is best["yolo"] else ""
        lines.append(f"| {r['model']}{mark} | {r['kind']} | {r['val']['accuracy']:.4f} | "
                     f"{r['val']['mean_class_accuracy']:.4f} | {r['test']['accuracy']:.4f} | "
                     f"{r['test']['mean_class_accuracy']:.4f} |")
    lines += ["", "★ = 各类型里 val 最好的模型。数据: 检测器裁脸（与官方框匹配的框）, 224, 统一划分 v1。",
              "这是裁脸分类准确率（选框正确时）；完整两阶段（自己选框）的结果见 benchmark_results/RAF-DB/two_stage_detcrop/。"]
    (args.out / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
