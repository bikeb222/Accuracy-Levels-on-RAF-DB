"""Colab 训练结果下载回本机后，一键按协议 v1 评测所有模型。

对 export 目录里每个 *_best.pt:
  1. val: 扫 box_rule x det_conf x margin，选参数
  2. test: 用该模型自己在 val 上选出的参数只跑一次
最后汇总成 benchmark_results/RAF-DB/two_stage_detcrop/summary_table.json / .md。
已有结果的模型会跳过（删掉对应目录可重跑）。

用法:
  python run_benchmarks_from_export.py --export-dir <整理包>/runs/RAF-DB/colab_detcrop_export/export
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
OUT_ROOT = PKG / "benchmark_results" / "RAF-DB" / "two_stage_detcrop"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=HERE)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = p.parse_args()

    # 子进程在脚本目录下运行，相对路径必须先转成绝对路径
    args.export_dir = args.export_dir.resolve()
    args.out_root = args.out_root.resolve()
    models = sorted(args.export_dir.glob("*_best.pt"))
    if not models:
        raise SystemExit(f"no *_best.pt in {args.export_dir}")
    rows = []
    for i, m in enumerate(models):
        name = m.stem.removesuffix("_best")
        out = args.out_root / name
        val_sum, test_sum = out / "val_summary.json", out / "test_summary.json"
        # 原图分类 baseline 只在第一个模型上算一次（同一 split 结果都一样）
        base = [] if i == 0 else ["--no-baseline"]
        if not val_sum.exists():
            run([sys.executable, "benchmark_two_stage_detcrop.py", "--split", "val", "--classifier", str(m),
                 "--output-dir", str(out), "--device", args.device, *base])
        if not test_sum.exists():
            run([sys.executable, "benchmark_two_stage_detcrop.py", "--split", "test", "--classifier", str(m),
                 "--params-from", str(val_sum), "--output-dir", str(out), "--device", args.device, *base])
        v = json.loads(val_sum.read_text(encoding="utf-8"))
        t = json.loads(test_sum.read_text(encoding="utf-8"))
        rows.append({
            "model": name,
            "selected_on_val": v["selected"],
            "val_accuracy": v["best"]["accuracy"], "val_mean_class": v["best"]["mean_class_accuracy"],
            "test_accuracy": t["best"]["accuracy"], "test_mean_class": t["best"]["mean_class_accuracy"],
            "test_strict_accuracy": t["best"]["strict_accuracy"],
            "test_official_box_accuracy": t["reference_official_box_crop"]["accuracy"],
            "test_full_image_baseline": (t["reference_full_image_baseline"] or {}).get("accuracy"),
            "val_full_image_baseline": (v["reference_full_image_baseline"] or {}).get("accuracy"),
        })

    (args.out_root / "summary_table.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| model | val acc | val mean-class | test acc | test mean-class | test 官方框裁脸 | 选中参数 (val) |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["selected_on_val"]
        lines.append(f"| {r['model']} | {r['val_accuracy']:.4f} | {r['val_mean_class']:.4f} | {r['test_accuracy']:.4f} | "
                     f"{r['test_mean_class']:.4f} | {r['test_official_box_accuracy']:.4f} | {s['box_rule']}, conf {s['det_conf']}, margin {s['margin']} |")
    base = next((r for r in rows if r["test_full_image_baseline"]), None)
    if base:
        lines.append(f"\n原图分类主线（整图, imgsz 640）: val {base['val_full_image_baseline']:.4f} / test {base['test_full_image_baseline']:.4f}")
    (args.out_root / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
