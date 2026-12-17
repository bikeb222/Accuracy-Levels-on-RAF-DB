"""第八轮（CLIP 灰度增强 / logit adjustment、ConvNeXt-B 22k 补 seed）的成对比较和事先定好的判定。

读 eval_cnn_baselines.py 写的 summary.json 和逐图预测 CSV，以及 fear/disgust 错误分析里的 gray_flags.json。
每个配方 3 个 seed，和 clip_ft 的 3 个 seed 按 seed 成对比较。

判定规则（第八轮开跑前写在 README 里）:
  采用 = val mean-class 的 3-seed 均值高于 clip_ft，且 val accuracy 的均值不低于 clip_ft 0.3 个点以上。
其余（fear / disgust recall、彩色 fear recall、非 fear 被判成 fear）只做描述。

    python scripts/RAF-DB/cnn_baselines/round8_compare.py
输出: benchmark_results/RAF-DB/cnn_baselines/round8/{round8_compare.json, round8_tables.md}
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[3]
RES = PKG / "benchmark_results" / "RAF-DB" / "cnn_baselines"
GRAY = PKG / "benchmark_results" / "RAF-DB" / "error_analysis" / "fear_disgust" / "gray_flags.json"
OUT = RES / "round8"
BASE = "clipb16_ft"
RECIPES = {"clipb16_ftgraybal": "graybal（每类约一半转灰度）", "clipb16_ftgray20": "gray20（所有类 20% 转灰度）",
           "clipb16_ftla": "logit adjustment（tau=1）"}
SEEDS = [0, 1, 2]
ACC_TOL = 0.003


def preds(model: str, split: str) -> list[dict]:
    with (RES / f"{model}_{split}_predictions.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def describe(model: str, split: str, gray: dict, row: dict) -> dict:
    p = preds(model, split)
    m = row[split]
    fear_c = [r for r in p if r["true"] == "fear" and not gray[r["image"]]]
    fear_g = [r for r in p if r["true"] == "fear" and gray[r["image"]]]
    nonfear = [r for r in p if r["true"] != "fear"]
    nf_gray = [r for r in nonfear if gray[r["image"]]]
    return {
        "accuracy": m["accuracy"], "mean_class": m["mean_class_accuracy"],
        "fear": m["per_class_accuracy"]["fear"], "disgust": m["per_class_accuracy"]["disgust"],
        "fear_color": sum(int(r["correct"]) for r in fear_c) / len(fear_c), "n_fear_color": len(fear_c),
        "fear_gray": sum(int(r["correct"]) for r in fear_g) / len(fear_g), "n_fear_gray": len(fear_g),
        "nonfear_pred_fear": sum(r["pred"] == "fear" for r in nonfear),
        "nonfear_gray_pred_fear": sum(r["pred"] == "fear" for r in nf_gray), "n_nonfear_gray": len(nf_gray),
        "fear_precision": (lambda tp, pp: tp / pp if pp else None)(
            sum(r["true"] == "fear" and r["pred"] == "fear" for r in p), sum(r["pred"] == "fear" for r in p)),
    }


def main() -> None:
    gray = json.loads(GRAY.read_text(encoding="utf-8"))
    rows = {r["model"]: r for r in json.loads((RES / "summary.json").read_text(encoding="utf-8"))["rows"]}
    groups = [BASE, *RECIPES]
    data = {g: {s: [describe(f"{g}_s{k}", s, gray, rows[f"{g}_s{k}"]) for k in SEEDS] for s in ("val", "test")}
            for g in groups}
    keys = ["accuracy", "mean_class", "fear", "disgust", "fear_color", "fear_gray", "nonfear_pred_fear",
            "nonfear_gray_pred_fear", "fear_precision"]

    def mean(g, s, k):
        return float(np.mean([d[k] for d in data[g][s]]))

    verdict = {}
    for g in RECIPES:
        d_acc = [data[g]["val"][k]["accuracy"] - data[BASE]["val"][k]["accuracy"] for k in range(3)]
        d_mc = [data[g]["val"][k]["mean_class"] - data[BASE]["val"][k]["mean_class"] for k in range(3)]
        adopt = float(np.mean(d_mc)) > 0 and float(np.mean(d_acc)) >= -ACC_TOL
        verdict[g] = {"val_paired_diff_accuracy": [round(x, 4) for x in d_acc],
                      "val_paired_diff_mean_class": [round(x, 4) for x in d_mc],
                      "val_mean_diff_accuracy": round(float(np.mean(d_acc)), 4),
                      "val_mean_diff_mean_class": round(float(np.mean(d_mc)), 4), "adopt": adopt}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "round8_compare.json").write_text(json.dumps(
        {"rule": "adopt if mean val mean-class > clip_ft and mean val accuracy >= clip_ft - 0.003 (paired seeds 0/1/2)",
         "verdict": verdict,
         "per_model": {f"{g}_s{k}": {s: data[g][s][k] for s in ("val", "test")} for g in groups for k in range(3)},
         "seed_means": {g: {s: {k: round(mean(g, s, k), 4) for k in keys} for s in ("val", "test")} for g in groups}},
        indent=2, ensure_ascii=False), encoding="utf-8")

    names = {BASE: "clip_ft（对照）", **RECIPES}
    L = ["## 判定（val，按 seed 成对，事先定好的规则）", "",
         "| 配方 | Δ val acc（s0 / s1 / s2） | 均值 | Δ val mean-class（s0 / s1 / s2） | 均值 | 采用？ |", "|---|---|---|---|---|---|"]
    for g, v in verdict.items():
        L.append(f"| {names[g]} | {' / '.join(f'{x * 100:+.2f}' for x in v['val_paired_diff_accuracy'])} | "
                 f"{v['val_mean_diff_accuracy'] * 100:+.2f} | {' / '.join(f'{x * 100:+.2f}' for x in v['val_paired_diff_mean_class'])} | "
                 f"{v['val_mean_diff_mean_class'] * 100:+.2f} | {'是' if v['adopt'] else '否'} |")
    for s, n_label in (("val", "val（fear 28 张，其中彩色 / 黑白见下）"), ("test", "test（fear 74 张）")):
        f0 = data[BASE][s][0]
        L += ["", f"## 3 个 seed 的均值：{n_label}", "",
              f"彩色 fear {f0['n_fear_color']} 张、黑白 fear {f0['n_fear_gray']} 张；黑白的非 fear 图 {f0['n_nonfear_gray']} 张。", "",
              "| 配方 | acc | mean-class | fear | disgust | 彩色 fear | 黑白 fear | fear precision | 非 fear 判成 fear（张） | 其中黑白图（张） |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for g in groups:
            L.append(f"| {names[g]} | {mean(g, s, 'accuracy'):.4f} | {mean(g, s, 'mean_class'):.4f} | {mean(g, s, 'fear'):.3f} | "
                     f"{mean(g, s, 'disgust'):.3f} | {mean(g, s, 'fear_color'):.3f} | {mean(g, s, 'fear_gray'):.3f} | "
                     f"{mean(g, s, 'fear_precision'):.3f} | {mean(g, s, 'nonfear_pred_fear'):.1f} | {mean(g, s, 'nonfear_gray_pred_fear'):.1f} |")
    L += ["", "## 逐个模型", "", "| 模型 | val acc | val mean-class | test acc | test mean-class | test fear | test 彩色 fear | test disgust |",
          "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        for k in SEEDS:
            v, t = data[g]["val"][k], data[g]["test"][k]
            L.append(f"| {g}_s{k} | {v['accuracy']:.4f} | {v['mean_class']:.4f} | {t['accuracy']:.4f} | {t['mean_class']:.4f} | "
                     f"{t['fear']:.3f} | {t['fear_color']:.3f} | {t['disgust']:.3f} |")
    (OUT / "round8_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
