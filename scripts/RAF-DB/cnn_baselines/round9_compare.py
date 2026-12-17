"""第九轮（把 CLIP gray20 ×3 蒸馏成单个模型）的成对比较和事先定好的判定。

读 eval_cnn_baselines.py 写的 summary.json 和逐图预测 CSV、ensemble_eval.py 写的 ensemble/summary.json（老师 ×3 的数字），
以及 fear/disgust 错误分析里的 gray_flags.json。每种学生 3 个 seed，和同配方、不蒸馏的基线 3 个 seed 按 seed 成对比较。

判定规则（第九轮开跑前写在 README 里）:
  蒸馏有用 = 3 个 seed 的 val accuracy 均值高于基线均值。mean-class、成对差、fear / disgust 只做描述。
  CLIP 学生另外看能不能接近老师 ×3（固定组合 val 0.9062），报告"补上了多少差距"=(学生 − 基线)/(老师 − 基线)。

    python scripts/RAF-DB/cnn_baselines/round9_compare.py
输出: benchmark_results/RAF-DB/cnn_baselines/round9/{round9_compare.json, round9_tables.md}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from round8_compare import GRAY, RES, SEEDS, describe

OUT = RES / "round9"
PAIRS = {  # 学生: (基线, 说明)
    "clipb16_kd": ("clipb16_ftgray20", "CLIP ViT-B/16（同结构）"),
    "cnxt22k_kd": ("cnxt22k_augft", "ConvNeXt-T 22k"),
    "mnv3l_kd": ("mnv3l_aug", "MobileNetV3-L"),
}
TEACHER = "CLIP gray20 ×3 seed"


def main() -> None:
    gray = json.loads(GRAY.read_text(encoding="utf-8"))
    rows = {r["model"]: r for r in json.loads((RES / "summary.json").read_text(encoding="utf-8"))["rows"]}
    ens = json.loads((RES / "ensemble" / "summary.json").read_text(encoding="utf-8"))["rows"]
    teacher = next(r for r in ens if r["name"] == TEACHER and not r["tta"])
    t_val, t_test = teacher["val"]["accuracy"], teacher["test"]["accuracy"]
    groups = [g for s, (b, _) in PAIRS.items() for g in (b, s)]
    data = {g: {s: [describe(f"{g}_s{k}", s, gray, rows[f"{g}_s{k}"]) for k in SEEDS] for s in ("val", "test")}
            for g in groups}
    keys = ["accuracy", "mean_class", "fear", "disgust", "fear_color", "nonfear_pred_fear", "fear_precision"]

    def mean(g, s, k):
        return float(np.mean([d[k] for d in data[g][s]]))

    verdict = {}
    for st, (base, _) in PAIRS.items():
        d = {s: {k: [data[st][s][i][k] - data[base][s][i][k] for i in range(3)] for k in ("accuracy", "mean_class")}
             for s in ("val", "test")}
        v = {"baseline": base,
             "val_paired_diff_accuracy": [round(x, 4) for x in d["val"]["accuracy"]],
             "val_paired_diff_mean_class": [round(x, 4) for x in d["val"]["mean_class"]],
             "val_mean_diff_accuracy": round(float(np.mean(d["val"]["accuracy"])), 4),
             "val_mean_diff_mean_class": round(float(np.mean(d["val"]["mean_class"])), 4),
             "test_mean_diff_accuracy": round(float(np.mean(d["test"]["accuracy"])), 4),
             "test_mean_diff_mean_class": round(float(np.mean(d["test"]["mean_class"])), 4),
             "kd_helps": float(np.mean(d["val"]["accuracy"])) > 0}
        if st == "clipb16_kd":
            for s, t in (("val", t_val), ("test", t_test)):
                b, x = mean(base, s, "accuracy"), mean(st, s, "accuracy")
                v[f"{s}_gap_closed_to_teacher"] = round((x - b) / (t - b), 3)
        verdict[st] = v

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "round9_compare.json").write_text(json.dumps(
        {"rule": "KD helps if mean val accuracy over seeds 0/1/2 > same-recipe non-KD baseline mean",
         "teacher": {"name": TEACHER, "val_accuracy": t_val, "test_accuracy": t_test,
                     "val_mean_class": teacher["val"]["mean_class_accuracy"],
                     "test_mean_class": teacher["test"]["mean_class_accuracy"]},
         "verdict": verdict,
         "per_model": {f"{g}_s{k}": {s: data[g][s][k] for s in ("val", "test")} for g in groups for k in SEEDS},
         "seed_means": {g: {s: {k: round(mean(g, s, k), 4) for k in keys} for s in ("val", "test")} for g in groups}},
        indent=2, ensure_ascii=False), encoding="utf-8")

    L = ["## 判定（val，按 seed 成对，事先定好的规则：val accuracy 均值高于基线）", "",
         "| 学生 | 基线 | Δ val acc（s0 / s1 / s2） | 均值 | Δ val mean-class 均值 | Δ test acc 均值 | Δ test mean-class 均值 | 蒸馏有用？ |",
         "|---|---|---|---|---|---|---|---|"]
    for st, v in verdict.items():
        L.append(f"| {PAIRS[st][1]} | `{v['baseline']}` | {' / '.join(f'{x * 100:+.2f}' for x in v['val_paired_diff_accuracy'])} | "
                 f"{v['val_mean_diff_accuracy'] * 100:+.2f} | {v['val_mean_diff_mean_class'] * 100:+.2f} | "
                 f"{v['test_mean_diff_accuracy'] * 100:+.2f} | {v['test_mean_diff_mean_class'] * 100:+.2f} | {'是' if v['kd_helps'] else '否'} |")
    c = verdict["clipb16_kd"]
    L += ["", f"老师（{TEACHER}，固定组合，不翻转）：val {t_val:.4f}、test {t_test:.4f}。"
              f"CLIP 学生补上了基线到老师差距的 {c['val_gap_closed_to_teacher'] * 100:.0f}%（val）/ "
              f"{c['test_gap_closed_to_teacher'] * 100:.0f}%（test）。"]
    for s in ("val", "test"):
        L += ["", f"## 3 个 seed 的均值：{s}", "",
              "| 模型组 | acc | mean-class | fear | disgust | 彩色 fear | fear precision | 非 fear 判成 fear（张） |",
              "|---|---|---|---|---|---|---|---|"]
        for g in groups:
            L.append(f"| `{g}` | {mean(g, s, 'accuracy'):.4f} | {mean(g, s, 'mean_class'):.4f} | {mean(g, s, 'fear'):.3f} | "
                     f"{mean(g, s, 'disgust'):.3f} | {mean(g, s, 'fear_color'):.3f} | {mean(g, s, 'fear_precision'):.3f} | "
                     f"{mean(g, s, 'nonfear_pred_fear'):.1f} |")
        L.append(f"| 老师 ×3 | {teacher[s]['accuracy']:.4f} | {teacher[s]['mean_class_accuracy']:.4f} | | | | | |")
    L += ["", "## 逐个模型", "", "| 模型 | val acc | val mean-class | test acc | test mean-class | test fear | test disgust |",
          "|---|---|---|---|---|---|---|"]
    for g in groups:
        for k in SEEDS:
            v, t = data[g]["val"][k], data[g]["test"][k]
            L.append(f"| {g}_s{k} | {v['accuracy']:.4f} | {v['mean_class']:.4f} | {t['accuracy']:.4f} | {t['mean_class']:.4f} | "
                     f"{t['fear']:.3f} | {t['disgust']:.3f} |")
    (OUT / "round9_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
