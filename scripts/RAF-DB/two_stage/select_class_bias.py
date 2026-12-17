"""给 fear / disgust 的 log 概率加偏置：只在 val 上选，test 只用一次。

背景见 benchmark_results/RAF-DB/error_analysis/fear_disgust/README.md：两类都是 precision 高、recall 低，
disgust 判错时真类多半排第二。预测改成 argmax(log p + b)，b 只在 fear 和 disgust 上非零。

用法（概率来自 benchmark_two_stage_detcrop.py --save-probs）:
  python select_class_bias.py select --probs <run>/class_bias/val_*_probs.npz --out <run>/class_bias
  python select_class_bias.py test   --probs <run>/class_bias/test_*_probs.npz --out <run>/class_bias

选择规则（先定好，再看 val 结果）:
  - 网格: fear、disgust 各取 0, 0.25, ..., 3.0（共 169 组）。
  - 只保留 val accuracy 不低于不加偏置时的组合；其中 val mean-class accuracy 最高的入选；
    并列时取 accuracy 更高的，再并列取偏置之和更小的。
  - 另外在 val 上做 1000 次 bootstrap，每次按同样规则选一次，只用来报告选择是否稳定，不改变结果。
test 子命令只读 val_selection.json，并且只能跑一次（test_result.json 已存在就拒绝）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detcrop_common as dc  # noqa: E402

CLASSES = list(dc.CLASS_NAMES)
TARGETS = ["fear", "disgust"]
GRID = [round(v, 2) for v in np.arange(0, 3.001, 0.25)]
GRAY_FLAGS = dc.PACKAGE_ROOT / "benchmark_results" / "RAF-DB" / "error_analysis" / "fear_disgust" / "gray_flags.json"


def load(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    z = np.load(path)
    assert list(z["classes"]) == CLASSES, z["classes"]
    return z["images"].tolist(), z["targets"].astype(int), z["probs"].astype(np.float64)


def bias_of(fear: float, disgust: float) -> np.ndarray:
    return dc.class_bias_vector({"fear": fear, "disgust": disgust})


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    per = {c: round(float((pred[y == k] == k).mean()), 6) for k, c in enumerate(CLASSES)}
    out = {"accuracy": round(float((pred == y).mean()), 6), "mean_class_accuracy": round(float(np.mean(list(per.values()))), 6),
           "per_class_accuracy": per}
    for c in TARGETS:
        k = CLASSES.index(c)
        tp = int(((pred == k) & (y == k)).sum())
        out[c] = {"n_true": int((y == k).sum()), "n_pred": int((pred == k).sum()), "tp": tp,
                  "recall": round(tp / max(1, int((y == k).sum())), 4), "precision": round(tp / max(1, int((pred == k).sum())), 4)}
    return out


def choose(acc: np.ndarray, mc: np.ndarray, combos: list[tuple[float, float]]) -> int:
    """规则: acc >= 不加偏置的 acc（combos[0] 是 (0,0)），mean-class 最高，再 acc 高，再偏置和小。"""
    ok = np.where(acc >= acc[0] - 1e-12)[0]
    return int(min(ok, key=lambda i: (-round(mc[i], 9), -round(acc[i], 9), sum(combos[i]))))


def cmd_select(args) -> None:
    images, y, p = load(args.probs)
    combos = [(f, d) for f in GRID for d in GRID]
    preds = np.stack([dc.apply_class_bias(p, bias_of(f, d)) for f, d in combos])  # (C, N)
    correct = preds == y
    n = len(y)
    acc = correct.mean(1)
    onehot = np.stack([y == k for k in range(len(CLASSES))])  # (7, N)
    mc = np.mean([correct[:, onehot[k]].mean(1) for k in range(len(CLASSES))], axis=0)
    sel = choose(acc, mc, combos)

    # bootstrap：每次重抽 val，用同样规则再选一次
    rng = np.random.default_rng(0)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(args.bootstrap)], axis=1).astype(np.float64)  # (N, B)
    acc_b = (correct.astype(np.float64) @ w) / n  # (C, B)
    per_b = []
    for k in range(len(CLASSES)):
        num = (correct & onehot[k]).astype(np.float64) @ w
        den = onehot[k].astype(np.float64) @ w
        per_b.append(num / np.maximum(den, 1))
    mc_b = np.mean(per_b, axis=0)
    picks = [choose(acc_b[:, b], mc_b[:, b], combos) for b in range(args.bootstrap)]
    cnt = np.bincount(picks, minlength=len(combos))
    top = [{"fear": combos[i][0], "disgust": combos[i][1], "share": round(cnt[i] / args.bootstrap, 3)} for i in np.argsort(-cnt)[:5]]
    pf = np.array([combos[i][0] for i in picks])
    pd = np.array([combos[i][1] for i in picks])

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "val_grid.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["bias_fear", "bias_disgust", "accuracy", "mean_class_accuracy", "fear_recall", "fear_precision",
                     "disgust_recall", "disgust_precision"])
        for i, (bf, bd) in enumerate(combos):
            m = metrics(y, preds[i])
            wr.writerow([bf, bd, m["accuracy"], m["mean_class_accuracy"], m["fear"]["recall"], m["fear"]["precision"],
                         m["disgust"]["recall"], m["disgust"]["precision"]])
    result = {
        "probs": str(args.probs.resolve()),
        "rule": "grid fear,disgust in 0..3 step 0.25; keep val accuracy >= no-bias val accuracy; maximize val mean-class; "
                "tie -> higher accuracy -> smaller bias sum",
        "bias": {"fear": combos[sel][0], "disgust": combos[sel][1]},
        "val_no_bias": metrics(y, preds[0]),
        "val_selected": metrics(y, preds[sel]),
        "bootstrap": {"n": args.bootstrap, "selected_share": round(cnt[sel] / args.bootstrap, 3), "top_choices": top,
                      "fear_bias_quartiles": np.percentile(pf, [25, 50, 75]).tolist(),
                      "disgust_bias_quartiles": np.percentile(pd, [25, 50, 75]).tolist()},
    }
    (args.out / "val_selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["bias", "bootstrap"]}, ensure_ascii=False))
    for name in ["val_no_bias", "val_selected"]:
        m = result[name]
        print(name, m["accuracy"], m["mean_class_accuracy"], "fear", m["fear"], "disgust", m["disgust"])


def cmd_test(args) -> None:
    out_json = args.out / "test_result.json"
    if out_json.exists():
        raise SystemExit(f"协议 v1: test 只跑一次，{out_json} 已存在")
    sel = json.loads((args.out / "val_selection.json").read_text(encoding="utf-8"))
    images, y, p = load(args.probs)
    b = bias_of(sel["bias"]["fear"], sel["bias"]["disgust"])
    p0, p1 = dc.apply_class_bias(p, None), dc.apply_class_bias(p, b)
    res = {"bias_from_val": sel["bias"], "probs": str(args.probs.resolve()),
           "test_no_bias": metrics(y, p0), "test_with_bias": metrics(y, p1), "changed_predictions": int((p0 != p1).sum())}
    if GRAY_FLAGS.exists():  # 彩色 / 黑白 fear 分开报（见错误分析）
        gray = json.loads(GRAY_FLAGS.read_text(encoding="utf-8"))
        g = np.array([gray[i] for i in images])
        k = CLASSES.index("fear")
        res["fear_recall_by_color"] = {
            t: {"n": int((m & (y == k)).sum()), "no_bias": round(float((p0[m & (y == k)] == k).mean()), 4),
                "with_bias": round(float((p1[m & (y == k)] == k).mean()), 4)} for t, m in (("color", ~g), ("gray", g))}
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.out / "test_predictions_with_bias.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["image_name", "target", "prediction_no_bias", "prediction_with_bias", "correct_with_bias"])
        for i, im in enumerate(images):
            wr.writerow([im, CLASSES[y[i]], CLASSES[p0[i]], CLASSES[p1[i]], bool(p1[i] == y[i])])
    for name in ["test_no_bias", "test_with_bias"]:
        m = res[name]
        print(name, m["accuracy"], m["mean_class_accuracy"], "fear", m["fear"], "disgust", m["disgust"])
    print("changed", res["changed_predictions"], "fear by color", res.get("fear_recall_by_color"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--probs", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--bootstrap", type=int, default=1000)
    t = sub.add_parser("test")
    t.add_argument("--probs", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "select":
        if "test" in args.probs.name:
            raise SystemExit("select 只能用 val 的概率")
        cmd_select(args)
    else:
        if "val" in args.probs.name:
            raise SystemExit("test 子命令要给 test 的概率")
        cmd_test(args)


if __name__ == "__main__":
    main()
