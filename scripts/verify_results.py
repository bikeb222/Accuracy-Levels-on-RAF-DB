"""Check published training histories and aggregate evaluation counts offline."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent results in {context}")


def key(row):
    return row["split"], row["protocol"], row["model"]


def main():
    runs = rows("runs.csv")
    check(len({r["run"] for r in runs}) == len(runs) == 77, "runs")
    epochs = 0
    for r in runs:
        p = ROOT / r["history"]
        check((ROOT / r["config"]).is_file(), r["config"])
        history = json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else rows(p)
        check(len(history) == int(r["epochs_logged"]), p)
        epochs += len(history)
    check(epochs == 7460, "epoch total")
    print(f"{len(runs)} training records, {epochs:,} epochs", dict(Counter(r["status"] for r in runs)))

    classes = defaultdict(list)
    for r in rows("classes.csv"):
        classes[key(r)].append(r)
    evaluations = rows("evaluations.csv")
    scores = {key(r): r for r in evaluations}
    check(len(evaluations) == len(scores) == 397 and scores.keys() == classes.keys(), "evaluation keys")
    for k, r in scores.items():
        group = classes[k]
        n, correct = int(r["n"]), int(r["correct"])
        check(n == {"val": 1226, "test": 3068}[r["split"]], k)
        check(len(group) == len({c["target"] for c in group}) == 7, k)
        check(sum(int(c["n"]) for c in group) == n, k)
        check(sum(int(c["tp"]) for c in group) == correct, k)
        check(abs(float(r["acc_pct"]) - 100 * correct / n) < 1e-6, k)
        uar = sum(int(c["tp"]) / int(c["n"]) for c in group) * 100 / 7
        check(abs(float(r["uar_pct"]) - uar) < 1e-6, k)
        if r["joint"]:
            joint = int(r["joint"])
            check(abs(float(r["joint_pct"]) - 100 * joint / n) < 1e-6, k)
            check(joint + int(r["low_iou_correct"]) + int(r["no_box_correct"]) == correct, k)
    print("397 evaluations and 2,779 class rows agree on counts, accuracy and UAR.")
    for split, expected in [("val", 37), ("test", 43)]:
        pairs = [r for r in rows("endpoint-pairs.csv") if r["split"] == split]
        check(len(pairs) == len({(x["one_step"], x["automatic"]) for x in pairs}) == 104, split)
        flips = 0
        for r in pairs:
            deltas = []
            for prefix in ("labels_", "joint_"):
                delta = int(r[prefix + "only_b"]) - int(r[prefix + "only_a"])
                check(delta == int(r[prefix + "net"]), r["automatic"])
                deltas.append(delta)
            flips += deltas[0] * deltas[1] < 0
        check(flips == expected, split)
        print(f"{split}: {flips}/{len(pairs)} rankings reversed.")
    kd = [r for r in rows("seed-pairs.csv") if r["direction"] == "D7" and r["split"] == "test"]
    check(len(kd) == 9 and sum(int(r["correct_b"]) > int(r["correct_a"]) for r in kd) == 8, "KD")
    print("Distillation improved 8 of 9 paired test runs.")


if __name__ == "__main__":
    main()
