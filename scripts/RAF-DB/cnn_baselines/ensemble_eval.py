"""模型集成 + 水平翻转 TTA（本机评测，不训练）。

两步:
  1. 导出概率: 对 CNN export 和 YOLO 裁脸分类 export 里的每个 *_best.pt，在 val 和 test 上各跑一遍原图和水平翻转图，
     把 softmax 概率存成 benchmark_results/RAF-DB/cnn_baselines/probs/<模型>_<split>.npz（已存在就跳过）。
  2. 集成: 对概率取平均。候选包括
       - 每个单模型，不翻转 / 翻转 TTA；
       - 事先定好的组合（同一模型的 3 个 seed、ConvNeXt + y11s 等）；
       - 在 val 上做贪心前向选择（Caruana ensemble selection，可重复选同一个模型）。
     所有候选都按 val accuracy 排序，最终方案只按 val 选；test 只是把选好的方案算一次，不据此改任何东西。

    python scripts/RAF-DB/cnn_baselines/ensemble_eval.py
    python scripts/RAF-DB/cnn_baselines/ensemble_eval.py --skip-dump      # 只重算集成
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_cnn_baselines as ecb  # noqa: E402  (同时设置好 sys.path)
from cnn_models import CLASS_NAMES, load_exported  # noqa: E402
from rafdb_protocol import load_paths  # noqa: E402

PREFIX = "rafdb_detcrop_m20_224_"
DEFAULT_CNN_EXPORT = ecb.PACKAGE_ROOT / "runs" / "RAF-DB" / "colab_cnn_export" / "export"
DEFAULT_OUT = ecb.DEFAULT_OUT / "ensemble"
PROBS_DIR = ecb.DEFAULT_OUT / "probs"


# ---------------------------------------------------------------- 1. 导出概率
def probs_cnn(path: Path, samples, batch: int) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from PIL import Image, ImageOps
    from torchvision import transforms as T

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_exported(path, dev)
    tf = T.Compose([T.Resize((ck["img_size"], ck["img_size"])), T.ToTensor(), T.Normalize(ck["mean"], ck["std"])])
    out, out_f = [], []
    with torch.no_grad():  # fp32（本机 1660S 的 cuDNN fp16 卷积会出 NaN）
        for i in range(0, len(samples), batch):
            ims = [Image.open(p).convert("RGB") for p, _ in samples[i:i + batch]]
            x = torch.stack([tf(im) for im in ims]).to(dev)
            xf = torch.stack([tf(ImageOps.mirror(im)) for im in ims]).to(dev)
            out.append(model(x).float().softmax(1).cpu().numpy())
            out_f.append(model(xf).float().softmax(1).cpu().numpy())
    return np.concatenate(out), np.concatenate(out_f)


def probs_yolo(path: Path, samples, batch: int, device: str) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image, ImageOps
    from ultralytics import YOLO

    model = YOLO(str(path))
    # Ultralytics 的类别是字母序，按名字换成 RAF 官方顺序
    order = [next(i for i, n in model.names.items() if n == c) for c in CLASS_NAMES]
    out, out_f = [], []
    for i in range(0, len(samples), batch):
        ims = [Image.open(p).convert("RGB") for p, _ in samples[i:i + batch]]
        for src, dst in ((ims, out), ([ImageOps.mirror(im) for im in ims], out_f)):
            res = model.predict(src, imgsz=224, device=device, verbose=False)
            dst.append(np.stack([r.probs.data.float().cpu().numpy()[order] for r in res]))
    return np.concatenate(out), np.concatenate(out_f)


def dump_all(models, splits, batch: int, device: str, force: bool) -> None:
    PROBS_DIR.mkdir(parents=True, exist_ok=True)
    for kind, path in models:
        name = path.name.replace(PREFIX, "").replace("_best.pt", "")
        for split, samples in splits.items():
            f = PROBS_DIR / f"{name}_{split}.npz"
            if f.exists() and not force:
                continue
            p, pf = probs_cnn(path, samples, batch) if kind == "cnn" else probs_yolo(path, samples, batch, device)
            labels = np.array([y for _, y in samples])
            np.savez_compressed(f, p=p, p_flip=pf, labels=labels, kind=kind,
                                images=np.array([s.name for s, _ in samples]))
            print(f"{name:14s} {split:4s} acc {np.mean(p.argmax(1) == labels):.4f}  "
                  f"flip-TTA {np.mean((p + pf).argmax(1) == labels):.4f}", flush=True)


# ---------------------------------------------------------------- 2. 集成
def load_probs(names, splits) -> dict:
    data = {}
    for n in names:
        for s in splits:
            z = np.load(PROBS_DIR / f"{n}_{s}.npz")
            data[n, s] = {"p": z["p"], "tta": (z["p"] + z["p_flip"]) / 2, "labels": z["labels"],
                          "kind": str(z["kind"]), "images": z["images"]}
    return data


def score(prob: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    pred = prob.argmax(1)
    acc = float(np.mean(pred == labels))
    mc = float(np.mean([np.mean(pred[labels == c] == c) for c in range(len(CLASS_NAMES))]))
    return acc, mc


def avg(data, members: list[str], split: str, mode: str) -> np.ndarray:
    return np.mean([data[m, split][mode] for m in members], axis=0)


def greedy(data, pool: list[str], mode: str, rounds: int) -> list[str]:
    """Caruana 前向选择: 每轮加入使 val acc（再看 mean-class）最高的模型，可重复；没有提升就停。"""
    labels = data[pool[0], "val"]["labels"]
    chosen: list[str] = []
    best = (-1.0, -1.0)
    for _ in range(rounds):
        cands = [(score(avg(data, chosen + [m], "val", mode), labels), m) for m in pool]
        (sc, m) = max(cands, key=lambda t: t[0])
        if sc <= best:
            break
        best, chosen = sc, chosen + [m]
    return chosen


def describe(members: list[str]) -> str:
    from collections import Counter
    return " + ".join(f"{m}×{k}" if k > 1 else m for m, k in Counter(members).items())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", type=Path, default=DEFAULT_CNN_EXPORT)
    p.add_argument("--yolo-export-dir", type=Path, default=ecb.DEFAULT_YOLO_EXPORT)
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--skip-dump", action="store_true")
    p.add_argument("--force-dump", action="store_true")
    p.add_argument("--greedy-rounds", type=int, default=15)
    args = p.parse_args()

    data_dir = args.data or load_paths()["rafdb_root"] / "two_stage_detcrop" / "data" / "rafdb_detcrop_m20_224"
    models = [("cnn", m) for m in sorted(args.export_dir.resolve().glob("*_best.pt"))]
    models += [("yolo", m) for m in sorted(args.yolo_export_dir.resolve().glob("*_best.pt"))]
    splits = {s: ecb.list_samples(data_dir, s) for s in ("val", "test")}
    if not args.skip_dump:
        dump_all(models, splits, args.batch, args.device, args.force_dump)

    names = [m.name.replace(PREFIX, "").replace("_best.pt", "") for _, m in models]
    data = load_probs(names, splits)
    for n in names:  # 两个 split 的图片顺序必须和第一个模型一致
        for s in splits:
            assert (data[n, s]["images"] == data[names[0], s]["images"]).all(), (n, s)

    def seeds(prefix):
        return [n for n in names if n.rsplit("_s", 1)[0] == prefix]

    fixed = {
        "ConvNeXt-T ×3 seed": seeds("cnxt_augft"),
        "ResNet-50 ×3 seed": seeds("r50_augft"),
        "y11s ×3 seed": seeds("y11s"),
        "MobileNetV3-L ×3 seed": seeds("mnv3l_aug"),
        "ConvNeXt ×3 + y11s ×3": seeds("cnxt_augft") + seeds("y11s"),
        "ConvNeXt ×3 + ResNet-50 ×3": seeds("cnxt_augft") + seeds("r50_augft"),
        "ConvNeXt ×3 + ResNet-50 ×3 + y11s ×3": seeds("cnxt_augft") + seeds("r50_augft") + seeds("y11s"),
        "ConvNeXt ×3 + R50 ×3 + y11s ×3 + y11m": seeds("cnxt_augft") + seeds("r50_augft") + seeds("y11s") + ["y11m_s0"],
        # 第五轮（22k 权重）加入后，在看集成结果之前定下的组合
        "ConvNeXt-T 22k ×3 seed": seeds("cnxt22k_augft"),
        "ConvNeXt-S 22k + ConvNeXt-T 22k ×3": seeds("cnxts22k_augft") + seeds("cnxt22k_augft"),
        "全部 ConvNeXt（T 1k ×3 + T 22k ×3 + S 22k + S 1k）":
            seeds("cnxt_augft") + seeds("cnxt22k_augft") + seeds("cnxts22k_augft") + seeds("cnxts_augft"),
        "全部 ConvNeXt + ResNet-50 ×3":
            seeds("cnxt_augft") + seeds("cnxt22k_augft") + seeds("cnxts22k_augft") + seeds("cnxts_augft")
            + seeds("r50_augft"),
        # 第六轮（ConvNeXt-S 22k 补 seed、ConvNeXt-B 22k、CLIP ViT-B/16）跑之前定下的组合
        "ConvNeXt-S 22k ×3 seed": seeds("cnxts22k_augft"),
        "全部 22k ConvNeXt（T ×3 + S ×3 + B）": seeds("cnxt22k_augft") + seeds("cnxts22k_augft") + seeds("cnxtb22k_augft"),
        "全部 22k ConvNeXt + CLIP": seeds("cnxt22k_augft") + seeds("cnxts22k_augft") + seeds("cnxtb22k_augft")
            + seeds("clipb16_ft"),
        # 第七轮（CLIP 补 seed、ConvNeXt-T 22k 输入 320）跑之前定下的组合
        "CLIP ViT-B/16 ×3 seed": seeds("clipb16_ft"),
        "ConvNeXt-T 22k 320 ×2 seed": seeds("cnxt22k_augft320"),
        "CLIP ×3 + ConvNeXt-S 22k ×3": seeds("clipb16_ft") + seeds("cnxts22k_augft"),
        "全部 22k ConvNeXt（含 320）+ CLIP": seeds("cnxt22k_augft") + seeds("cnxt22k_augft320") + seeds("cnxts22k_augft")
            + seeds("cnxtb22k_augft") + seeds("clipb16_ft"),
        # 第八轮（CLIP 灰度增强 / logit adjustment、ConvNeXt-B 22k 补 seed）：每个配方 3 个 seed 取平均，
        # 和 "CLIP ViT-B/16 ×3 seed" 同一种做法（第八轮的判定规则里写好的“3 个 seed 取平均”）
        "CLIP graybal ×3 seed": seeds("clipb16_ftgraybal"),
        "CLIP gray20 ×3 seed": seeds("clipb16_ftgray20"),
        "CLIP logit adjustment ×3 seed": seeds("clipb16_ftla"),
        "ConvNeXt-B 22k ×3 seed": seeds("cnxtb22k_augft"),
        # 第九轮（蒸馏 CLIP gray20 ×3）：每种学生 3 个 seed 取平均，同一种做法
        "CLIP KD ×3 seed": seeds("clipb16_kd"),
        "ConvNeXt-T 22k KD ×3 seed": seeds("cnxt22k_kd"),
        "MobileNetV3-L KD ×3 seed": seeds("mnv3l_kd"),
    }
    rows = []

    def add(group, label, members, mode):
        r = {"group": group, "name": label, "members": members, "tta": mode == "tta"}
        for s in splits:
            acc, mc = score(avg(data, members, s, mode), data[members[0], s]["labels"])
            r[s] = {"accuracy": round(acc, 6), "mean_class_accuracy": round(mc, 6)}
        rows.append(r)

    for n in names:
        for mode in ("p", "tta"):
            add("单模型", n, [n], mode)
    for label, members in fixed.items():
        if members:
            for mode in ("p", "tta"):
                add("固定组合", label, members, mode)
    for mode in ("p", "tta"):
        g = greedy(data, names, mode, args.greedy_rounds)
        add("贪心选择", describe(g), g, mode)

    rows.sort(key=lambda r: (r["val"]["accuracy"], r["val"]["mean_class_accuracy"]), reverse=True)
    best = rows[0]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"protocol": "average softmax probabilities; tta = mean of original and horizontal flip; "
                     "select on val accuracy (tie: val mean-class); test computed once for reporting",
         "val_selected": best["name"], "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # 选中方案的逐图预测
    sel = avg(data, best["members"], "test", "tta" if best["tta"] else "p")
    labels = data[best["members"][0], "test"]["labels"]
    with (args.out / "val_selected_test_predictions.csv").open("w", encoding="utf-8") as f:
        f.write("image,true,pred,correct\n")
        for img, y, q in zip(data[names[0], "test"]["images"], labels, sel.argmax(1)):
            f.write(f"{img},{CLASS_NAMES[y]},{CLASS_NAMES[q]},{int(y == q)}\n")

    lines = ["| 组 | 方案 | 翻转 TTA | val acc | val mean-class | test acc | test mean-class |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["group"] == "单模型" and r["val"]["accuracy"] < 0.845:
            continue  # 表里只列比较强的单模型，完整结果在 summary.json
        mark = " ★" if r is best else ""
        lines.append(f"| {r['group']} | {r['name']}{mark} | {'是' if r['tta'] else '否'} | "
                     f"{r['val']['accuracy']:.4f} | {r['val']['mean_class_accuracy']:.4f} | "
                     f"{r['test']['accuracy']:.4f} | {r['test']['mean_class_accuracy']:.4f} |")
    lines += ["", "★ = 按 val accuracy 选出的方案。集成 = softmax 概率取平均；翻转 TTA = 原图和水平翻转图的概率取平均。",
              "单模型只列 val ≥ 0.845 的，完整结果在 summary.json。数据: 检测器裁脸, 224, 统一划分 v1。"]
    (args.out / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
