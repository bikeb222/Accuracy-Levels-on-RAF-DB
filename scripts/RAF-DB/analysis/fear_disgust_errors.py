"""fear / disgust 错误分析。只读已有的预测和概率，不重新跑模型。

数据来源:
  - benchmark_results/RAF-DB/cnn_baselines/probs/<model>_{val,test}.npz
      37 个裁脸分类器在裁脸数据（选框正确时）上的 softmax 概率
  - benchmark_results/RAF-DB/two_stage_detcrop/<run>/<split>_*_predictions.csv
      完整两阶段的逐张预测（y11s、单个 CLIP、CLIP x3）
  - benchmark_results/RAF-DB/predictions/yolov8n_cls_original_benchmark_original_cls/imgsz640.csv
      原图分类主线（只有 test）
  - RAF-DB Annotation/manual（性别、人种、年龄段）、Annotation/boundingbox（人脸框）、原图（是否黑白）
输出: benchmark_results/RAF-DB/error_analysis/fear_disgust/
  summary.json、tables.md、fear_disgust_images.csv、gallery_<split>_<class>.jpg

协议: 这里只做描述性统计。会被拿来选参数的诊断（给某一类加偏置的曲线）只在 val 上算，不碰 test。
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG / "scripts" / "RAF-DB" / "two_stage"))
import detcrop_common as dc  # noqa: E402

CLASSES = list(dc.CLASS_NAMES)
TARGETS = ["fear", "disgust"]
SPLITS = ["val", "test"]
BR = PKG / "benchmark_results" / "RAF-DB"
PROBS = BR / "cnn_baselines" / "probs"
OUT = BR / "error_analysis" / "fear_disgust"
CLIP = ["clipb16_ft_s0", "clipb16_ft_s1", "clipb16_ft_s2"]
TWO_STAGE = {
    "two-stage YOLO11s": "rafdb_detcrop_m20_224_y11s_s0",
    "two-stage CLIP s2": "rafdb_detcrop_m20_224_clipb16_ft_s2",
    "two-stage CLIP x3": "rafdb_detcrop_m20_224_clipb16_ft_x3",
}
AGE = ["0-3", "4-19", "20-39", "40-69", "70+"]
GENDER = ["male", "female", "unsure"]
RACE = ["Caucasian", "African-American", "Asian"]


def load_probs() -> dict[str, dict[str, dict]]:
    """model -> split -> {images, labels, p}；检查所有模型的图片顺序和标签一致。"""
    out: dict[str, dict[str, dict]] = {}
    for f in sorted(PROBS.glob("*_val.npz")):
        name = f.name[:-len("_val.npz")]
        out[name] = {}
        for s in SPLITS:
            z = np.load(PROBS / f"{name}_{s}.npz")
            out[name][s] = {"images": z["images"].tolist(), "labels": z["labels"], "p": z["p"].astype(np.float64)}
    ref = out[CLIP[0]]
    for name, d in out.items():
        for s in SPLITS:
            assert d[s]["images"] == ref[s]["images"], name
            assert (d[s]["labels"] == ref[s]["labels"]).all(), name
    return out


def read_pred_csv(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as f:
        return {r["image_name"]: r["prediction"] for r in csv.DictReader(f)}


def manual_attrs(ann_dir: Path, image: str) -> tuple[int, int, int]:
    lines = (ann_dir / image.replace(".jpg", "_manu_attri.txt")).read_text(encoding="utf-8").split()
    gender, race, age = (int(v) for v in lines[-3:])
    return gender, race, age


def is_gray(path: Path) -> bool:
    with Image.open(path) as im:
        if im.mode in ("L", "1", "LA"):
            return True
        im = im.convert("RGB")
        im.thumbnail((96, 96))
        a = np.asarray(im, dtype=np.int16)
    return float(np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean()) < 4.0


def gray_flags(img_dir: Path, names: list[str]) -> dict[str, bool]:
    """所有图片是否黑白，缓存在 gray_flags.json（fear_disgust_gray_counterfactual.py 也读它）。"""
    cache = OUT / "gray_flags.json"
    flags = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    todo = [n for n in names if n not in flags]
    for n in todo:
        flags[n] = is_gray(img_dir / n)
    if todo:
        cache.write_text(json.dumps(flags, sort_keys=True), encoding="utf-8")
    return flags


def id_of(image: str) -> int:
    return int(Path(image).stem.split("_")[1])


def id_deciles(images: list[str], y: np.ndarray, gray: dict[str, bool], pred: np.ndarray | None) -> list[dict]:
    """按图片编号分成 10 段，每段的类别构成、黑白比例，有预测时再给准确率。"""
    num = np.array([id_of(i) for i in images])
    g = np.array([gray[i] for i in images])
    edges = np.percentile(num, np.linspace(0, 100, 11))
    b = np.clip(np.searchsorted(edges, num, side="right") - 1, 0, 9)
    rows = []
    for d in range(10):
        m = b == d
        row = {"ids": f"{int(edges[d])}-{int(edges[d + 1])}", "n": int(m.sum()), "gray": round(float(g[m].mean()), 3),
               "mix": {c: round(float((y[m] == k).mean()), 3) for k, c in enumerate(CLASSES)},
               "n_fear": int((m & (y == 1)).sum()), "n_disgust": int((m & (y == 2)).sum())}
        if pred is not None:
            row["acc"] = round(float((pred[m] == y[m]).mean()), 4)
        rows.append(row)
    return rows


def class_stats(true: list[str], pred: list[str], c: str) -> dict:
    t, p = np.array(true), np.array(pred)
    row, col = Counter(p[t == c].tolist()), Counter(t[p == c].tolist())
    n_true, n_pred = int((t == c).sum()), int((p == c).sum())
    tp = int(((t == c) & (p == c)).sum())
    return {
        "n_true": n_true, "n_pred": n_pred, "tp": tp,
        "recall": round(tp / n_true, 4) if n_true else None,
        "precision": round(tp / n_pred, 4) if n_pred else None,
        "true_c_predicted_as": dict(row.most_common()),
        "predicted_c_actually": dict(col.most_common()),
    }


def bias_curve(p: np.ndarray, y: np.ndarray, k: int, offsets) -> list[dict]:
    """给第 k 类的 log 概率加 b 后的 val 指标。"""
    rows = []
    for b in offsets:
        q = np.log(p + 1e-12)
        q[:, k] += b
        pred = q.argmax(1)
        per = [float((pred[y == j] == j).mean()) for j in range(len(CLASSES))]
        tp = int(((pred == k) & (y == k)).sum())
        rows.append({"offset": b, "accuracy": round(float((pred == y).mean()), 4),
                     "mean_class": round(float(np.mean(per)), 4),
                     "recall": round(tp / max(1, int((y == k).sum())), 4),
                     "precision": round(tp / max(1, int((pred == k).sum())), 4),
                     "n_pred": int((pred == k).sum())})
    return rows


def gallery(items: list[dict], crop_root: Path, path: Path, title: str, cols: int = 8) -> None:
    if not items:
        return
    tw, th, cap = 176, 176, 40
    rows = (len(items) + cols - 1) // cols
    W, H = cols * tw, rows * (th + cap) + 36
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    try:
        f, fb = ImageFont.truetype("arial.ttf", 13), ImageFont.truetype("arialbd.ttf", 18)
    except OSError:
        f = fb = ImageFont.load_default()
    d.text((8, 8), title, fill="black", font=fb)
    for i, it in enumerate(items):
        x, y = (i % cols) * tw, 36 + (i // cols) * (th + cap)
        with Image.open(crop_root / it["split"] / it["label"] / it["image"]) as im:
            sheet.paste(im.convert("RGB").resize((tw - 4, th - 4)), (x + 2, y + 2))
        d.text((x + 4, y + th), f"{it['pred']} {it['p_pred']:.2f} (true {it['p_true']:.2f})", fill="black", font=f)
        d.text((x + 4, y + th + 15), f"{it['image'][:-4]}  {it['k']}/37 ok", fill=(90, 90, 90), font=f)
    sheet.save(path, quality=90)


def md_table(header: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = dc.load_paths()
    ann_dir = paths["rafdb_root"] / "Annotation-20260408T151927Z-3-001" / "Annotation" / "manual"
    img_dir, bbox_dir = paths["rafdb_original_images"], paths["rafdb_bbox_dir"]
    crop_root = paths["rafdb_root"] / "two_stage_detcrop" / "data" / "rafdb_detcrop_m20_224"
    split_rows = dc.load_split()
    gray = gray_flags(img_dir, [r["image_name"] for r in split_rows])

    probs = load_probs()
    models = sorted(probs)
    summary: dict = {"models_for_difficulty": models, "splits": {}}
    md: list[str] = ["# fear / disgust 错误分析：自动生成的表", "",
                     "由 `scripts/RAF-DB/analysis/fear_disgust_errors.py` 生成。“裁脸”指裁脸数据（选框正确时）上的概率；"
                     "“两阶段”是完整流程的逐张预测；k/37 是 37 个裁脸分类器里判对的个数。", ""]

    # 训练集构成
    train = [r for r in split_rows if r["split"] == "train"]
    tc = Counter(r["class_name"] for r in train)
    summary["train_counts"] = {c: tc[c] for c in CLASSES}
    md += ["## 训练集各类张数（统一划分 v1）", "",
           md_table(CLASSES, [[f"{tc[c]}（{tc[c] / len(train):.1%}）" for c in CLASSES]]), ""]

    per_image: list[dict] = []
    split_data: dict[str, tuple] = {}
    for s in SPLITS:
        ref = probs[CLIP[0]][s]
        images, y = ref["images"], ref["labels"]
        true_names = [CLASSES[i] for i in y]
        p3 = np.mean([probs[m][s]["p"] for m in CLIP], axis=0)
        pred3 = p3.argmax(1)
        split_data[s] = (images, y, pred3)
        correct = np.stack([probs[m][s]["p"].argmax(1) == y for m in models])  # (models, N)
        k = correct.sum(0)
        maj_wrong = []
        for j in range(len(images)):
            votes = Counter(int(probs[m][s]["p"][j].argmax()) for m in models)
            maj_wrong.append(votes.most_common(1)[0])

        predictors: dict[str, list[str]] = {"crop CLIP x3": [CLASSES[i] for i in pred3]}
        for seed in CLIP:
            predictors[f"crop {seed}"] = [CLASSES[i] for i in probs[seed][s]["p"].argmax(1)]
        for label, run in TWO_STAGE.items():
            f = next((BR / "two_stage_detcrop" / run).glob(f"{s}_*_predictions.csv"))
            m = read_pred_csv(f)
            predictors[label] = [m[i] for i in images]
        if s == "test":
            m = read_pred_csv(BR / "predictions" / "yolov8n_cls_original_benchmark_original_cls" / "imgsz640.csv")
            predictors["full-image mainline"] = [m[i] for i in images]

        sp: dict = {"n": len(images), "classes": {}}
        for c in TARGETS:
            sp["classes"][c] = {name: class_stats(true_names, pr, c) for name, pr in predictors.items()}
        summary["splits"][s] = sp

        # 37 个模型里判对的个数（难度）
        diff = {}
        groups = {c: np.array(true_names) == c for c in TARGETS}
        groups["other 5 classes"] = ~np.isin(np.array(true_names), TARGETS)
        for g, mask in groups.items():
            kk = k[mask]
            diff[g] = {"n": int(mask.sum()), "k=0": round(float((kk == 0).mean()), 4),
                       "k<=9": round(float((kk <= 9).mean()), 4), "k>=28": round(float((kk >= 28).mean()), 4),
                       "k=37": round(float((kk == 37).mean()), 4), "mean_k": round(float(kk.mean()), 2)}
        sp["difficulty"] = diff

        # CLIP x3 裁脸错误: 真类排第几、概率多大
        rank_info = {}
        for c in TARGETS:
            ci = CLASSES.index(c)
            err = (y == ci) & (pred3 != ci)
            ranks = (p3[err] > p3[err, ci][:, None]).sum(1) + 1
            rank_info[c] = {"n_err": int(err.sum()), "true_rank2": int((ranks == 2).sum()),
                            "true_rank3plus": int((ranks >= 3).sum()),
                            "median_p_true": round(float(np.median(p3[err, ci])), 3) if err.any() else None,
                            "median_p_pred": round(float(np.median(p3[err].max(1))), 3) if err.any() else None}
        sp["clip3_crop_error_ranks"] = rank_info

        # 3 个 CLIP seed 是否一致
        seeds = np.stack([probs[m][s]["p"].argmax(1) for m in CLIP])
        sp["clip_seed_agreement"] = {}
        for c in TARGETS:
            mask = y == CLASSES.index(c)
            ok = seeds[:, mask] == CLASSES.index(c)
            sp["clip_seed_agreement"][c] = {"all3_right": int(ok.all(0).sum()), "all3_wrong": int((~ok).all(0).sum()),
                                            "mixed": int(mask.sum() - ok.all(0).sum() - (~ok).all(0).sum())}

        # 只在 val 上: 给 fear / disgust 加偏置
        if s == "val":
            offsets = [round(v, 2) for v in np.arange(0, 3.01, 0.25)]
            sp["val_bias_curve_clip3"] = {c: bias_curve(p3, y, CLASSES.index(c), offsets) for c in TARGETS}

        for j, img in enumerate(images):
            if true_names[j] not in TARGETS:
                continue
            ci = int(y[j])
            g, r, a = manual_attrs(ann_dir, img)
            x1, y1, x2, y2 = dc.read_official_bbox(bbox_dir, img)
            per_image.append({
                "image": img, "split": s, "label": true_names[j],
                "pred": CLASSES[int(pred3[j])], "p_true": float(p3[j, ci]), "p_pred": float(p3[j].max()),
                "k": int(k[j]), "majority": CLASSES[maj_wrong[j][0]], "majority_votes": maj_wrong[j][1],
                **{name.replace(" ", "_"): pr[j] for name, pr in predictors.items() if not name.startswith("crop clipb16")},
                "gender": GENDER[g], "race": RACE[r], "age": AGE[a],
                "face_px": round(float(np.sqrt(max(0, x2 - x1) * max(0, y2 - y1))), 1),
                "gray": gray[img],
            })

    # 属性切片（val+test 合并，CLIP x3 裁脸）
    attr: dict = {}
    for c in TARGETS:
        rows = [r for r in per_image if r["label"] == c]
        sizes = np.array([r["face_px"] for r in rows])
        t1, t2 = np.percentile(sizes, [33.3, 66.7])
        attr[c] = {"face_px_terciles": [round(float(t1), 1), round(float(t2), 1)]}
        keyf = {"age": lambda r: r["age"], "gender": lambda r: r["gender"], "race": lambda r: r["race"],
                "gray": lambda r: "gray" if r["gray"] else "color",
                "face_size": lambda r: "small" if r["face_px"] < t1 else ("medium" if r["face_px"] < t2 else "large")}
        for name, kf in keyf.items():
            buckets: dict[str, list[bool]] = {}
            for r in rows:
                buckets.setdefault(kf(r), []).append(r["pred"] == c)
            attr[c][name] = {b: {"n": len(v), "acc": round(float(np.mean(v)), 3)} for b, v in sorted(buckets.items())}
    summary["attributes_val_test_clip3_crop"] = attr
    # 训练集里 fear / disgust 的年龄构成，对照全体
    tr_age = {c: Counter(AGE[manual_attrs(ann_dir, r["image_name"])[2]] for r in train if r["class_name"] == c) for c in TARGETS}
    tr_age["all"] = Counter(AGE[manual_attrs(ann_dir, r["image_name"])[2]] for r in train)
    summary["train_age_mix"] = {c: {a: v[a] for a in AGE} for c, v in tr_age.items()}

    # 主线 vs CLIP x3 两阶段（test fear / disgust 的互补）
    comp = {}
    for c in TARGETS:
        rows = [r for r in per_image if r["split"] == "test" and r["label"] == c]
        a = np.array([r["full-image_mainline"] == c for r in rows])
        b = np.array([r["two-stage_CLIP_x3"] == c for r in rows])
        comp[c] = {"n": len(rows), "both_right": int((a & b).sum()), "only_mainline": int((a & ~b).sum()),
                   "only_two_stage_clip3": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum())}
    summary["test_mainline_vs_two_stage_clip3"] = comp

    # 黑白图: 各类占比（train/val/test），val+test 上 CLIP x3 裁脸按 类别 x 黑白 的准确率
    gsec: dict = {"share": {}, "acc_val_test_clip3_crop": {}, "pred_fear_rate_nonfear": {}, "fear_by_size": {}}
    for s in ["train", *SPLITS]:
        rows = [r for r in split_rows if r["split"] == s]
        gsec["share"][s] = {c: round(float(np.mean([gray[r["image_name"]] for r in rows if r["class_name"] == c])), 3)
                            for c in CLASSES}
        gsec["share"][s]["all"] = round(float(np.mean([gray[r["image_name"]] for r in rows])), 3)
    vt_img = [i for s in SPLITS for i in split_data[s][0]]
    vt_y = np.concatenate([split_data[s][1] for s in SPLITS])
    vt_p = np.concatenate([split_data[s][2] for s in SPLITS])
    vt_g = np.array([gray[i] for i in vt_img])
    for k, c in enumerate(CLASSES + ["all"]):
        m = (vt_y == k) if c != "all" else np.ones_like(vt_g)
        gsec["acc_val_test_clip3_crop"][c] = {
            t: {"n": int((m & sel).sum()), "acc": round(float((vt_p[m & sel] == vt_y[m & sel]).mean()), 3)}
            for t, sel in (("color", ~vt_g), ("gray", vt_g))}
    fi = CLASSES.index("fear")
    for t, sel in (("color", ~vt_g), ("gray", vt_g)):
        m = sel & (vt_y != fi)
        gsec["pred_fear_rate_nonfear"][t] = {"n": int(m.sum()), "pred_fear": int((vt_p[m] == fi).sum())}
    t1, t2 = attr["fear"]["face_px_terciles"]
    for r in (r for r in per_image if r["label"] == "fear"):
        size = "small" if r["face_px"] < t1 else ("medium" if r["face_px"] < t2 else "large")
        gsec["fear_by_size"].setdefault(size, {}).setdefault("gray" if r["gray"] else "color", []).append(r["pred"] == "fear")
    gsec["fear_by_size"] = {sz: {t: {"n": len(v), "acc": round(float(np.mean(v)), 3)} for t, v in sorted(d.items())}
                            for sz, d in gsec["fear_by_size"].items()}
    summary["grayscale"] = gsec
    cf_path = OUT / "gray_counterfactual.json"  # fear_disgust_gray_counterfactual.py 的输出（要 GPU）
    if cf_path.exists():
        summary["gray_counterfactual"] = json.loads(cf_path.read_text(encoding="utf-8"))

    # 图片编号: RAF-DB 的编号不是随机的，fear 几乎全在一段编号里
    idsec: dict = {}
    tr = [r for r in split_rows if r["split"] == "train"]
    idsec["train"] = {"deciles": id_deciles([r["image_name"] for r in tr],
                                            np.array([CLASSES.index(r["class_name"]) for r in tr]), gray, None)}
    for s in SPLITS:
        images, y, pred = split_data[s]
        dec = id_deciles(images, y, gray, pred)
        lo, hi = (int(v) for v in max(dec, key=lambda d: d["n_fear"])["ids"].split("-"))
        num = np.array([id_of(i) for i in images])
        blk = (num >= lo) & (num <= hi)
        inside = {c: {"in_n": int((blk & (y == k)).sum()),
                      "in_acc": round(float((pred[blk & (y == k)] == k).mean()), 3) if (blk & (y == k)).any() else None,
                      "out_n": int((~blk & (y == k)).sum()),
                      "out_acc": round(float((pred[~blk & (y == k)] == k).mean()), 3) if (~blk & (y == k)).any() else None}
                  for k, c in enumerate(CLASSES)}
        fm = np.where(y == fi)[0]
        fm = fm[np.argsort(num[fm])]
        seq = " ".join(f"{num[j]}{'G' if gray[images[j]] else 'c'}{'+' if pred[j] == fi else '-'}" for j in fm)
        idsec[s] = {"deciles": dec, "fear_block": [lo, hi], "per_class_in_vs_out_block": inside, "fear_sequence": seq}
    summary["image_id"] = idsec

    # 逐张清单
    keys = list(dict.fromkeys(kk for r in per_image for kk in r))  # 主线只有 test 列
    with (OUT / "fear_disgust_images.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in per_image:
            w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})

    # 错误图集（CLIP x3 裁脸错的，按 k 从小到大）
    for s in SPLITS:
        for c in TARGETS:
            errs = sorted([r for r in per_image if r["split"] == s and r["label"] == c and r["pred"] != c],
                          key=lambda r: (r["k"], r["pred"], -r["p_pred"]))
            gallery(errs, crop_root, OUT / f"gallery_{s}_{c}.jpg",
                    f"{s} {c}: CLIP x3 crop errors ({len(errs)}), sorted by how many of 37 models got it right")

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 表
    for s in SPLITS:
        sp = summary["splits"][s]
        for c in TARGETS:
            rows = []
            for name, st in sp["classes"][c].items():
                go = ", ".join(f"{kk} {v}" for kk, v in st["true_c_predicted_as"].items() if kk != c)
                came = ", ".join(f"{kk} {v}" for kk, v in st["predicted_c_actually"].items() if kk != c)
                rows.append([name, st["n_true"], st["recall"], st["n_pred"], st["precision"], go, came])
            md += [f"## {s} · {c}：错到哪里、谁被错判成它", "",
                   md_table(["预测器", "真实张数", "recall", "预测成它的张数", "precision", f"{c} 被判成", f"被判成 {c} 的其实是"], rows), ""]
        rows = [[g, v["n"], v["mean_k"], v["k=0"], v["k<=9"], v["k>=28"], v["k=37"]] for g, v in sp["difficulty"].items()]
        md += [f"## {s} · 37 个裁脸分类器里判对的个数 k", "",
               md_table(["类别", "张数", "平均 k", "k=0", "k≤9", "k≥28", "k=37"], rows), ""]
        rows = [[c, v["n_err"], v["true_rank2"], v["true_rank3plus"], v["median_p_true"], v["median_p_pred"]]
                for c, v in sp["clip3_crop_error_ranks"].items()]
        md += [f"## {s} · CLIP ×3 裁脸错误里真类的排名", "",
               md_table(["类别", "错误数", "真类排第 2", "排第 3 及以后", "真类概率中位数", "预测类概率中位数"], rows), ""]
        rows = [[c, v["all3_right"], v["mixed"], v["all3_wrong"]] for c, v in sp["clip_seed_agreement"].items()]
        md += [f"## {s} · 3 个 CLIP seed 是否一致", "", md_table(["类别", "3 个都对", "有对有错", "3 个都错"], rows), ""]
    for c in TARGETS:
        rows = [[r["offset"], r["n_pred"], r["recall"], r["precision"], r["accuracy"], r["mean_class"]]
                for r in summary["splits"]["val"]["val_bias_curve_clip3"][c]]
        md += [f"## 只在 val 上：给 {c} 的 log 概率加偏置（CLIP ×3 裁脸）", "",
               md_table(["偏置", f"预测成 {c} 的张数", "recall", "precision", "总 accuracy", "mean-class"], rows), ""]
    for c in TARGETS:
        md += [f"## val+test · {c} 按属性切片（CLIP ×3 裁脸，准确率和张数）", ""]
        for name, v in attr[c].items():
            if name == "face_px_terciles":
                md.append(f"- 人脸大小三分位（官方框面积开方，像素）：{v[0]} / {v[1]}")
                continue
            md.append(f"- {name}: " + "，".join(f"{b} {x['acc']:.2f}（{x['n']}）" for b, x in v.items()))
        md.append("")
    md += ["## 训练集年龄段构成", "",
           md_table(["类别"] + AGE, [[c] + [f"{v[a]}（{v[a] / max(1, sum(v.values())):.0%}）" for a in AGE]
                                    for c, v in summary["train_age_mix"].items()]), ""]
    md += ["## test：原图分类主线 vs 两阶段 CLIP ×3", "",
           md_table(["类别", "张数", "都对", "只有主线对", "只有 CLIP ×3 对", "都错"],
                    [[c, v["n"], v["both_right"], v["only_mainline"], v["only_two_stage_clip3"], v["both_wrong"]]
                     for c, v in comp.items()]), ""]
    md += ["## 黑白图占比（按原图判定：缩到 96px 后通道差均值 < 4）", "",
           md_table(["划分"] + CLASSES + ["全体"], [[s] + [f"{v[c]:.0%}" for c in CLASSES + ["all"]]
                                                for s, v in gsec["share"].items()]), "",
           "## val+test · CLIP ×3 裁脸按 彩色 / 黑白 的准确率", "",
           md_table(["类别", "彩色 张数", "彩色 准确率", "黑白 张数", "黑白 准确率"],
                    [[c, v["color"]["n"], v["color"]["acc"], v["gray"]["n"], v["gray"]["acc"]]
                     for c, v in gsec["acc_val_test_clip3_crop"].items()]), "",
           "- 非 fear 图被判成 fear: " + "，".join(f"{t} {v['pred_fear']}/{v['n']}（{v['pred_fear'] / v['n']:.2%}）"
                                                for t, v in gsec["pred_fear_rate_nonfear"].items()),
           "- fear 按人脸大小 × 彩色/黑白: " + "；".join(
               f"{sz} " + "，".join(f"{t} {x['acc']:.2f}（{x['n']}）" for t, x in d.items())
               for sz, d in sorted(gsec["fear_by_size"].items(), key=lambda kv: ["small", "medium", "large"].index(kv[0]))), ""]
    if "gray_counterfactual" in summary:
        rows = []
        for s, v in summary["gray_counterfactual"]["splits"].items():
            o, g = v["per_class"]["original"], v["per_class"]["grayscale"]
            rows.append([s, v["n_color"], f"{v['accuracy']['original']} → {v['accuracy']['grayscale']}",
                         f"{o['fear']['acc']} → {g['fear']['acc']}（{o['fear']['n']}）",
                         f"{o['disgust']['acc']} → {g['disgust']['acc']}（{o['disgust']['n']}）",
                         f"{v['nonfear_predicted_fear']['original']} → {v['nonfear_predicted_fear']['grayscale']}",
                         f"{v['fear_mean_p_fear']['original']} → {v['fear_mean_p_fear']['grayscale']}", v["pred_changed"]])
        md += ["## 反事实：彩色图的裁脸转成黑白再用 CLIP ×3 分类（原始 → 黑白）", "",
               md_table(["划分", "彩色图张数", "总准确率", "fear 准确率（张数）", "disgust 准确率（张数）",
                         "非 fear 判成 fear", "fear 图的平均 fear 概率", "预测变了的张数"], rows), ""]
    md += ["## 图片编号的十分段：类别构成、黑白比例、CLIP ×3 裁脸准确率", ""]
    for s, v in idsec.items():
        rows = [[d["ids"], d["n"], d.get("acc", "—"), f"{d['gray']:.0%}", d["n_fear"], d["n_disgust"],
                 " ".join(f"{c[:3]} {x:.0%}" for c, x in d["mix"].items() if x >= 0.005)] for d in v["deciles"]]
        md += [f"### {s}", "", md_table(["编号段", "张数", "准确率", "黑白", "fear", "disgust", "类别构成"], rows), ""]
        if "fear_block" in v:
            lo, hi = v["fear_block"]
            md += [f"fear 最多的一段是 {lo}-{hi}。这段里外各类的准确率：", "",
                   md_table(["类别", "段内张数", "段内准确率", "段外张数", "段外准确率"],
                            [[c, x["in_n"], x["in_acc"], x["out_n"], x["out_acc"]]
                             for c, x in v["per_class_in_vs_out_block"].items()]), "",
                   f"{s} 的 fear 按编号排开（G 黑白、c 彩色；+ 判对、- 判错）：", "", "```", v["fear_sequence"], "```", ""]
    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
