"""真两阶段 benchmark: WiderFace 检测 -> 取置信度最高的框裁脸 -> 裁脸分类器。

推理规则（不看官方框）:
  - 在 conf >= det_conf 的检测框中按 box_rule 选一个（conf: 置信度最高; area: 面积最大; area_conf: 面积x置信度最大），
    用 detcrop_common.crop_face 裁成 224。RAF-DB 约 30% 的图有多张脸，约 7% 的图置信度最高的框不是被标注的那张脸。
  - 没有框: 整图缩放后交给同一个分类器（fallback），并单独计数。
  主指标 accuracy 含 fallback；strict_accuracy 把没检到算错。

协议 v1:
  1. 先在 val 上扫 box_rule x det_conf x margin:   --split val
  2. 用 val 选出的参数在 test 上只跑一次: --split test --params-from <val 的 summary.json>

另外输出两个参照（同一 split）:
  - official_box: 用官方人脸框裁（检测器完美时的上限）
  - full_image_baseline: 原图分类主线模型（imgsz 640）在同一 split 上的成绩

分类器两种（--classifier-kind）:
  - yolo（默认）: 一个 Ultralytics 分类模型。
  - cnn: 一个或多个 cnn_baselines 导出的 *_best.pt（ConvNeXt、CLIP 等）。每个模型按自己记录的
    img_size / mean / std 预处理（和 eval_cnn_baselines.py 相同），fp32 推理；多个模型时 softmax 概率取平均。
    例: 3 个 CLIP seed 取平均
      --classifier-kind cnn --classifier <export>/rafdb_detcrop_m20_224_clipb16_ft_s{0,1,2}_best.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import detcrop_common as dc

PKG = dc.PACKAGE_ROOT
DEFAULT_BASELINE = PKG / "models" / "RAF-DB" / "rafdb_yolov8n_cls_original_best_acc0.869948.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--classifier", type=Path, nargs="+", required=True,
                   help="yolo: 一个分类模型；cnn: 一个或多个导出的 *_best.pt（多个时概率取平均）")
    p.add_argument("--classifier-kind", choices=["yolo", "cnn"], default="yolo")
    p.add_argument("--detector", type=Path, default=dc.DEFAULT_DETECTOR)
    p.add_argument("--cls-imgsz", type=int, default=dc.CROP_SIZE, help="只对 yolo 分类器有效；cnn 用导出时记录的尺寸")
    p.add_argument("--det-confs", default="0.05,0.10,0.25")
    p.add_argument("--margins", default="0.10,0.20,0.30")
    p.add_argument("--box-rules", default="conf,area,area_conf", help="多张脸时选哪个框: " + ",".join(dc.BOX_RULES))
    p.add_argument("--params-from", type=Path, default=None, help="val 的 summary.json；给定时只跑其 selected 参数")
    p.add_argument("--baseline-classifier", type=Path, default=DEFAULT_BASELINE)
    p.add_argument("--baseline-imgsz", type=int, default=640)
    p.add_argument("--no-baseline", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--save-probs", action="store_true",
                   help="另存选中参数下每张图的 7 类概率（<split>_<run>_probs.npz），给 select_class_bias.py 用")
    return p.parse_args()


def metrics(targets: list[int], preds: list[int], valid: list[bool] | None = None) -> dict:
    t = np.array(targets)
    p = np.array(preds)
    correct = t == p
    per_class = {}
    for k, name in enumerate(dc.CLASS_NAMES):
        mask = t == k
        per_class[name] = round(float(correct[mask].mean()), 6) if mask.any() else None
    cm = np.zeros((7, 7), dtype=int)
    for a, b in zip(t, p):
        cm[a, b] += 1
    out = {
        "num_images": int(len(t)),
        "accuracy": round(float(correct.mean()), 6),
        "mean_class_accuracy": round(float(np.mean([v for v in per_class.values() if v is not None])), 6),
        "per_class_accuracy": per_class,
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    }
    if valid is not None:
        v = np.array(valid)
        out["strict_accuracy"] = round(float((correct & v).mean()), 6)
    return out


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = dc.load_paths()
    image_dir, bbox_dir = paths["rafdb_original_images"], paths["rafdb_bbox_dir"]
    rows = [r for r in dc.load_split() if r["split"] == args.split]
    targets = [r["class_index"] for r in rows]

    if args.params_from:
        sel = json.loads(args.params_from.read_text(encoding="utf-8"))["selected"]
        det_confs, margins, rules = [sel["det_conf"]], [sel["margin"]], [sel["box_rule"]]
        if args.split == "test":
            print(f"test 只跑一次，参数来自 val: {sel}")
    else:
        if args.split == "test":
            raise SystemExit("协议 v1: test 必须用 --params-from <val summary.json>，不能在 test 上扫参数")
        det_confs = [float(x) for x in args.det_confs.split(",")]
        margins = [float(x) for x in args.margins.split(",")]
        rules = args.box_rules.split(",")
    for r in rules:
        if r not in dc.BOX_RULES:
            raise SystemExit(f"unknown box rule {r}; choose from {list(dc.BOX_RULES)}")

    t0 = time.time()
    detector = YOLO(str(args.detector.resolve()))
    clf = dc.Classifier(args.classifier, args.classifier_kind, args.cls_imgsz, args.device, args.batch)

    n = len(rows)
    sources = [str(image_dir / r["image_name"]) for r in rows]
    dets = dc.detect(detector, sources, conf=min(det_confs), batch=32, device=args.device)
    officials = [dc.read_official_bbox(bbox_dir, r["image_name"]) for r in rows]
    print(f"detection: {time.time() - t0:.0f}s")

    # chosen[(rule, dconf)][i] = 检测框下标或 None
    chosen = {}
    for rule in rules:
        for dconf in det_confs:
            chosen[(rule, dconf)] = [dc.pick_box(b, c, rule, dconf) for b, c in dets]

    # 每张原图只读一次，只保留 224 的裁片；同一个框在不同规则下只裁一次
    crop_keys, crop_imgs = [], []         # key = (i, box_index, margin)
    fallback_imgs: list = []
    off_crops: dict[float, list] = {m: [] for m in margins}
    for i, (s, ob) in enumerate(zip(sources, officials)):
        need = sorted({ch[i] for ch in chosen.values() if ch[i] is not None})
        with Image.open(s) as im:
            im = im.convert("RGB")
            fallback_imgs.append(dc.full_image_as_crop(im))
            for m in margins:
                off_crops[m].append(dc.crop_face(im, ob, margin=m))
                for j in need:
                    crop_keys.append((i, j, m))
                    crop_imgs.append(dc.crop_face(im, dets[i][0][j], margin=m))
    print(f"cropping: {time.time() - t0:.0f}s ({len(crop_imgs)} det crops)")

    fb_prob = clf.predict_proba(fallback_imgs)
    del fallback_imgs
    fb_pred, fb_conf = fb_prob.argmax(1).tolist(), fb_prob.max(1).tolist()
    cprob = clf.predict_proba(crop_imgs)
    del crop_imgs
    crop_prob = dict(zip(crop_keys, cprob))
    crop_pred = {k: int(v.argmax()) for k, v in crop_prob.items()}
    crop_conf = {k: float(v.max()) for k, v in crop_prob.items()}

    runs, per_image = [], {}
    for (rule, dconf), ch in chosen.items():
        ious = [dc.box_iou(dets[i][0][ch[i]], officials[i]) if ch[i] is not None else 0.0 for i in range(n)]
        has = [ch[i] is not None for i in range(n)]
        iou_ok = [has[i] and ious[i] >= 0.5 for i in range(n)]
        for m in margins:
            preds = [crop_pred[(i, ch[i], m)] if has[i] else fb_pred[i] for i in range(n)]
            res = metrics(targets, preds, valid=has)
            res.update({
                "box_rule": rule, "det_conf": dconf, "margin": m,
                "num_no_detection": int(n - sum(has)),
                "chosen_box_iou50_rate": round(sum(iou_ok) / n, 6),
                "accuracy_when_box_iou50": round(
                    float(np.mean([preds[i] == targets[i] for i in range(n) if iou_ok[i]])), 6) if any(iou_ok) else None,
            })
            key = f"{rule}_conf{dconf:.2f}_m{m:.2f}"
            res["run_name"] = key
            runs.append(res)
            per_image[key] = [
                {
                    "image_name": rows[i]["image_name"],
                    "target": dc.CLASS_NAMES[targets[i]],
                    "prediction": dc.CLASS_NAMES[preds[i]],
                    "correct": preds[i] == targets[i],
                    "used": "det" if has[i] else "fallback_full_image",
                    "cls_conf": round(crop_conf[(i, ch[i], m)] if has[i] else fb_conf[i], 4),
                    "num_dets": len(dets[i][1]),
                    "det_conf": round(float(dets[i][1][ch[i]]), 4) if has[i] else "",
                    "box_iou_vs_official": round(ious[i], 4),
                }
                for i in range(n)
            ]
            print(json.dumps({k: res[k] for k in ["run_name", "accuracy", "mean_class_accuracy", "strict_accuracy", "num_no_detection", "chosen_box_iou50_rate"]}))

    best = max(runs, key=lambda r: (r["accuracy"], r["mean_class_accuracy"]))
    selected = {"box_rule": best["box_rule"], "det_conf": best["det_conf"], "margin": best["margin"], "run_name": best["run_name"]}
    if args.save_probs:
        ch, m = chosen[(best["box_rule"], best["det_conf"])], best["margin"]
        np.savez_compressed(out_dir / f"{args.split}_{best['run_name']}_probs.npz",
                            images=np.array([r["image_name"] for r in rows]), targets=np.array(targets),
                            probs=np.stack([crop_prob[(i, ch[i], m)] if ch[i] is not None else fb_prob[i] for i in range(n)]),
                            used_det=np.array([ch[i] is not None for i in range(n)]),
                            classes=np.array(dc.CLASS_NAMES))

    # 参照 1: 官方框裁脸（检测器完美时的上限），用选中的 margin
    op, _ = clf.predict(off_crops[best["margin"]])
    del off_crops
    official_ref = metrics(targets, op)
    official_ref["margin"] = best["margin"]

    # 参照 2: 原图分类主线模型（整图）
    baseline = None
    if not args.no_baseline and args.baseline_classifier.exists():
        base = YOLO(str(args.baseline_classifier.resolve()))
        bmap = dc.classifier_name_to_index(base)
        bp, _ = dc.classify(base, sources, args.baseline_imgsz, bmap, args.device, 32)
        baseline = metrics(targets, bp)
        baseline.update({"model": str(args.baseline_classifier), "imgsz": args.baseline_imgsz})

    with (out_dir / f"{args.split}_{best['run_name']}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[best["run_name"]][0].keys()))
        w.writeheader()
        w.writerows(per_image[best["run_name"]])

    summary = {
        "split": args.split,
        "protocol": "split v1; params chosen on val; test run once" if args.split == "test" else "split v1; val sweep",
        "detector": str(args.detector.resolve()),
        "classifier": [str(p.resolve()) for p in args.classifier],
        "classifier_kind": args.classifier_kind,
        "classifier_combine": "mean of softmax probabilities" if len(args.classifier) > 1 else "single model",
        "cls_imgsz": args.cls_imgsz if args.classifier_kind == "yolo" else "from each exported checkpoint",
        "inference_rule": "pick one box among dets with conf >= det_conf by box_rule -> square crop with margin -> classifier; no box -> full image to same classifier",
        "selected": selected,
        "best": best,
        "runs": runs,
        "reference_official_box_crop": official_ref,
        "reference_full_image_baseline": baseline,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    brief = {
        "selected": selected,
        "two_stage_accuracy": best["accuracy"], "two_stage_mean_class": best["mean_class_accuracy"],
        "strict_accuracy": best["strict_accuracy"], "no_det": best["num_no_detection"],
        "official_box_accuracy": official_ref["accuracy"], "official_box_mean_class": official_ref["mean_class_accuracy"],
        "full_image_baseline_accuracy": baseline and baseline["accuracy"],
        "full_image_baseline_mean_class": baseline and baseline["mean_class_accuracy"],
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
