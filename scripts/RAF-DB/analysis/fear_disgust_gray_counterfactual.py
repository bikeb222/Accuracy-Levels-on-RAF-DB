"""反事实检验: 把 val+test 里彩色图的裁脸转成黑白，用 CLIP x3 重新分类，看 fear 会不会因此变好。

背景: fear 里黑白图 CLIP x3 判对 87%，彩色图只有 30%。如果模型把“黑白”当成 fear 的线索，
彩色 fear 转黑白后应该明显变好，非 fear 转黑白后也应该更多被判成 fear；如果变化很小，
说明差别来自图片本身（来源、拍摄方式），不是颜色。

要 GPU 和 yolo 环境（和两阶段 benchmark 一样）:
  python scripts/RAF-DB/analysis/fear_disgust_gray_counterfactual.py
  第八轮的灰度配方: 加 --prefix clipb16_ftgraybal / clipb16_ftgray20 / clipb16_ftla
输出: benchmark_results/RAF-DB/error_analysis/fear_disgust/gray_counterfactual.json（其他前缀写 gray_counterfactual_<前缀>.json）
      （fear_disgust_errors.py 读到它就会把结果写进 tables.md）
黑白判定和 fear_disgust_errors.py 共用 gray_flags.json，没有就先跑那个脚本。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG / "scripts" / "RAF-DB" / "two_stage"))
import detcrop_common as dc  # noqa: E402

CLASSES = list(dc.CLASS_NAMES)
OUT = PKG / "benchmark_results" / "RAF-DB" / "error_analysis" / "fear_disgust"
PROBS = PKG / "benchmark_results" / "RAF-DB" / "cnn_baselines" / "probs"
EXPORT = PKG / "runs" / "RAF-DB" / "colab_cnn_export" / "export"


def per_class(y: np.ndarray, pred: np.ndarray) -> dict:
    return {c: {"n": int((y == k).sum()), "acc": round(float((pred[y == k] == k).mean()), 4) if (y == k).any() else None}
            for k, c in enumerate(CLASSES)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="clipb16_ft", help="3 个 seed 的模型名前缀，例如 clipb16_ftgraybal（第八轮）")
    args = ap.parse_args()
    pre = args.prefix
    out_path = OUT / ("gray_counterfactual.json" if pre == "clipb16_ft" else f"gray_counterfactual_{pre}.json")
    gray = json.loads((OUT / "gray_flags.json").read_text(encoding="utf-8"))
    crop_root = dc.load_paths()["rafdb_root"] / "two_stage_detcrop" / "data" / "rafdb_detcrop_m20_224"
    clf = dc.Classifier([EXPORT / f"rafdb_detcrop_m20_224_{pre}_s{k}_best.pt" for k in range(3)], "cnn", dc.CROP_SIZE, None, 64)
    fear = CLASSES.index("fear")
    out: dict = {"what": f"{pre} x3 on colour crops, original vs converted to grayscale", "splits": {}}
    for s in ["val", "test"]:
        zs = [np.load(PROBS / f"{pre}_s{k}_{s}.npz") for k in range(3)]
        images, y_all = zs[0]["images"].tolist(), zs[0]["labels"]
        p_orig_all = np.mean([z["p"] for z in zs], axis=0)
        idx = np.array([i for i, im in enumerate(images) if not gray[im]])
        y = y_all[idx]
        crops = [Image.open(crop_root / s / CLASSES[y_all[i]] / images[i]).convert("L").convert("RGB") for i in idx]
        p_gray = np.zeros((len(crops), len(CLASSES)))
        with clf.torch.no_grad():  # 和 Classifier.predict 一样，只是要整行概率
            for m, tf in clf.models:
                for a in range(0, len(crops), clf.batch):
                    x = clf.torch.stack([tf(im) for im in crops[a:a + clf.batch]]).to(clf.dev)
                    p_gray[a:a + len(x)] += m(x).float().softmax(1).cpu().numpy()
        p_gray /= len(clf.models)
        po, pg = p_orig_all[idx].argmax(1), p_gray.argmax(1)
        nonfear = y != fear
        out["splits"][s] = {
            "n_color": int(len(idx)),
            "accuracy": {"original": round(float((po == y).mean()), 4), "grayscale": round(float((pg == y).mean()), 4)},
            "per_class": {"original": per_class(y, po), "grayscale": per_class(y, pg)},
            "nonfear_predicted_fear": {"original": int((po[nonfear] == fear).sum()), "grayscale": int((pg[nonfear] == fear).sum()),
                                       "n_nonfear": int(nonfear.sum())},
            "fear_mean_p_fear": {"original": round(float(p_orig_all[idx][y == fear, fear].mean()), 4),
                                 "grayscale": round(float(p_gray[y == fear, fear].mean()), 4)},
            "pred_changed": int((po != pg).sum()),
        }
        print(s, json.dumps(out["splits"][s]["accuracy"]), "fear",
              out["splits"][s]["per_class"]["original"]["fear"], "->", out["splits"][s]["per_class"]["grayscale"]["fear"], flush=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done: {out_path}")


if __name__ == "__main__":
    main()
