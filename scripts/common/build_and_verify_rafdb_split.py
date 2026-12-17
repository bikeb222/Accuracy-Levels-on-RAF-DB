"""生成统一划分清单 splits/rafdb_split_v1.csv，并核对现有各份派生数据集是否与它一致。

用法:
    python scripts/common/build_and_verify_rafdb_split.py            # 生成 + 核对
    python scripts/common/build_and_verify_rafdb_split.py --verify-only

核对结果写到 splits/rafdb_split_v1_verification.json。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rafdb_protocol import (  # noqa: E402
    CLASS_NAMES,
    NAME_TO_INDEX,
    PACKAGE_ROOT,
    SPLIT_CSV_V1,
    load_paths,
    load_split,
    make_split_v1,
    read_official_labels,
)

FIELDS = ["image_name", "official_label", "class_index", "class_name", "split"]


def write_split(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "image_name": row["image_name"],
                    "official_label": row["official_label"],
                    "class_index": NAME_TO_INDEX[row["class_name"]],
                    "class_name": row["class_name"],
                    "split": row["split"],
                }
            )


# ---- 各种派生数据集 -> {image_name: (split, class_name or None)} ----

def from_manifest_jsonl(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["image_name"]] = (row["split"], row["class_name"])
    return out


def from_manifest_csv(path: Path) -> dict:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["image_name"]: (row["split"], row["class_name"]) for row in csv.DictReader(handle)}


def from_class_folders(root: Path, splits: list[str]) -> dict:
    """<root>/<split>/<class_name>/<image>.jpg；裁脸数据可能改了扩展名或加后缀，按 stem 前缀还原。"""
    out = {}
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            for image in class_dir.iterdir():
                if image.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    stem = image.stem.replace("_aligned", "")
                    out[f"{stem}.jpg"] = (split, class_dir.name.lower())
    return out


def from_yolo_det(root: Path, label_dir_for_split: dict[str, Path] | None = None) -> dict:
    """YOLO 检测数据: <root>/{train,val,test}.txt 列出图片路径，labels/<split>/<stem>.txt 首列为 class id。"""
    out = {}
    for split in ["train", "val", "test"]:
        list_file = root / f"{split}.txt"
        if not list_file.exists():
            continue
        for line in list_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            name = Path(line.replace("\\", "/")).name
            class_name = None
            for candidate in [root / "labels" / split / f"{Path(name).stem}.txt", root / "labels" / f"{Path(name).stem}.txt"]:
                if candidate.exists():
                    values = candidate.read_text(encoding="utf-8").split()
                    if values:
                        class_name = CLASS_NAMES[int(values[0])]
                    break
            out[name] = (split, class_name)
    return out


def from_yolo_det_folder(images_dir: Path, labels_dir: Path, split: str) -> dict:
    out = {}
    for image in sorted(images_dir.glob("*.jpg")):
        label = labels_dir / f"{image.stem}.txt"
        values = label.read_text(encoding="utf-8").split() if label.exists() else []
        out[image.name] = (split, CLASS_NAMES[int(values[0])] if values else None)
    return out


def compare(name: str, found: dict, reference: dict, expect_splits: set[str]) -> dict:
    ref_subset = {k: v for k, v in reference.items() if v[0] in expect_splits}
    missing = sorted(set(ref_subset) - set(found))
    extra = sorted(set(found) - set(reference))
    split_mismatch = sorted(k for k, v in found.items() if k in reference and v[0] != reference[k][0])
    label_mismatch = sorted(
        k for k, v in found.items() if k in reference and v[1] is not None and v[1] != reference[k][1]
    )
    counts = Counter(v[0] for v in found.values())
    ok = not (missing or extra or split_mismatch or label_mismatch)
    return {
        "dataset": name,
        "ok": ok,
        "counts": dict(counts),
        "num_missing": len(missing),
        "num_extra": len(extra),
        "num_split_mismatch": len(split_mismatch),
        "num_label_mismatch": len(label_mismatch),
        "examples": {
            "missing": missing[:5],
            "extra": extra[:5],
            "split_mismatch": split_mismatch[:5],
            "label_mismatch": label_mismatch[:5],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    paths = load_paths()
    rafdb = paths["rafdb_root"]

    if not args.verify_only:
        rows = make_split_v1(read_official_labels(paths["rafdb_label_file"]))
        write_split(rows, SPLIT_CSV_V1)
        print(f"wrote {SPLIT_CSV_V1} ({len(rows)} rows)")

    split_rows = load_split()
    reference = {row["image_name"]: (row["split"], row["class_name"]) for row in split_rows}

    bench = paths["rafdb_benchmark_root"]
    candidates = [
        ("yolov8n_cls_original manifest", lambda: from_manifest_jsonl(rafdb / "yolov8n_cls_original/data/rafdb_original_cls/manifest.jsonl"), {"train", "val", "test"}),
        ("yolov8n_cls_original folders", lambda: from_class_folders(rafdb / "yolov8n_cls_original/data/rafdb_original_cls", ["train", "val", "test"]), {"train", "val", "test"}),
        ("yolov8n_cls_cropped manifest", lambda: from_manifest_jsonl(rafdb / "yolov8n_cls_cropped/data/rafdb_face_cls_100/manifest.jsonl"), {"train", "val", "test"}),
        ("yolov8n_cls_cropped folders", lambda: from_class_folders(rafdb / "yolov8n_cls_cropped/data/rafdb_face_cls_100", ["train", "val", "test"]), {"train", "val", "test"}),
        ("EfficientFace manifest", lambda: from_manifest_csv(rafdb / "EfficientFace/data/processed/rafdb_official_crop_margin15_224/manifest.csv"), {"train", "val", "test"}),
        ("yolo_detection_datasets official_bbox", lambda: from_yolo_det(rafdb / "yolo_detection_datasets/rafdb_yolo_official_bbox"), {"train", "val", "test"}),
        ("yolo_detection_datasets widerface_bbox", lambda: from_yolo_det(rafdb / "yolo_detection_datasets/rafdb_yolo_widerface_bbox"), {"train", "val", "test"}),
        ("Benchmark cls original (test)", lambda: from_class_folders(bench / "cls/rafdb_original_cls", ["test"]), {"test"}),
        ("Benchmark cls face_100 (test)", lambda: from_class_folders(bench / "cls/rafdb_face_cls_100", ["test"]), {"test"}),
        (
            "Benchmark det official_bbox (test)",
            lambda: from_yolo_det_folder(bench / "detection/rafdb_yolo_official_bbox/images/test", bench / "detection/rafdb_yolo_official_bbox/labels/test", "test"),
            {"test"},
        ),
        (
            "Benchmark det widerface_bbox (test)",
            lambda: from_yolo_det_folder(bench / "detection/rafdb_yolo_widerface_bbox/images/test", bench / "detection/rafdb_yolo_widerface_bbox/labels/test", "test"),
            {"test"},
        ),
    ]

    results = []
    for name, loader, expect in candidates:
        try:
            found = loader()
        except FileNotFoundError as exc:
            results.append({"dataset": name, "ok": None, "error": f"not found: {exc.filename}"})
            continue
        if not found:
            results.append({"dataset": name, "ok": None, "error": "no samples found"})
            continue
        results.append(compare(name, found, reference, expect))

    summary = {
        "split_csv": str(SPLIT_CSV_V1.relative_to(PACKAGE_ROOT)),
        "split_counts": dict(Counter(row["split"] for row in split_rows)),
        "class_order": CLASS_NAMES,
        "results": results,
        "not_checkable": [
            "Colab Drive 上的 single_yolov8/data/rafdb_original_cls 与 onestep_yolov8n/data/rafdb_original_det"
            "（主线分类和 one-step 实际训练用的那份）不在本机；它们由同一脚本、同一 seed 生成，理论上与本地一致。"
        ],
    }
    out_path = SPLIT_CSV_V1.with_name("rafdb_split_v1_verification.json")
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for item in results:
        status = {True: "OK  ", False: "DIFF", None: "SKIP"}[item["ok"]]
        detail = item.get("error") or (
            f"counts={item['counts']} missing={item['num_missing']} extra={item['num_extra']} "
            f"split_mismatch={item['num_split_mismatch']} label_mismatch={item['num_label_mismatch']}"
        )
        print(f"[{status}] {item['dataset']}: {detail}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
