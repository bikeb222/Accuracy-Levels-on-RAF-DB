"""RAF-DB 实验统一约定：类别顺序、数据划分、路径。

所有新脚本都应从这里取类别顺序和划分，不要再各自定义。
用法:
    import sys; sys.path.insert(0, "<整理包>/scripts/common")
    from rafdb_protocol import CLASS_NAMES, load_split, load_paths, check_model_names
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PATHS_YAML = PACKAGE_ROOT / "configs" / "paths.yaml"
SPLIT_CSV_V1 = PACKAGE_ROOT / "splits" / "rafdb_split_v1.csv"

# RAF-DB 官方标签 1..7 的顺序。类别编号 = 官方标签 - 1。
# 检测数据集 (YOLO txt) 的 class id 和所有 data.yaml 的 names 都必须按这个顺序。
CLASS_NAMES = ["surprise", "fear", "disgust", "happiness", "sadness", "anger", "neutral"]
NAME_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
OFFICIAL_LABEL_TO_NAME = {index + 1: name for index, name in enumerate(CLASS_NAMES)}

# 注意: Ultralytics 分类任务按文件夹名字母序生成 names
# (anger, disgust, fear, happiness, neutral, sadness, surprise)。
# 分类模型内部一致所以没问题，但不能把分类模型的 class id 直接当 RAF 顺序用，必须按名字映射。
ALPHABETICAL_CLASS_NAMES = sorted(CLASS_NAMES)

SPLIT_SEED = 42
SPLIT_VAL_RATIO = 0.1


def load_paths(paths_yaml: Path = PATHS_YAML) -> dict[str, Path]:
    """读取 configs/paths.yaml，相对路径按 yolo_root 解析。只依赖标准库，支持简单 key: value。"""
    raw: dict[str, str] = {}
    for line in paths_yaml.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        # 允许 Windows 盘符 "X:/..."：只按第一个冒号切 key
        raw[key.strip()] = value.strip().strip('"').strip("'")
    root = Path(raw["yolo_root"])
    if not root.is_absolute():
        root = (PACKAGE_ROOT / root).resolve()
    paths: dict[str, Path] = {"yolo_root": root}
    for key, value in raw.items():
        if key == "yolo_root":
            continue
        path = Path(value)
        paths[key] = path if path.is_absolute() else root / path
    return paths


def read_official_labels(label_file: Path) -> list[dict]:
    """按文件顺序读取 list_patition_label.txt。"""
    rows: list[dict] = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        image_name, label_text = line.split()
        label = int(label_text)
        rows.append(
            {
                "image_name": image_name,
                "official_label": label,
                "class_name": OFFICIAL_LABEL_TO_NAME[label],
                "official_split": "train" if image_name.startswith("train_") else "test",
            }
        )
    return rows


def make_split_v1(rows: list[dict], val_ratio: float = SPLIT_VAL_RATIO, seed: int = SPLIT_SEED) -> list[dict]:
    """复现主线 prepare_rafdb_original_cls.py 的分层抽样逻辑（同一 rng 依标签首次出现顺序依次抽取）。

    rows 必须是 read_official_labels 的原始文件顺序，否则结果不同。
    """
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row["official_split"] == "train":
            grouped[row["official_label"]].append(row)
    rng = random.Random(seed)
    val_names: set[str] = set()
    for items in grouped.values():
        items = list(items)
        rng.shuffle(items)
        val_count = max(1, round(len(items) * val_ratio))
        val_names.update(item["image_name"] for item in items[:val_count])
    out: list[dict] = []
    for row in rows:
        split = row["official_split"]
        if split == "train" and row["image_name"] in val_names:
            split = "val"
        out.append({**row, "split": split})
    return out


def load_split(split_csv: Path = SPLIT_CSV_V1) -> list[dict]:
    """读取统一划分清单。字段: image_name, official_label, class_index, class_name, split。"""
    with split_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["official_label"] = int(row["official_label"])
        row["class_index"] = int(row["class_index"])
    return rows


def check_model_names(model_names: dict | list, expected: list[str] = CLASS_NAMES) -> None:
    """检查 YOLO 检测模型的 names 顺序是否与 RAF-DB 标签顺序一致，不一致直接报错。

    one-step 检测模型曾因 names 为字母序而导致 benchmark 整体错位（0.58 的错误结论）。
    分类模型的 names 是字母序属正常，按名字映射即可，不要对分类模型调用此函数。
    """
    if isinstance(model_names, dict):
        model_names = [model_names[i] for i in range(len(model_names))]
    normalized = [str(name).strip().lower() for name in model_names]
    if normalized != list(expected):
        raise ValueError(f"model names {normalized} != expected order {list(expected)}")
