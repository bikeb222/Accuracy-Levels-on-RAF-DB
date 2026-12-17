"""检查整理包内 RAF-DB 模型与数据配置的类别顺序。

- 检测模型 (task=detect) 与检测 data.yaml: names 必须等于 RAF-DB 顺序 CLASS_NAMES。
- 分类模型 (task=classify): Ultralytics 按文件夹名字母序生成 names，这是正常的；只检查集合一致。

用法: python scripts/common/check_class_order.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rafdb_protocol import ALPHABETICAL_CLASS_NAMES, CLASS_NAMES, PACKAGE_ROOT  # noqa: E402


def yaml_names(path: Path) -> list[str] | None:
    lines = path.read_text(encoding="utf-8").splitlines()
    names: dict[int, str] = {}
    in_names = False
    for line in lines:
        if line.strip().startswith("names:"):
            in_names = True
            continue
        if in_names:
            stripped = line.strip()
            if not line.startswith(" ") or ":" not in stripped:
                break
            key, value = stripped.split(":", 1)
            if key.strip().isdigit():
                names[int(key)] = value.strip()
    return [names[i] for i in sorted(names)] if names else None


def main() -> int:
    failures = 0
    print("== data yaml (RAF-DB detection)")
    for path in sorted((PACKAGE_ROOT / "configs" / "RAF-DB").glob("*.yaml")):
        names = yaml_names(path)
        if names is None or len(names) != len(CLASS_NAMES):
            continue
        ok = names == CLASS_NAMES
        failures += not ok
        print(f"[{'OK  ' if ok else 'FAIL'}] {path.relative_to(PACKAGE_ROOT)}: {names}")

    print("== models/RAF-DB")
    from ultralytics import YOLO

    for path in sorted((PACKAGE_ROOT / "models" / "RAF-DB").glob("*.pt")):
        try:
            model = YOLO(str(path))
        except Exception as exc:  # EfficientFace 等非 Ultralytics checkpoint
            print(f"[SKIP] {path.name}: not an Ultralytics model ({type(exc).__name__})")
            continue
        names = [str(model.names[i]).strip().lower() for i in range(len(model.names))]
        if model.task == "detect":
            ok = names == CLASS_NAMES
            rule = "detect: must equal RAF-DB order"
        else:
            ok = names == ALPHABETICAL_CLASS_NAMES
            rule = f"{model.task}: alphabetical is expected, map by name"
        failures += not ok
        print(f"[{'OK  ' if ok else 'FAIL'}] {path.name} ({rule}): {names}")
    print("all ok" if failures == 0 else f"{failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
