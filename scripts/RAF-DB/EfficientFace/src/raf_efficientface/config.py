from __future__ import annotations

import json
from pathlib import Path


def load_json_config(path: str | Path) -> dict:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    data["config_path"] = str(config_path)
    return data
