"""Dataset loaders + integrity checks."""
from __future__ import annotations
import json
from pathlib import Path

import config


def load_main_dataset() -> dict:
    p = config.DATA_DIR / "mt_dataset.json"
    if not p.exists():
        raise SystemExit(
            f"{p} not found. Run `python data/build_dataset.py` first.")
    data = json.loads(p.read_text())
    _check_dataset(data)
    return data


def load_adversarial() -> dict:
    p = config.DATA_DIR / "adversarial.json"
    return json.loads(p.read_text())


def load_human_annotations() -> dict:
    p = config.DATA_DIR / "human_annotations.json"
    if not p.exists():
        raise SystemExit(
            f"{p} not found. Either fill out "
            f"data/human_annotations_template.csv and run "
            f"`python data/csv_to_json.py`, or run "
            f"`python data/build_simulated_annotations.py` for a "
            f"simulated set.")
    return json.loads(p.read_text())


def _check_dataset(data: dict) -> None:
    items = data["items"]
    if len(items) < 40 or len(items) > 60:
        raise ValueError(f"Expected 40–60 items, got {len(items)}")
    required = {"id", "source", "reference", "system_A", "system_B"}
    for it in items:
        missing = required - set(it.keys())
        if missing:
            raise ValueError(f"Item {it.get('id')} missing fields: {missing}")
        for k in ("source", "reference", "system_A", "system_B"):
            if not isinstance(it[k], str) or not it[k].strip():
                raise ValueError(f"Item {it['id']}: {k} is empty")
