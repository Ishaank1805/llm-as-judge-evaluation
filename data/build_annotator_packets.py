"""Generate per-annotator CSV files for distribution.

Reads data/mt_dataset.json, writes:
  data/annotator_packets/annotator_1.csv
  data/annotator_packets/annotator_2.csv
  data/annotator_packets/annotator_3.csv

Each CSV has 50 rows, one per item, with columns:
  item_id, source, reference, translation_A, translation_B,
  score_A, score_B, preference, confidence, notes

The A/B labels are shuffled per item per annotator so system identity
is not leaked. The mapping is recorded in
  data/annotator_packets/_label_keys.json
which is used by csv_to_json.py to re-map filled CSVs back to the
canonical system_A / system_B labels before computing IAA.

Usage:
    python data/build_annotator_packets.py
"""
from __future__ import annotations
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

DATASET   = config.DATA_DIR / "mt_dataset.json"
OUT_DIR   = config.DATA_DIR / "annotator_packets"
KEYS_FILE = OUT_DIR / "_label_keys.json"

N_ANNOTATORS = 3

INSTRUCTIONS = [
    "# Annotation packet — 50 items, 6 fields each.",
    "# Fill score_A, score_B, preference, confidence, notes.",
    "# Read annotation_guidelines.pdf before starting.",
    "# Do NOT edit item_id, source, reference, translation_A, translation_B.",
]

COLS = ["item_id", "source", "reference", "translation_A", "translation_B",
        "score_A", "score_B", "preference", "confidence", "notes"]


def main():
    if not DATASET.exists():
        raise SystemExit(
            f"{DATASET} not found. Run `python data/build_dataset.py` first."
        )
    items = json.loads(DATASET.read_text())["items"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    keys = {}                  # {annotator_id: {item_id: 'AA'|'AB'}}
    # 'AA' means displayed_A = system_A, displayed_B = system_B
    # 'AB' means displayed_A = system_B, displayed_B = system_A

    for ann_id in range(1, N_ANNOTATORS + 1):
        rng = random.Random(config.SAMPLING_SEED + ann_id)
        ann_keys = {}
        path = OUT_DIR / f"annotator_{ann_id}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            for line in INSTRUCTIONS:
                f.write(line + "\n")
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for it in items:
                swap = rng.random() < 0.5
                key = "AB" if swap else "AA"
                ann_keys[it["id"]] = key
                if swap:
                    a_text = it["system_B"]
                    b_text = it["system_A"]
                else:
                    a_text = it["system_A"]
                    b_text = it["system_B"]
                w.writerow({
                    "item_id":       it["id"],
                    "source":        it["source"],
                    "reference":     it["reference"],
                    "translation_A": a_text,
                    "translation_B": b_text,
                    "score_A":       "",
                    "score_B":       "",
                    "preference":    "",
                    "confidence":    "",
                    "notes":         "",
                })
        keys[str(ann_id)] = ann_keys
        print(f"Wrote {path} ({len(items)} items, "
              f"{sum(1 for v in ann_keys.values() if v == 'AB')} swapped)")

    KEYS_FILE.write_text(json.dumps(keys, indent=2))
    print(f"\nWrote {KEYS_FILE} (keep this — needed to un-shuffle labels).")
    print()
    print("Send to each annotator:")
    print("  - report/annotation_guidelines.pdf  (the rubric)")
    print("  - data/annotator_packets/annotator_<ID>.csv")


if __name__ == "__main__":
    main()
