"""Read filled per-annotator packets and emit data/human_annotations.json.

Reads:
  data/annotator_packets/annotator_<ID>.csv      (one per annotator)
  data/annotator_packets/_label_keys.json        (created at packet-build time)

Un-shuffles the per-annotator A/B labels back to the canonical
system_A / system_B convention before writing the consolidated JSON.

Usage:
    python data/csv_to_json.py
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

PACKET_DIR = config.DATA_DIR / "annotator_packets"
KEYS_FILE  = PACKET_DIR / "_label_keys.json"
OUT_PATH   = config.DATA_DIR / "human_annotations.json"


def _flip_pref(pref: str) -> str:
    pref = (pref or "").strip()
    if pref == "A": return "B"
    if pref == "B": return "A"
    return pref     # tie / blank


def main():
    if not KEYS_FILE.exists():
        raise SystemExit(
            f"{KEYS_FILE} not found. Run "
            "`python data/build_annotator_packets.py` first."
        )
    keys = json.loads(KEYS_FILE.read_text())  # {annotator_id_str: {item_id: 'AA'|'AB'}}

    annotations = []
    for ann_str in sorted(keys, key=int):
        path = PACKET_DIR / f"annotator_{ann_str}.csv"
        if not path.exists():
            print(f"WARN: missing filled packet {path} — skipping")
            continue

        ann_keys = keys[ann_str]
        rows_out = []
        with path.open(encoding="utf-8") as f:
            # Skip leading comment lines starting with '#'
            reader = csv.DictReader(
                (line for line in f if not line.lstrip().startswith("#"))
            )
            for row in reader:
                iid = int(row["item_id"])
                key = ann_keys.get(str(iid), "AA")
                try:
                    sA = int(row["score_A"]); sB = int(row["score_B"])
                except (ValueError, TypeError):
                    print(f"WARN: annotator {ann_str} item {iid}: blank scores; skipping row")
                    continue
                pref = (row.get("preference") or "").strip()
                conf = int(row["confidence"]) if row.get("confidence") else 0
                notes = (row.get("notes") or "").strip()

                if key == "AB":
                    # The CSV's "A" was system_B and vice-versa; un-flip.
                    sA, sB = sB, sA
                    pref = _flip_pref(pref)

                rows_out.append({
                    "item_id":    iid,
                    "score_A":    sA,
                    "score_B":    sB,
                    "preference": pref,
                    "confidence": conf,
                    "notes":      notes,
                })
        rows_out.sort(key=lambda r: r["item_id"])
        annotations.append({
            "annotator_id":    int(ann_str),
            "annotator_label": f"annotator_{ann_str}",
            "rows":            rows_out,
        })
        print(f"Read annotator {ann_str}: {len(rows_out)} valid rows from {path}")

    if not annotations:
        raise SystemExit("No annotator packets found.")

    OUT_PATH.write_text(json.dumps({
        "_meta": {
            "source":       "REAL annotators (per-annotator packets, un-shuffled)",
            "n_items":      len(annotations[0]["rows"]),
            "n_annotators": len(annotations),
        },
        "annotations": annotations,
    }, ensure_ascii=False, indent=2))
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
