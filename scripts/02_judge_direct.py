"""Step 2 — Direct scoring (paraphrase v1_neutral, both ref settings).

The full 4-paraphrase prompt-sensitivity sweep is in 05_*; this script
runs only the canonical condition that drives the headline numbers.
Cheap and fast. Cached on rerun.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset
from src.judge import run_direct

OUT = config.RESULTS_DIR / "judge_direct.json"


def main():
    items = load_main_dataset()["items"]
    results = []
    for use_ref in (True, False):
        results.extend(run_direct(items, config.PRIMARY_JUDGE,
                                  paraphrase="v1_neutral",
                                  use_reference=use_ref))
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT} ({len(results)} judgements)")


if __name__ == "__main__":
    main()
