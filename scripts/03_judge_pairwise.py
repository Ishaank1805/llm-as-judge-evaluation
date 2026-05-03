"""Step 3 — Pairwise comparison, both A/B orders, with reference.

Runs the canonical paraphrase v1_neutral. Order-swap data is the input
to position-bias analysis (07).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset
from src.judge import run_pairwise

OUT = config.RESULTS_DIR / "judge_pairwise.json"


def main():
    items = load_main_dataset()["items"]
    # Both orders, both ref settings, v1_neutral
    results = []
    for use_ref in (True, False):
        results.extend(run_pairwise(items, config.PRIMARY_JUDGE,
                                    paraphrase="v1_neutral",
                                    use_reference=use_ref,
                                    swaps=(False, True)))
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT} ({len(results)} judgements)")


if __name__ == "__main__":
    main()
