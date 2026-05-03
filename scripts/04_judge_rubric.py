"""Step 4 — Rubric-based structured evaluation.

Runs both with-reference and without-reference so the prompt-sensitivity
analysis covers all three protocols (direct + pairwise + rubric) on the
"with vs without reference" axis.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset
from src.judge import run_rubric

OUT = config.RESULTS_DIR / "judge_rubric.json"


def main():
    items = load_main_dataset()["items"]
    results = []
    for use_ref in (True, False):
        results.extend(run_rubric(items, config.PRIMARY_JUDGE,
                                  use_reference=use_ref))
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT} ({len(results)} judgements)")


if __name__ == "__main__":
    main()
