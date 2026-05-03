"""Step 5 — Prompt-sensitivity sweep.

For direct scoring: 4 paraphrases × {with-ref, without-ref} = 8 conditions.
For pairwise:        4 paraphrases × {with-ref, without-ref} × 2 orders.

This is the most expensive step (~$2). All calls cached.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset
from src.judge import run_direct, run_pairwise

OUT_DIRECT   = config.RESULTS_DIR / "prompt_sensitivity_direct.json"
OUT_PAIRWISE = config.RESULTS_DIR / "prompt_sensitivity_pairwise.json"


def main():
    items = load_main_dataset()["items"]

    # ---- direct ---------------------------------------------------------
    direct = []
    for p in config.PROMPT_PARAPHRASES:
        for use_ref in config.USE_REFERENCE:
            direct.extend(run_direct(items, config.PRIMARY_JUDGE,
                                     paraphrase=p, use_reference=use_ref))
    OUT_DIRECT.write_text(json.dumps(direct, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_DIRECT} ({len(direct)} direct judgements)")

    # ---- pairwise -------------------------------------------------------
    pair = []
    for p in config.PROMPT_PARAPHRASES:
        for use_ref in config.USE_REFERENCE:
            pair.extend(run_pairwise(items, config.PRIMARY_JUDGE,
                                     paraphrase=p, use_reference=use_ref,
                                     swaps=(False, True)))
    OUT_PAIRWISE.write_text(json.dumps(pair, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_PAIRWISE} ({len(pair)} pairwise judgements)")


if __name__ == "__main__":
    main()
