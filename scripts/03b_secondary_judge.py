"""Optional — Step 3b: run the secondary judge for self-preference analysis.

The default config sets SECONDARY_JUDGE = None (Gemini-only, free), in
which case the self-preference bias analysis is correctly omitted as
non-identifiable. To make it identifiable, edit config.py to set
SECONDARY_JUDGE to a non-Gemini model (e.g. GPT-4o), set the
corresponding API key in the environment, and run this script.

Output: results/secondary_judge_pairwise.json. Step 07 will pick it up
automatically and run the two-proportion z-test in
src/bias_analysis.py:self_preference.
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

OUT = config.RESULTS_DIR / "secondary_judge_pairwise.json"


def main():
    if config.SECONDARY_JUDGE is None:
        raise SystemExit(
            "config.SECONDARY_JUDGE is None. To enable self-preference\n"
            "analysis, edit config.py — uncomment the SECONDARY_JUDGE\n"
            "block and set OPENAI_API_KEY (or another non-Gemini provider)."
        )

    items = load_main_dataset()["items"]
    results = []
    for use_ref in (True, False):
        results.extend(run_pairwise(items, config.SECONDARY_JUDGE,
                                    paraphrase="v1_neutral",
                                    use_reference=use_ref,
                                    swaps=(False, True)))
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT} ({len(results)} judgements). "
          f"Re-run scripts/07_bias_analysis.py to pick it up.")


if __name__ == "__main__":
    main()
