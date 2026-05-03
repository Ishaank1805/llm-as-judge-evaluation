"""Step 7 — Bias analysis: position, verbosity, reference, self-preference.

Reads judge_pairwise.json, judge_direct.json, prompt_sensitivity_*.json,
and (optionally) a secondary-judge pairwise dump from
secondary_judge_pairwise.json.

To produce the secondary-judge file, run scripts/03_judge_pairwise.py
after temporarily setting PRIMARY_JUDGE = SECONDARY_JUDGE in config.py
(or copy 03 into 03b_secondary.py and set the cfg there). The
self-preference analysis silently skips if the file is absent.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset
from src.bias_analysis import (position_bias, verbosity_bias,
                                reference_bias, self_preference)

OUT = config.RESULTS_DIR / "bias_analysis.json"


def _load(name):
    p = config.RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    items = load_main_dataset()["items"]
    pair_primary    = _load("judge_pairwise.json") or []
    direct_primary  = _load("judge_direct.json") or []
    sweep_direct    = _load("prompt_sensitivity_direct.json") or direct_primary
    pair_secondary  = _load("secondary_judge_pairwise.json")

    # 1. position bias  --------------------------------------------------
    pos = position_bias([r for r in pair_primary
                         if r.get("paraphrase") == "v1_neutral"
                         and r.get("use_reference")])

    # Also: position bias across the full prompt-sensitivity pairwise dump
    pair_sweep = _load("prompt_sensitivity_pairwise.json") or []
    pos_full = position_bias(pair_sweep) if pair_sweep else None

    # 2. verbosity bias --------------------------------------------------
    verb = verbosity_bias(direct_primary, items,
                          paraphrase="v1_neutral", use_reference=True)

    # 3. reference bias --------------------------------------------------
    ref = reference_bias(direct_primary, paraphrase="v1_neutral")

    # 4. self-preference -------------------------------------------------
    selfp = self_preference(pair_primary, pair_secondary,
                            config.SYSTEM_A_AUTHOR)

    out = {
        "position_bias_v1":           pos,
        "position_bias_all_prompts":  pos_full,
        "verbosity_bias":             verb,
        "reference_bias":             ref,
        "self_preference":            selfp,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")
    print(f"position bias (v1, with ref): "
          f"first-pick rate = "
          f"{pos['overall'].get('rate_winner_is_first', 'n/a'):.3f}, "
          f"flip rate = {pos['overall'].get('flip_rate', 'n/a')}")
    print(f"verbosity slope: {verb.get('slope', 'n/a')}, "
          f"95% CI {verb.get('slope_ci', 'n/a')}")


if __name__ == "__main__":
    main()
