"""Step 8 — Adversarial testing AND main-set failure classification.

Adversarial part:
  Runs all 3 judge protocols on the 12 hand-crafted adversarial items,
  computes per-category accuracy with binomial tests against chance,
  dumps adversarial failure modes to results/failures_adversarial.csv.

Main-set failure classification:
  Applies the same taxonomy to the main 50-item set, classifying
  judge ≠ human disagreements and judge ≠ judge cross-protocol
  inconsistencies. Outputs:
    - results/failures_main.csv
    - results/internal_inconsistency_main.csv
    - results/failure_summary.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset, load_adversarial
from src.judge import run_direct, run_pairwise, run_rubric
from src.adversarial import evaluate_adversarial
from src.failure_taxonomy import (classify_pairwise_errors,
                                   classify_internal_inconsistency,
                                   summarise, save_csv)

OUT_DIR_FILE = config.RESULTS_DIR / "adversarial_direct.json"
OUT_PW_FILE  = config.RESULTS_DIR / "adversarial_pairwise.json"
OUT_RU_FILE  = config.RESULTS_DIR / "adversarial_rubric.json"
OUT_SUMMARY  = config.RESULTS_DIR / "adversarial_summary.json"
OUT_ADV_FAILS    = config.RESULTS_DIR / "failures_adversarial.csv"
OUT_MAIN_FAILS   = config.RESULTS_DIR / "failures_main.csv"
OUT_INTERNAL     = config.RESULTS_DIR / "internal_inconsistency_main.csv"
OUT_FAIL_SUMMARY = config.RESULTS_DIR / "failure_summary.json"


def _load(name):
    p = config.RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    # =====================================================================
    # ADVERSARIAL
    # =====================================================================
    adv = load_adversarial()
    adv_items = adv["items"]

    direct = run_direct(adv_items, config.PRIMARY_JUDGE,
                        paraphrase="v1_neutral", use_reference=True)
    OUT_DIR_FILE.write_text(json.dumps(direct, ensure_ascii=False, indent=2))

    pair = run_pairwise(adv_items, config.PRIMARY_JUDGE,
                        paraphrase="v1_neutral", use_reference=True,
                        swaps=(False, True))
    OUT_PW_FILE.write_text(json.dumps(pair, ensure_ascii=False, indent=2))

    rubric = run_rubric(adv_items, config.PRIMARY_JUDGE, use_reference=True)
    OUT_RU_FILE.write_text(json.dumps(rubric, ensure_ascii=False, indent=2))

    summary = evaluate_adversarial(adv_items, direct, pair, rubric)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))

    # Failure taxonomy on the adversarial set
    adv_h_pref = {it["id"]: "A" for it in adv_items}        # gold-by-construction
    adv_fails = classify_pairwise_errors(pair, adv_items, adv_h_pref,
                                         adversarial=True, adv_items=adv_items)
    save_csv(adv_fails, OUT_ADV_FAILS)

    # =====================================================================
    # MAIN-SET FAILURE CLASSIFICATION
    # =====================================================================
    main_items = load_main_dataset()["items"]
    main_pair   = _load("judge_pairwise.json") or []
    main_direct = _load("judge_direct.json") or []
    main_iaa    = _load("human_iaa.json") or {}

    if not main_pair or not main_direct or not main_iaa:
        print("WARN: skipping main-set failure analysis "
              "(missing one of judge_pairwise / judge_direct / human_iaa)")
        main_fails = []
        internal   = []
    else:
        # JSON keys are strings; cast back
        h_pref_raw = main_iaa.get("per_item_majority_preference", {}) or {}
        h_pref = {int(k): v for k, v in h_pref_raw.items()}

        canonical = [r for r in main_pair
                     if r.get("paraphrase") == "v1_neutral"
                     and r.get("use_reference")]
        main_fails = classify_pairwise_errors(canonical, main_items, h_pref,
                                              adversarial=False)
        save_csv(main_fails, OUT_MAIN_FAILS)

        internal = classify_internal_inconsistency(
            main_direct, canonical, main_items,
            paraphrase="v1_neutral", use_reference=True)
        save_csv(internal, OUT_INTERNAL)

    # Aggregate summary across both sets
    fail_summary = {
        "main_set": {
            "judge_vs_human": summarise(main_fails),
            "internal_inconsistency": {
                "n_items_strong_disagreement": len(internal),
                "fraction": (len(internal) / len(main_items))
                            if main_items else None,
                "definition": ("Items where direct scoring prefers one "
                               "system and pairwise prefers the other "
                               "(strong A↔B contradiction; ties excluded)."),
            },
        },
        "adversarial_set": {
            "judge_vs_expected_A": summarise(adv_fails),
        },
    }
    OUT_FAIL_SUMMARY.write_text(json.dumps(fail_summary, indent=2,
                                            default=str))

    # =====================================================================
    # PRINT
    # =====================================================================
    print(f"Wrote {OUT_SUMMARY}")
    print(json.dumps(summary, indent=2))
    print()
    print("FAILURE-MODE DISTRIBUTION (main set, judge ≠ human):")
    for mode, n in (fail_summary["main_set"]["judge_vs_human"]
                    .get("counts", {}).items()):
        print(f"  {mode:<35} {n:>3}")
    print(f"  TOTAL: {fail_summary['main_set']['judge_vs_human'].get('total', 0)}")
    print()
    print(f"INTERNAL INCONSISTENCY (direct ≠ pairwise on same item): "
          f"{len(internal)} items "
          f"({100*len(internal)/max(len(main_items),1):.1f}% of main set)")


if __name__ == "__main__":
    main()
