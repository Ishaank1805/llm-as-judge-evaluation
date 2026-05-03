"""Step 9 — Extension: CoT-judge vs no-reasoning judge.

Same item set, same reference setting; only the reasoning instruction
changes. We compare:

  • Main set: Spearman ρ with human gold under both conditions, plus a
    paired-bootstrap test on the difference (ρ_CoT − ρ_noCoT) with
    95% CI and bootstrap p-value.

  • Adversarial set: per-category accuracy under both conditions, plus
    McNemar's exact test on paired item-level correctness — directly
    answering "is CoT significantly better than no-CoT on adversarial
    items?".
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset, load_adversarial, load_human_annotations
from src.human_eval import mean_score
from src.judge import run_cot
from src.meta_eval import (spearman_kendall, correlation_difference_test,
                            mcnemar_paired_accuracy, correctness_per_item)
from src.adversarial import evaluate_adversarial

OUT_MAIN    = config.RESULTS_DIR / "extension_cot_main.json"
OUT_ADV     = config.RESULTS_DIR / "extension_cot_adversarial.json"
OUT_SUMMARY = config.RESULTS_DIR / "extension_cot_summary.json"


def _judge_concat(results):
    return {(r["item_id"], r["system"]): r["score"]
            for r in results if r.get("score") is not None}


def main():
    main_items = load_main_dataset()["items"]
    adv_items  = load_adversarial()["items"]

    # Run all four conditions (cached after first run)
    no_cot_main = run_cot(main_items, config.PRIMARY_JUDGE,
                          use_cot=False, use_reference=True)
    cot_main    = run_cot(main_items, config.PRIMARY_JUDGE,
                          use_cot=True,  use_reference=True)
    OUT_MAIN.write_text(json.dumps({"no_cot": no_cot_main, "cot": cot_main},
                                   ensure_ascii=False, indent=2))

    no_cot_adv = run_cot(adv_items, config.PRIMARY_JUDGE,
                         use_cot=False, use_reference=True)
    cot_adv    = run_cot(adv_items, config.PRIMARY_JUDGE,
                         use_cot=True,  use_reference=True)
    OUT_ADV.write_text(json.dumps({"no_cot": no_cot_adv, "cot": cot_adv},
                                  ensure_ascii=False, indent=2))

    # ------------------------------------------------------------------
    # Main-set correlation with human gold + paired difference test
    # ------------------------------------------------------------------
    annotations = load_human_annotations()["annotations"]
    h_score = {}
    for iid, v in mean_score(annotations, "A").items(): h_score[(iid, "A")] = v
    for iid, v in mean_score(annotations, "B").items(): h_score[(iid, "B")] = v

    main_corr = {}
    for label, results in [("no_cot", no_cot_main), ("cot", cot_main)]:
        j = _judge_concat(results)
        common = sorted(set(j) & set(h_score))
        if not common:
            main_corr[label] = None
            continue
        main_corr[label] = spearman_kendall(
            {i: j[k]       for i, k in enumerate(common)},
            {i: h_score[k] for i, k in enumerate(common)},
        )

    diff_test = correlation_difference_test(
        _judge_concat(cot_main),
        _judge_concat(no_cot_main),
        h_score,
    )

    # ------------------------------------------------------------------
    # Adversarial: per-category accuracy + McNemar on paired correctness
    # ------------------------------------------------------------------
    adv_acc = {}
    for label, results in [("no_cot", no_cot_adv), ("cot", cot_adv)]:
        adv_acc[label] = evaluate_adversarial(
            adv_items, results, [], [])["direct"]

    correct_cot   = correctness_per_item(cot_adv)
    correct_nocot = correctness_per_item(no_cot_adv)
    mcnemar = mcnemar_paired_accuracy(correct_cot, correct_nocot)

    # ------------------------------------------------------------------
    # Save summary
    # ------------------------------------------------------------------
    out = {
        "main_correlation_with_human":           main_corr,
        "main_correlation_difference_cot_minus_nocot": diff_test,
        "adversarial_accuracy":                  adv_acc,
        "adversarial_mcnemar_cot_vs_nocot":      mcnemar,
    }
    OUT_SUMMARY.write_text(json.dumps(out, indent=2))

    # ------------------------------------------------------------------
    # Pretty print
    # ------------------------------------------------------------------
    print(f"Wrote {OUT_SUMMARY}")
    print()
    if diff_test.get("rho_a") is not None:
        print(f"MAIN: ρ_CoT = {diff_test['rho_a']:.3f}, "
              f"ρ_noCoT = {diff_test['rho_b']:.3f}, "
              f"Δ = {diff_test['diff']:+.3f}, "
              f"95% CI [{diff_test['ci_95'][0]:+.3f}, {diff_test['ci_95'][1]:+.3f}], "
              f"bootstrap p = {diff_test['p_bootstrap']:.3f}")
    print()
    print(f"ADVERSARIAL accuracy:  CoT = "
          f"{adv_acc['cot']['overall'].get('accuracy')}  | "
          f"noCoT = {adv_acc['no_cot']['overall'].get('accuracy')}")
    print(f"  McNemar exact p = {mcnemar.get('p_exact')}, "
          f"only-CoT-correct: {mcnemar.get('only_a_correct')}, "
          f"only-noCoT-correct: {mcnemar.get('only_b_correct')}, "
          f"both: {mcnemar.get('both_correct')}, "
          f"neither: {mcnemar.get('neither_correct')}")


if __name__ == "__main__":
    main()
