"""Step 1 — Compute human inter-annotator agreement and the headline
gold ranking.

Reads data/human_annotations.json (and data/mt_dataset.json for tags).
Writes results/human_iaa.json.

Outputs:
  - Cohen's κ pairwise on preferences
  - Fleiss' κ on preferences
  - Krippendorff's α (ordinal) on 1–5 scores per system
  - Per-item majority preference (per-item gold ranking)
  - Per-item mean 1–5 score per system (per-item gold scoring)
  - System-level gold ranking: paired Wilcoxon signed-rank with
    bootstrap 95% CI on mean score gap, plus Cohen's d
  - Per-tag disagreement (Krippendorff's α stratified by source feature)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_human_annotations, load_main_dataset
from src.human_eval import (cohen_pairwise, fleiss_kappa,
                            krippendorff_alpha_scores, majority_preference,
                            mean_score, system_level_ranking,
                            disagreement_by_tag)

OUT = config.RESULTS_DIR / "human_iaa.json"


def main():
    payload = load_human_annotations()
    annotations = payload["annotations"]

    # IAA
    cohen = cohen_pairwise(annotations, "preference")
    fleiss = fleiss_kappa(annotations, "preference")
    alpha_A = krippendorff_alpha_scores(annotations, "A")
    alpha_B = krippendorff_alpha_scores(annotations, "B")

    # Per-item gold (ranking + scoring)
    majority = majority_preference(annotations)
    mean_A = mean_score(annotations, "A")
    mean_B = mean_score(annotations, "B")

    # System-level gold ranking with significance
    gold = system_level_ranking(annotations,
                                 n_bootstrap=config.N_BOOTSTRAP,
                                 seed=config.RNG_SEED)

    # Per-tag disagreement (only if main dataset is built)
    try:
        items = load_main_dataset()["items"]
        per_tag = disagreement_by_tag(annotations, items)
    except SystemExit:
        per_tag = {"_note": "main dataset not built; per-tag analysis skipped"}

    out = {
        "source":       payload["_meta"].get("source"),
        "n_items":      payload["_meta"]["n_items"],
        "n_annotators": payload["_meta"]["n_annotators"],
        # IAA
        "cohen_kappa_pairwise":        cohen,
        "fleiss_kappa_preference":     fleiss,
        "krippendorff_alpha_score_A":  alpha_A,
        "krippendorff_alpha_score_B":  alpha_B,
        # Per-item gold
        "per_item_majority_preference": majority,
        "per_item_mean_score_A":        mean_A,
        "per_item_mean_score_B":        mean_B,
        # System-level gold ranking (HEADLINE)
        "gold_ranking_system_level":    gold,
        # Stratified diagnostic
        "disagreement_by_tag":          per_tag,
    }
    OUT.write_text(json.dumps(out, indent=2))

    # ---- pretty print ---------------------------------------------------
    print(f"Wrote {OUT}")
    print()
    print("=" * 60)
    print(" HUMAN INTER-ANNOTATOR AGREEMENT")
    print("=" * 60)
    print(f"  Fleiss κ (preference):           {fleiss:.3f}")
    for pair, k in cohen.items():
        print(f"  Cohen  κ ({pair}): {k:.3f}")
    print(f"  Krippendorff α  score(A) ord:    {alpha_A:.3f}")
    print(f"  Krippendorff α  score(B) ord:    {alpha_B:.3f}")
    print()
    print("=" * 60)
    print(" GOLD RANKING (system-level)")
    print("=" * 60)
    sym = ">" if gold["winner"] == "A" else ("<" if gold["winner"] == "B" else "≈")
    print(f"  System A {sym} System B")
    print(f"  mean (score_A − score_B) = {gold['mean_diff']:+.3f}  "
          f"95% CI [{gold['ci_95'][0]:+.3f}, {gold['ci_95'][1]:+.3f}]")
    print(f"  Wilcoxon signed-rank p = {gold['wilcoxon_p']:.3g}  "
          f"(n={gold['n']} paired observations)")
    print(f"  Cohen's d = {gold['cohens_d']:+.3f}")
    print()


if __name__ == "__main__":
    main()
