"""Step 6 — Meta-evaluation. Correlations, agreement, prompt+swap
consistency. Reads everything from results/, writes results/meta_eval.json.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.dataset import load_main_dataset, load_human_annotations
from src.human_eval import majority_preference, mean_score
from src.meta_eval import (spearman_kendall, pairwise_agreement,
                           prompt_consistency, swap_consistency,
                           aggregate_direct_scores, aggregate_pairwise_prefs,
                           aggregate_rubric_overall, correlation_by_tag)

OUT = config.RESULTS_DIR / "meta_eval.json"


def _per_challenge_corr(judge_scores: dict, human_scores: dict,
                        items: list[dict], min_n: int = 6) -> dict:
    """Spearman ρ between judge and human scores stratified by `challenge`
    field on the curated dataset (ambiguity/scope/honorific/polysemy/
    terminology/long_complex/cultural).

    Returns {per_challenge: {challenge: {n, spearman_r, spearman_p}},
             best_challenge, best_r, worst_challenge, worst_r}.
    Categories with fewer than `min_n` (item, system) observations are
    flagged but still recorded.
    """
    from scipy import stats
    import numpy as np

    item_challenge = {it["id"]: it.get("challenge") for it in items}
    by_chal: dict[str, list] = {}
    for k, jv in judge_scores.items():
        if k not in human_scores:
            continue
        iid, _sys = k
        ch = item_challenge.get(iid)
        if not ch:
            continue
        by_chal.setdefault(ch, []).append((jv, human_scores[k]))

    out = {"per_challenge": {}, "best_challenge": None, "best_r": None,
           "worst_challenge": None, "worst_r": None}
    valid = []
    for ch, pairs in sorted(by_chal.items()):
        n = len(pairs)
        if n < min_n:
            out["per_challenge"][ch] = {
                "n": n, "spearman_r": None, "spearman_p": None,
                "_note": f"n<{min_n}",
            }
            continue
        j_vec = np.asarray([p[0] for p in pairs], dtype=float)
        h_vec = np.asarray([p[1] for p in pairs], dtype=float)
        try:
            r, p = stats.spearmanr(j_vec, h_vec)
            r_val = float(r) if not (r is None or np.isnan(r)) else None
            p_val = float(p) if not (p is None or np.isnan(p)) else None
        except Exception:
            r_val, p_val = None, None
        out["per_challenge"][ch] = {
            "n": n, "spearman_r": r_val, "spearman_p": p_val,
        }
        if r_val is not None:
            valid.append((ch, r_val))

    if valid:
        valid.sort(key=lambda t: t[1])
        out["worst_challenge"], out["worst_r"] = valid[0]
        out["best_challenge"],  out["best_r"]  = valid[-1]
    return out


def _load(name):
    p = config.RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    annotations = load_human_annotations()["annotations"]
    items_main  = load_main_dataset()["items"]
    h_pref  = majority_preference(annotations)
    h_score_A = mean_score(annotations, "A")
    h_score_B = mean_score(annotations, "B")

    # Concatenate human scores into a single per-(item, system) vector.
    # We compare against judge scores in the same per-(item, system) form,
    # then also report system-aggregated correlation for completeness.
    h_score_concat = {}                        # key: (item, system) → human score
    for iid, v in h_score_A.items(): h_score_concat[(iid, "A")] = v
    for iid, v in h_score_B.items(): h_score_concat[(iid, "B")] = v

    # ---- Direct scoring ------------------------------------------------
    direct = _load("judge_direct.json") or []
    j_dir = aggregate_direct_scores(direct, paraphrase="v1_neutral",
                                    use_reference=True)
    j_dir_concat = {(iid, s): v for s in ("A", "B") for iid, v in j_dir[s].items()}
    common = sorted(set(j_dir_concat) & set(h_score_concat))
    direct_corr = spearman_kendall(
        {i: j_dir_concat[k] for i, k in enumerate(common)},
        {i: h_score_concat[k] for i, k in enumerate(common)},
    )

    # ---- Pairwise ------------------------------------------------------
    pair = _load("judge_pairwise.json") or []
    j_pref = aggregate_pairwise_prefs(pair, paraphrase="v1_neutral",
                                      use_reference=True,
                                      tie_breaking="majority")
    pw_agreement = pairwise_agreement(j_pref, h_pref, exclude_ties=True)
    swap = swap_consistency([r for r in pair
                             if r.get("paraphrase") == "v1_neutral"
                             and r.get("use_reference")])

    # Per-paraphrase pairwise agreement and swap consistency (uses the
    # full 4-paraphrase sweep if present, else falls back to the
    # canonical pairwise dump)
    sweep_pair = _load("prompt_sensitivity_pairwise.json") or pair
    per_para_pairwise_agreement = {}
    per_para_swap_consistency   = {}
    for p in config.PROMPT_PARAPHRASES:
        sub = [r for r in sweep_pair
               if r.get("paraphrase") == p and r.get("use_reference")]
        if not sub:
            per_para_pairwise_agreement[p] = None
            per_para_swap_consistency[p]   = None
            continue
        prefs = aggregate_pairwise_prefs(sub, paraphrase=p,
                                         use_reference=True,
                                         tie_breaking="majority")
        per_para_pairwise_agreement[p] = pairwise_agreement(
            prefs, h_pref, exclude_ties=True)
        per_para_swap_consistency[p] = swap_consistency(sub)

    # ---- Rubric --------------------------------------------------------
    rubric = _load("judge_rubric.json") or []
    j_rub = aggregate_rubric_overall(rubric, use_reference=True)
    j_rub_concat = {(iid, s): v for s in ("A", "B") for iid, v in j_rub[s].items()}
    common_r = sorted(set(j_rub_concat) & set(h_score_concat))
    rubric_corr = spearman_kendall(
        {i: j_rub_concat[k] for i, k in enumerate(common_r)},
        {i: h_score_concat[k] for i, k in enumerate(common_r)},
    )

    # Per-ref rubric correlation (parallel to direct's per-ref block below)
    per_ref_rubric = {}
    for use_ref in (True, False):
        agg = aggregate_rubric_overall(rubric, use_reference=use_ref)
        concat = {(iid, s): v for s in ("A", "B") for iid, v in agg[s].items()}
        c = sorted(set(concat) & set(h_score_concat))
        per_ref_rubric[f"use_reference_{use_ref}"] = spearman_kendall(
            {i: concat[k] for i, k in enumerate(c)},
            {i: h_score_concat[k] for i, k in enumerate(c)},
        ) if c else None

    # ---- Prompt consistency (across paraphrases) -----------------------
    sweep_direct = _load("prompt_sensitivity_direct.json") or direct
    p_consistency = prompt_consistency(sweep_direct)

    # Per-paraphrase correlation with human (with-ref)
    per_para = {}
    for p in config.PROMPT_PARAPHRASES:
        agg = aggregate_direct_scores(sweep_direct, paraphrase=p,
                                      use_reference=True)
        concat = {(iid, s): v for s in ("A", "B") for iid, v in agg[s].items()}
        c = sorted(set(concat) & set(h_score_concat))
        if not c:
            per_para[p] = None
            continue
        per_para[p] = spearman_kendall(
            {i: concat[k] for i, k in enumerate(c)},
            {i: h_score_concat[k] for i, k in enumerate(c)},
        )

    # ---- With-ref vs without-ref correlation drop ----------------------
    per_ref = {}
    for use_ref in (True, False):
        agg = aggregate_direct_scores(direct, paraphrase="v1_neutral",
                                      use_reference=use_ref)
        concat = {(iid, s): v for s in ("A", "B") for iid, v in agg[s].items()}
        c = sorted(set(concat) & set(h_score_concat))
        per_ref[f"use_reference_{use_ref}"] = spearman_kendall(
            {i: concat[k] for i, k in enumerate(c)},
            {i: h_score_concat[k] for i, k in enumerate(c)},
        ) if c else None

    # ---- Per-tag direct-judge ↔ human correlation (Q1 of Critical Q's) ----
    per_tag = correlation_by_tag(j_dir_concat, h_score_concat, items_main)

    # ---- Per-challenge correlation (richer than per-tag for the curated set) -
    # The curated dataset's challenge field (ambiguity/scope/honorific/
    # polysemy/terminology/long_complex/cultural) gives a more meaningful
    # stratification than the auto word-count tags. Compute the same Spearman
    # ρ between judge and human scores for each challenge category.
    per_challenge_direct = _per_challenge_corr(j_dir_concat, h_score_concat,
                                               items_main)
    per_challenge_rubric = _per_challenge_corr(j_rub_concat, h_score_concat,
                                               items_main)

    out = {
        "direct_v1_with_ref": {
            "correlation_with_human_score": direct_corr,
        },
        "rubric_with_ref": {
            "correlation_with_human_score": rubric_corr,
        },
        "pairwise_v1_with_ref": {
            "agreement_with_human_majority": pw_agreement,
            "swap_consistency":              swap,
        },
        "prompt_sensitivity": {
            "per_paraphrase_correlation":           per_para,
            "per_paraphrase_pairwise_agreement":    per_para_pairwise_agreement,
            "per_paraphrase_swap_consistency":      per_para_swap_consistency,
            "score_consistency_across_paraphrases": p_consistency,
        },
        "reference_setting": {
            "per_setting_correlation_direct": per_ref,
            "per_setting_correlation_rubric": per_ref_rubric,
        },
        "per_tag_correlation":   per_tag,
        "per_challenge_correlation": {
            "direct_v1_with_ref": per_challenge_direct,
            "rubric_with_ref":    per_challenge_rubric,
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"Wrote {OUT}")
    print(json.dumps({
        "direct ρ":      direct_corr["spearman"]["r"],
        "rubric ρ":      rubric_corr["spearman"]["r"],
        "pairwise agr":  pw_agreement.get("agreement"),
        "swap consistency": swap.get("consistency_rate"),
    }, indent=2))


if __name__ == "__main__":
    main()
