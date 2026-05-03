"""
Meta-evaluation: correlation between LLM-judge scores and human gold,
pairwise-agreement on preferences, consistency across prompts and across
A/B order, all reported with 1000-bootstrap confidence intervals.

Key public functions:

  spearman_kendall(judge_scores, human_scores)
      → {"spearman": (r, lo, hi), "kendall": (τ, lo, hi)}

  pairwise_agreement(judge_prefs, human_prefs)
      → {"agreement": p, "lo": ..., "hi": ...} excluding ties.

  prompt_consistency(direct_results)
      → variance of the same item's score across the 4 paraphrases.

  swap_consistency(pairwise_results)
      → fraction of items where the judge picks the same physical
        winner in both orders. (1.0 = no position bias.)
"""
from __future__ import annotations
import json
from collections import defaultdict
from statistics import variance

import numpy as np
from scipy import stats

import config


# ---------------------------------------------------------------------------
# Bootstrap helper
# ---------------------------------------------------------------------------
def _bootstrap_ci(values_a: np.ndarray, values_b: np.ndarray,
                  fn, n_bootstrap: int = config.N_BOOTSTRAP,
                  seed: int = config.RNG_SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(values_a)
    point = fn(values_a, values_b)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boots.append(fn(values_a[idx], values_b[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _spearman(a, b):
    r, _ = stats.spearmanr(a, b)
    return r if r is not None and not np.isnan(r) else 0.0


def _kendall(a, b):
    t, _ = stats.kendalltau(a, b)
    return t if t is not None and not np.isnan(t) else 0.0


# ---------------------------------------------------------------------------
# Score-vs-score correlations
# ---------------------------------------------------------------------------
def spearman_kendall(judge_scores: dict[int, float],
                     human_scores: dict[int, float]) -> dict:
    """Per-item correlation between judge score and human mean score."""
    common = sorted(set(judge_scores) & set(human_scores))
    a = np.array([judge_scores[i] for i in common], dtype=float)
    b = np.array([human_scores[i] for i in common], dtype=float)
    s = _bootstrap_ci(a, b, _spearman)
    k = _bootstrap_ci(a, b, _kendall)
    return {
        "n":        len(common),
        "spearman": {"r": s[0], "lo": s[1], "hi": s[2]},
        "kendall":  {"tau": k[0], "lo": k[1], "hi": k[2]},
    }


# ---------------------------------------------------------------------------
# Preference-level agreement
# ---------------------------------------------------------------------------
def pairwise_agreement(judge_prefs: dict[int, str],
                       human_prefs: dict[int, str],
                       exclude_ties: bool = True) -> dict:
    """Fraction of items where judge and human give the same A/B preference.

    With `exclude_ties=True`, items where either side says 'tie' are dropped
    (this is the standard WMT pairwise-agreement metric)."""
    common = sorted(set(judge_prefs) & set(human_prefs))
    if exclude_ties:
        common = [i for i in common
                  if judge_prefs[i] != "tie" and human_prefs[i] != "tie"]
    if not common:
        return {"n": 0, "agreement": None, "lo": None, "hi": None}

    a = np.array([judge_prefs[i] for i in common])
    b = np.array([human_prefs[i] for i in common])
    matches = (a == b).astype(float)
    point = matches.mean()

    rng = np.random.default_rng(config.RNG_SEED)
    boots = []
    for _ in range(config.N_BOOTSTRAP):
        idx = rng.integers(0, len(matches), size=len(matches))
        boots.append(matches[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": len(common), "agreement": float(point),
            "lo": float(lo), "hi": float(hi)}


# ---------------------------------------------------------------------------
# Prompt consistency
# ---------------------------------------------------------------------------
def prompt_consistency(direct_results: list[dict]) -> dict:
    """For each (item_id, system), variance of the score across the 4
    prompt paraphrases (with reference=True). Reports mean variance and
    fraction of (item, system) pairs where all paraphrases agree exactly."""
    by_item_system = defaultdict(list)
    for r in direct_results:
        if r.get("score") is None:
            continue
        if not r.get("use_reference", True):
            continue
        by_item_system[(r["item_id"], r["system"])].append(r["score"])

    variances = []
    n_unanimous = 0
    n_total = 0
    for key, scores in by_item_system.items():
        if len(scores) < 2:
            continue
        n_total += 1
        if len(set(scores)) == 1:
            n_unanimous += 1
        variances.append(variance(scores) if len(scores) >= 2 else 0.0)

    return {
        "n_pairs": n_total,
        "mean_variance_across_paraphrases": float(np.mean(variances))
            if variances else None,
        "fraction_unanimous":
            n_unanimous / n_total if n_total else None,
    }


# ---------------------------------------------------------------------------
# Swap-order consistency  (= 1 - position-bias)
# ---------------------------------------------------------------------------
def swap_consistency(pairwise_results: list[dict]) -> dict:
    """For pairwise judgments collected with both orders (first_is_A in
    {True, False}), report the fraction of items where the judge picks
    the same physical system regardless of order. Items where the winner
    is 'tie' in either order are reported separately."""
    by_item = defaultdict(dict)
    for r in pairwise_results:
        if r.get("winner_system") is None:
            continue
        by_item[(r["item_id"], r.get("paraphrase"),
                 r.get("use_reference"))][r["first_is_A"]] = r["winner_system"]

    total = 0
    consistent = 0
    flipped = 0
    contained_tie = 0
    for key, d in by_item.items():
        if True not in d or False not in d:
            continue
        total += 1
        w_first, w_second = d[True], d[False]
        if w_first == "tie" or w_second == "tie":
            contained_tie += 1
            continue
        if w_first == w_second:
            consistent += 1
        else:
            flipped += 1

    decided = consistent + flipped
    return {
        "n_items_with_both_orders": total,
        "consistent": consistent,
        "flipped":    flipped,
        "with_tie":   contained_tie,
        "consistency_rate":
            consistent / decided if decided else None,
        "flip_rate_position_bias":
            flipped / decided if decided else None,
    }


# ---------------------------------------------------------------------------
# Helpers to extract the things above expects from raw judge dumps
# ---------------------------------------------------------------------------
def aggregate_direct_scores(direct_results: list[dict],
                            paraphrase: str = "v1_neutral",
                            use_reference: bool = True
                            ) -> dict[str, dict[int, float]]:
    """Returns {'A': {item_id: score, ...}, 'B': {...}}."""
    out = {"A": {}, "B": {}}
    for r in direct_results:
        if r.get("paraphrase") != paraphrase:
            continue
        if r.get("use_reference") != use_reference:
            continue
        if r.get("score") is None:
            continue
        out[r["system"]][r["item_id"]] = r["score"]
    return out


def aggregate_pairwise_prefs(pairwise_results: list[dict],
                             paraphrase: str = "v1_neutral",
                             use_reference: bool = True,
                             tie_breaking: str = "majority"
                             ) -> dict[int, str]:
    """Aggregate the two A/B-order judgements per item into a single
    preference. `tie_breaking`:
      - 'majority': if both orders agree, take that; if they disagree
        (position-bias case), call it 'tie'.
      - 'first_only': only use first_is_A=True calls."""
    by_item = defaultdict(dict)
    for r in pairwise_results:
        if r.get("paraphrase") != paraphrase:
            continue
        if r.get("use_reference") != use_reference:
            continue
        by_item[r["item_id"]][r["first_is_A"]] = r.get("winner_system")

    out = {}
    for iid, d in by_item.items():
        if tie_breaking == "first_only":
            out[iid] = d.get(True) or "tie"
            continue
        a, b = d.get(True), d.get(False)
        if a == b and a is not None:
            out[iid] = a
        else:
            out[iid] = "tie"
    return out


def aggregate_rubric_overall(rubric_results: list[dict],
                             use_reference: bool = True
                             ) -> dict[str, dict[int, float]]:
    """Returns {'A': {item_id: overall_score, ...}, 'B': {...}} for the
    chosen reference setting. Filters on `use_reference` so that mixed
    (with-ref + without-ref) dumps don't contaminate the correlation."""
    out = {"A": {}, "B": {}}
    for r in rubric_results:
        if r.get("overall") is None:
            continue
        ru = r.get("use_reference", True)
        if ru != use_reference:
            continue
        out[r["system"]][r["item_id"]] = r["overall"]
    return out


def correlation_by_tag(judge_scores: dict,
                        human_scores: dict,
                        items: list[dict],
                        min_n: int = 8) -> dict:
    """Spearman ρ between judge and human scores stratified by source
    feature tag (short/medium/long, number, negation, named_entity).

    Inputs use (item_id, system) tuples as keys and float scores as values.
    Tags with fewer than `min_n` (item, system) observations are dropped
    (n=2 systems × ≥4 items).

    Returns {tag: {n, spearman_r, spearman_p}} plus headline keys
    `best_tag` / `best_r` / `worst_tag` / `worst_r` (excluding tags
    with n < min_n)."""
    item_tags = {it["id"]: set(it.get("tags", [])) for it in items}
    all_tags = set()
    for ts in item_tags.values():
        all_tags |= ts

    out = {"per_tag": {}, "best_tag": None, "best_r": None,
           "worst_tag": None, "worst_r": None}
    valid = []
    for tag in sorted(all_tags):
        item_ids = [iid for iid, ts in item_tags.items() if tag in ts]
        keys = [(iid, sys) for iid in item_ids for sys in ("A", "B")]
        common = [k for k in keys if k in judge_scores and k in human_scores]
        if len(common) < min_n:
            out["per_tag"][tag] = {"n": len(common), "spearman_r": None,
                                    "spearman_p": None,
                                    "_note": f"n<{min_n}"}
            continue
        j_vec = np.asarray([judge_scores[k] for k in common], dtype=float)
        h_vec = np.asarray([human_scores[k] for k in common], dtype=float)
        try:
            r, p = stats.spearmanr(j_vec, h_vec)
            r_val = float(r) if not (r is None or np.isnan(r)) else None
            p_val = float(p) if not (p is None or np.isnan(p)) else None
        except Exception:
            r_val, p_val = None, None
        out["per_tag"][tag] = {"n": len(common),
                                "spearman_r": r_val,
                                "spearman_p": p_val}
        if r_val is not None:
            valid.append((tag, r_val))

    if valid:
        valid.sort(key=lambda t: t[1])
        out["worst_tag"], out["worst_r"] = valid[0]
        out["best_tag"],  out["best_r"]  = valid[-1]
    return out


# ---------------------------------------------------------------------------
# Comparing two judges (used by Part 8: CoT vs no-CoT)
# ---------------------------------------------------------------------------
def correlation_difference_test(judge_a_scores: dict,
                                 judge_b_scores: dict,
                                 human_scores: dict,
                                 n_bootstrap: int = config.N_BOOTSTRAP,
                                 seed: int = config.RNG_SEED) -> dict:
    """Paired bootstrap test for the difference of two Spearman ρ's
    between two judges (A and B) and the same human gold. Each judge's
    scores are dicts keyed by (item_id, system); only keys present in
    all three are used.

    Returns:
      rho_a, rho_b   point estimates
      diff           rho_a - rho_b
      ci_95          paired-bootstrap 95% CI on diff
      p_bootstrap    two-sided p-value: 2·min(P(boot≤0), P(boot≥0))
      n              n of paired observations
    """
    common = sorted(set(judge_a_scores) & set(judge_b_scores)
                    & set(human_scores))
    n = len(common)
    if n < 5:
        return {"n": n, "rho_a": None, "rho_b": None,
                "diff": None, "ci_95": [None, None], "p_bootstrap": None}

    a = np.asarray([judge_a_scores[k] for k in common], dtype=float)
    b = np.asarray([judge_b_scores[k] for k in common], dtype=float)
    h = np.asarray([human_scores[k]   for k in common], dtype=float)

    rho_a, _ = stats.spearmanr(a, h)
    rho_b, _ = stats.spearmanr(b, h)
    diff = float(rho_a - rho_b) if not (np.isnan(rho_a) or np.isnan(rho_b)) else None

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        ra, _ = stats.spearmanr(a[idx], h[idx])
        rb, _ = stats.spearmanr(b[idx], h[idx])
        if not (np.isnan(ra) or np.isnan(rb)):
            boots.append(ra - rb)
    if not boots:
        return {"n": n, "rho_a": float(rho_a), "rho_b": float(rho_b),
                "diff": diff, "ci_95": [None, None], "p_bootstrap": None}

    boots = np.asarray(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_two = 2 * min((boots <= 0).mean(), (boots >= 0).mean())

    return {
        "n":           n,
        "rho_a":       float(rho_a),
        "rho_b":       float(rho_b),
        "diff":        diff,
        "ci_95":       [float(lo), float(hi)],
        "p_bootstrap": float(p_two),
    }


def mcnemar_paired_accuracy(correct_a: dict, correct_b: dict) -> dict:
    """McNemar's exact test for two paired binary classifiers
    (e.g. CoT vs no-CoT correctness on the same adversarial items).

    Inputs are {item_id: bool}. Items present in both maps are paired.
    Uses the exact binomial test (appropriate for small n; equivalent to
    McNemar's chi-square in the limit, but valid below n=25 too).
    """
    common = sorted(set(correct_a) & set(correct_b))
    only_a = sum(1 for k in common if correct_a[k] and not correct_b[k])
    only_b = sum(1 for k in common if correct_b[k] and not correct_a[k])
    both   = sum(1 for k in common if correct_a[k] and correct_b[k])
    neither = sum(1 for k in common if not correct_a[k] and not correct_b[k])

    n_disagree = only_a + only_b
    if n_disagree == 0:
        return {
            "n_total": len(common), "n_disagreements": 0,
            "only_a_correct": 0, "only_b_correct": 0,
            "both_correct": both, "neither_correct": neither,
            "p_exact": 1.0,
        }
    p = stats.binomtest(only_a, n_disagree, p=0.5,
                         alternative="two-sided").pvalue
    return {
        "n_total":          len(common),
        "n_disagreements":  n_disagree,
        "only_a_correct":   only_a,
        "only_b_correct":   only_b,
        "both_correct":     both,
        "neither_correct":  neither,
        "p_exact":          float(p),
    }


def correctness_per_item(direct_results: list[dict],
                          score_field: str = "score") -> dict:
    """For direct/CoT-style results on items where the EXPECTED ranking
    is A > B (true on the adversarial set, by construction), returns
    {item_id: bool} indicating whether the judge correctly preferred A.
    Items with score_A == score_B are excluded (no decision)."""
    from collections import defaultdict
    by_item = defaultdict(dict)
    for r in direct_results:
        s = r.get(score_field)
        if s is None:
            continue
        by_item[r["item_id"]][r["system"]] = s
    out = {}
    for iid, d in by_item.items():
        if "A" in d and "B" in d and d["A"] != d["B"]:
            out[iid] = d["A"] > d["B"]
    return out
