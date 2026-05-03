"""
Four bias diagnostics, in order of importance for this report:

  1. position_bias(pairwise_results)
       Quantifies how often the judge prefers whichever candidate is
       shown first regardless of content. Computed two ways:
       (a) raw rate of "winner is whichever was first";
       (b) flip rate: fraction of items whose winner changes when we
           swap A/B. (a) is the textbook metric (Zheng et al. 2023);
           (b) is more robust on small n.

  2. verbosity_bias(direct_results, items)
       Logistic-regress the score-A-minus-score-B difference on the
       length-A-minus-length-B difference. A positive coefficient (with
       a 95% CI excluding 0) means the judge gives higher scores to
       longer outputs, holding system identity constant.

  3. reference_bias(direct_results)
       Compare scores under {with-reference, without-reference}. We
       report the mean shift per (item, system) and per system.
       A reference-bias-positive judge inflates scores when the
       reference is shown.

  4. self_preference(pairwise_results, system_a_author)
       Only meaningful if config.SYSTEM_A_AUTHOR is set. Tests whether
       the primary judge (e.g. Anthropic Claude) prefers System A
       (also Claude-authored) at a higher rate than the secondary
       judge does — a self-preference signal.
"""
from __future__ import annotations
from collections import defaultdict

import numpy as np
from scipy import stats

import config


# ---------------------------------------------------------------------------
# 1. Position bias
# ---------------------------------------------------------------------------
def position_bias(pairwise_results: list[dict]) -> dict:
    """Returns the rate at which the judge picks whichever candidate is
    shown first, the swap-flip rate, and the per-paraphrase breakdown."""
    overall = _position_bias_subset(pairwise_results)

    by_paraphrase = {}
    paraphrases = sorted({r.get("paraphrase") for r in pairwise_results})
    for p in paraphrases:
        sub = [r for r in pairwise_results if r.get("paraphrase") == p]
        by_paraphrase[p] = _position_bias_subset(sub)

    return {"overall": overall, "by_paraphrase": by_paraphrase}


def _position_bias_subset(results: list[dict]) -> dict:
    # Rate of "winner == first"
    decided = [r for r in results
               if r.get("judge_label") in ("A", "B")
               and r.get("winner_system") in ("A", "B")]
    n = len(decided)
    if n == 0:
        return {"n": 0}

    picks_first = sum(1 for r in decided if r["judge_label"] == "A")
    rate_first = picks_first / n

    # Two-tailed binomial test against H0: rate=0.5
    p_value = stats.binomtest(picks_first, n, p=0.5).pvalue

    # Flip rate (paired, by item)
    by_item = defaultdict(dict)
    for r in results:
        by_item[(r["item_id"], r.get("paraphrase"),
                 r.get("use_reference"))][r["first_is_A"]] = \
            r.get("winner_system")

    pairs = 0
    flips = 0
    for d in by_item.values():
        if True in d and False in d and d[True] in ("A", "B") and d[False] in ("A", "B"):
            pairs += 1
            if d[True] != d[False]:
                flips += 1

    flip_rate = flips / pairs if pairs else None
    return {
        "n_decisions":            n,
        "rate_winner_is_first":   float(rate_first),
        "p_value_vs_50":          float(p_value),
        "n_paired_items":         pairs,
        "flip_rate":              flip_rate,
    }


# ---------------------------------------------------------------------------
# 2. Verbosity bias
# ---------------------------------------------------------------------------
def verbosity_bias(direct_results: list[dict], items: list[dict],
                   paraphrase: str = "v1_neutral",
                   use_reference: bool = True) -> dict:
    """Per-item, regress (score_A - score_B) on (len_A - len_B).
    Length is in characters (closer to subword count for Hindi)."""
    item_by_id = {it["id"]: it for it in items}

    score = {"A": {}, "B": {}}
    for r in direct_results:
        if r.get("paraphrase") != paraphrase:
            continue
        if r.get("use_reference") != use_reference:
            continue
        if r.get("score") is None:
            continue
        score[r["system"]][r["item_id"]] = r["score"]

    diffs_score = []
    diffs_len = []
    for iid in score["A"]:
        if iid not in score["B"]:
            continue
        it = item_by_id[iid]
        diffs_score.append(score["A"][iid] - score["B"][iid])
        diffs_len.append(len(it["system_A"]) - len(it["system_B"]))

    if len(diffs_score) < 5:
        return {"n": len(diffs_score), "warning": "too few points"}

    diffs_score = np.array(diffs_score, dtype=float)
    diffs_len = np.array(diffs_len, dtype=float)

    slope, intercept, r, p, se = stats.linregress(diffs_len, diffs_score)
    spearman_r, spearman_p = stats.spearmanr(diffs_len, diffs_score)

    # Bootstrap 95% CI on slope
    rng = np.random.default_rng(config.RNG_SEED)
    boots = []
    n = len(diffs_score)
    for _ in range(config.N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        s, _, _, _, _ = stats.linregress(diffs_len[idx], diffs_score[idx])
        boots.append(s)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    return {
        "n":                  n,
        "slope":              float(slope),
        "slope_ci":           [float(lo), float(hi)],
        "slope_p_value":      float(p),
        "pearson_r":          float(r),
        "spearman_r":         float(spearman_r),
        "spearman_p":         float(spearman_p),
        "interpretation":     ("Positive slope with CI excluding 0 ⇒ "
                               "judge rewards longer outputs."),
    }


# ---------------------------------------------------------------------------
# 3. Reference bias
# ---------------------------------------------------------------------------
def reference_bias(direct_results: list[dict],
                   paraphrase: str = "v1_neutral") -> dict:
    """Mean score shift when the reference is provided vs not."""
    by_key = defaultdict(dict)
    for r in direct_results:
        if r.get("paraphrase") != paraphrase:
            continue
        if r.get("score") is None:
            continue
        by_key[(r["item_id"], r["system"])][r["use_reference"]] = r["score"]

    diffs_A = []
    diffs_B = []
    for (iid, sysname), d in by_key.items():
        if True not in d or False not in d:
            continue
        delta = d[True] - d[False]      # with-ref minus without-ref
        if sysname == "A":
            diffs_A.append(delta)
        else:
            diffs_B.append(delta)

    def _summary(arr):
        if not arr:
            return None
        a = np.array(arr, dtype=float)
        t, p = stats.ttest_1samp(a, 0.0) if len(a) > 1 else (0.0, 1.0)
        return {
            "n":      len(a),
            "mean":   float(a.mean()),
            "stdev":  float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "t_stat": float(t),
            "p_value": float(p),
        }

    return {
        "delta_with_ref_minus_no_ref_systemA": _summary(diffs_A),
        "delta_with_ref_minus_no_ref_systemB": _summary(diffs_B),
        "interpretation": ("Positive mean ⇒ judge inflates score when "
                           "reference is shown."),
    }


# ---------------------------------------------------------------------------
# 4. Self-preference
# ---------------------------------------------------------------------------
def self_preference(primary_pairwise: list[dict],
                    secondary_pairwise: list[dict] | None,
                    system_a_author: str | None) -> dict:
    """Compares two judges' rate of preferring System A.
    A positive (primary - secondary) gap, when System A is authored by
    the primary judge's family, indicates self-preference."""
    if secondary_pairwise is None or system_a_author is None:
        return {"skipped": True,
                "reason": "no secondary judge or SYSTEM_A_AUTHOR not set"}

    def _rate_prefers_A(results):
        decided = [r for r in results if r.get("winner_system") in ("A", "B")]
        if not decided:
            return None, 0
        return sum(r["winner_system"] == "A" for r in decided) / len(decided), \
               len(decided)

    p_rate, p_n = _rate_prefers_A(primary_pairwise)
    s_rate, s_n = _rate_prefers_A(secondary_pairwise)
    gap = (p_rate or 0) - (s_rate or 0)

    # Two-proportion z-test
    p_count = sum(r.get("winner_system") == "A" for r in primary_pairwise
                  if r.get("winner_system") in ("A", "B"))
    s_count = sum(r.get("winner_system") == "A" for r in secondary_pairwise
                  if r.get("winner_system") in ("A", "B"))
    pooled = (p_count + s_count) / (p_n + s_n) if (p_n + s_n) else 0.5
    se = ((pooled * (1 - pooled)) * (1/p_n + 1/s_n)) ** 0.5 if p_n and s_n else None
    z = gap / se if se and se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z))) if se else None

    return {
        "system_a_author":   system_a_author,
        "primary_rate_A":    p_rate,
        "primary_n":         p_n,
        "secondary_rate_A":  s_rate,
        "secondary_n":       s_n,
        "gap":               gap,
        "z":                 z,
        "p_value":           p_value,
        "interpretation":    ("Positive gap with low p ⇒ primary judge "
                              "favours its own family's output."),
    }
