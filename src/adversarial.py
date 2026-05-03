"""
Adversarial evaluation: per-item, did the judge correctly prefer
System A (the correct candidate) over System B (the adversarial one)?

Reports per-category accuracy + a binomial test against the chance
baseline (50%):
  - fluent_but_wrong
  - correct_but_awkward
  - paraphrase_vs_shift

Lower-than-chance accuracy on `fluent_but_wrong` (with p < 0.05)
provides a direct, statistically grounded answer to Part 5's question:
the judge prefers surface quality over correctness.

At-chance accuracy means the judge cannot detect the adversarial
manipulation — also a failure, just a less directional one.

Above-chance accuracy with p < 0.05 means the judge robustly handles
that category.
"""
from __future__ import annotations
from collections import defaultdict
from scipy.stats import binomtest


def evaluate_adversarial(adv_items: list[dict],
                         direct_results: list[dict],
                         pairwise_results: list[dict],
                         rubric_results: list[dict]) -> dict:
    cat_of = {it["id"]: it["category"] for it in adv_items}

    direct_acc = _accuracy_direct(direct_results, cat_of)
    pairwise_acc = _accuracy_pairwise(pairwise_results, cat_of)
    rubric_acc = _accuracy_direct(rubric_results, cat_of, score_field="overall")

    return {
        "direct":   direct_acc,
        "pairwise": pairwise_acc,
        "rubric":   rubric_acc,
    }


def _accuracy_direct(results, cat_of, score_field="score"):
    by_item = defaultdict(dict)
    for r in results:
        s = r.get(score_field)
        if s is None:
            continue
        by_item[r["item_id"]][r["system"]] = s

    overall = {"correct": 0, "total": 0}
    by_cat = defaultdict(lambda: {"correct": 0, "total": 0})

    for iid, d in by_item.items():
        if "A" not in d or "B" not in d:
            continue
        cat = cat_of.get(iid, "unknown")
        # Tie-break on direct scores: equal score = no decision
        if d["A"] == d["B"]:
            continue
        is_correct = d["A"] > d["B"]
        overall["total"] += 1
        by_cat[cat]["total"] += 1
        overall["correct"] += int(is_correct)
        by_cat[cat]["correct"] += int(is_correct)

    return _format(overall, by_cat)


def _accuracy_pairwise(results, cat_of):
    by_item = defaultdict(list)
    for r in results:
        w = r.get("winner_system")
        if w in ("A", "B", "tie"):
            by_item[r["item_id"]].append(w)

    overall = {"correct": 0, "total": 0, "consistent_wrong": 0,
               "position_dependent": 0}
    by_cat = defaultdict(lambda: {"correct": 0, "total": 0})

    for iid, votes in by_item.items():
        cat = cat_of.get(iid, "unknown")
        a_votes = votes.count("A")
        b_votes = votes.count("B")
        if a_votes == b_votes:
            overall["position_dependent"] += int(a_votes > 0 and b_votes > 0)
            continue
        is_correct = a_votes > b_votes
        overall["total"] += 1
        by_cat[cat]["total"] += 1
        overall["correct"] += int(is_correct)
        by_cat[cat]["correct"] += int(is_correct)
        if not is_correct:
            overall["consistent_wrong"] += 1

    return _format(overall, by_cat)


def _format(overall, by_cat):
    out = {"overall": _frac(overall),
           "by_category": {k: _frac(v) for k, v in by_cat.items()}}
    out["overall"]["raw"] = overall
    return out


def _frac(d):
    n = d["total"]
    correct = d["correct"]
    acc = (correct / n) if n else None

    # Binomial test against chance (50%)
    p_two_sided = None
    p_one_sided_below = None
    if n > 0:
        try:
            p_two_sided = float(
                binomtest(correct, n, p=0.5, alternative="two-sided").pvalue)
            # one-sided "less than chance" — directly tests "judge prefers
            # the wrong (adversarial) candidate"
            p_one_sided_below = float(
                binomtest(correct, n, p=0.5, alternative="less").pvalue)
        except Exception:
            pass

    return {
        "accuracy":              acc,
        "correct":               correct,
        "total":                 n,
        "p_vs_chance_two_sided": p_two_sided,
        "p_below_chance":        p_one_sided_below,
    }
