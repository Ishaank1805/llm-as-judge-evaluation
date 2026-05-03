"""
Inter-annotator-agreement utilities.

We compute three flavours, all standard in the human-eval-of-MT literature:

  - Cohen's κ on pairwise preference (A/B/tie), per pair of annotators.
  - Fleiss' κ on pairwise preference, across all annotators.
  - Krippendorff's α on the 1–5 score (treating it as ordinal).

We also derive a per-item "majority" gold from the 3 annotators for use
downstream (meta_eval).
"""
from __future__ import annotations
from collections import Counter
from itertools import combinations

import numpy as np
from sklearn.metrics import cohen_kappa_score
import krippendorff

PREF_LABELS = ["A", "B", "tie"]


def cohen_pairwise(annotations: list[dict], field: str = "preference"
                   ) -> dict:
    """Cohen κ for every pair of annotators on a categorical field."""
    pairs = {}
    for a, b in combinations(annotations, 2):
        labels_a = [r[field] for r in a["rows"]]
        labels_b = [r[field] for r in b["rows"]]
        kappa = cohen_kappa_score(labels_a, labels_b, labels=PREF_LABELS)
        pairs[f"ann{a['annotator_id']}_vs_ann{b['annotator_id']}"] = kappa
    return pairs


def fleiss_kappa(annotations: list[dict], field: str = "preference") -> float:
    """Fleiss' κ for k>=2 annotators on a categorical field."""
    n_items = len(annotations[0]["rows"])
    cats = PREF_LABELS
    table = np.zeros((n_items, len(cats)))
    for ann in annotations:
        for i, row in enumerate(ann["rows"]):
            j = cats.index(row[field])
            table[i, j] += 1

    n = table.sum(axis=1)[0]                 # raters per item (constant)
    P_i = (table * (table - 1)).sum(axis=1) / (n * (n - 1))
    P_bar = P_i.mean()
    p_j = table.sum(axis=0) / table.sum()
    P_e = (p_j ** 2).sum()
    if abs(1 - P_e) < 1e-12:
        return 1.0
    return (P_bar - P_e) / (1 - P_e)


def krippendorff_alpha_scores(annotations: list[dict],
                              system: str = "A") -> float:
    """Krippendorff's α (ordinal) on the 1–5 score for one system."""
    rows = []
    for ann in annotations:
        rows.append([r[f"score_{system}"] for r in ann["rows"]])
    arr = np.asarray(rows, dtype=float)
    return krippendorff.alpha(reliability_data=arr,
                              level_of_measurement="ordinal")


def majority_preference(annotations: list[dict]) -> dict[int, str]:
    """Per-item majority A/B/tie. Ties broken in alphabetical order
    of label, then 'tie'."""
    by_item = {}
    n_items = len(annotations[0]["rows"])
    for i in range(n_items):
        prefs = [a["rows"][i]["preference"] for a in annotations]
        c = Counter(prefs).most_common()
        top_count = c[0][1]
        winners = [lab for lab, n in c if n == top_count]
        if len(winners) == 1:
            by_item[annotations[0]["rows"][i]["item_id"]] = winners[0]
        elif "tie" in winners:
            by_item[annotations[0]["rows"][i]["item_id"]] = "tie"
        else:
            by_item[annotations[0]["rows"][i]["item_id"]] = sorted(winners)[0]
    return by_item


def mean_score(annotations: list[dict], system: str) -> dict[int, float]:
    """Per-item mean of the 3 annotators' 1–5 scores."""
    n_items = len(annotations[0]["rows"])
    out = {}
    for i in range(n_items):
        vals = [a["rows"][i][f"score_{system}"] for a in annotations]
        item_id = annotations[0]["rows"][i]["item_id"]
        out[item_id] = float(np.mean(vals))
    return out


def system_ranking(annotations: list[dict]) -> list[tuple[int, float]]:
    """Per-item ranking: returns [(item_id, score_A_minus_B_mean), ...]."""
    ms_A = mean_score(annotations, "A")
    ms_B = mean_score(annotations, "B")
    return [(iid, ms_A[iid] - ms_B[iid]) for iid in ms_A]


def system_level_ranking(annotations: list[dict],
                          n_bootstrap: int = 1000,
                          seed: int = 20260503) -> dict:
    """Headline gold ranking: paired Wilcoxon signed-rank on score_A −
    score_B, pooled across items × annotators. Returns the winner,
    mean gap with bootstrap 95% CI, Wilcoxon p-value, and Cohen's d.

    This is the "clean human gold ranking" the assignment asks for.
    """
    from scipy.stats import wilcoxon

    diffs = []
    for ann in annotations:
        for r in ann["rows"]:
            diffs.append(r["score_A"] - r["score_B"])
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)

    nonzero = diffs[diffs != 0]
    if n == 0 or len(nonzero) == 0:
        return {"winner": "tie", "n": int(n), "mean_diff": 0.0,
                "ci_95": [0.0, 0.0], "wilcoxon_p": 1.0, "cohens_d": 0.0}

    stat, p = wilcoxon(nonzero)            # default zero_method='wilcox'
    mean_diff = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    cohens_d = (mean_diff / sd) if sd > 0 else 0.0

    rng = np.random.default_rng(seed)
    boots = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boots[i] = diffs[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])

    if mean_diff > 0:
        winner = "A"
    elif mean_diff < 0:
        winner = "B"
    else:
        winner = "tie"

    return {
        "winner":     winner,
        "n":          int(n),
        "mean_diff":  mean_diff,
        "ci_95":      [float(lo), float(hi)],
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p),
        "cohens_d":   float(cohens_d),
    }


def disagreement_by_tag(annotations: list[dict],
                         items: list[dict]) -> dict:
    """Per-tag inter-annotator agreement on the 1–5 score for System B
    (the more contested system). Reports Krippendorff's ordinal α per
    tag stratum, plus tag size. Useful for the report's §4 narrative
    about *where* annotators disagree."""
    tag_to_iids: dict[str, list[int]] = {}
    for it in items:
        for t in it.get("tags", []):
            tag_to_iids.setdefault(t, []).append(it["id"])

    out = {}
    for tag_name, iids in tag_to_iids.items():
        if len(iids) < 5:
            continue                           # too few items for a stable α
        idx_set = set(iids)
        rows = []
        for ann in annotations:
            rows.append([r["score_B"] for r in ann["rows"]
                         if r["item_id"] in idx_set])
        if not rows or len(rows[0]) < 5:
            continue
        arr = np.asarray(rows, dtype=float)
        try:
            alpha = krippendorff.alpha(reliability_data=arr,
                                        level_of_measurement="ordinal")
        except Exception:
            alpha = None
        out[tag_name] = {"n_items": len(iids), "alpha_score_B": alpha}
    return out
