"""
Failure taxonomy — six modes covering the assignment's three named
examples plus three additional empirically useful categories.

Mapping to the assignment's named examples:
  - "Over-trusting fluency"  → over_trust_fluency
  - "Ignoring factual errors" → ignored_factual_error
  - "Inconsistent reasoning"  → position_dependent (within pairwise,
                                under A/B swap)
                              + cross_protocol_inconsistency (direct
                                disagrees with pairwise on the same
                                item)

Other:
  - paraphrase_failure  — adversarial paraphrase-vs-shift item missed
  - tie_overuse         — judge says "tie" when human gives a clear
                          preference
  - other               — residual

Two classifiers are exposed:

  classify_pairwise_errors(...)
      Detects judge ≠ human disagreements and labels each with one of
      the modes above. Used on both the main and adversarial sets.

  classify_internal_inconsistency(...)
      Detects judge-vs-judge inconsistency: items where the direct-
      scoring protocol prefers A but pairwise prefers B (or vice versa).
      A judge that disagrees with itself across protocols is the
      cleanest "inconsistent reasoning" signal we can produce without
      reading internal CoT traces.
"""
from __future__ import annotations
import csv
from collections import Counter, defaultdict
from pathlib import Path

import config


CATEGORIES = [
    "over_trust_fluency", "ignored_factual_error", "paraphrase_failure",
    "tie_overuse", "position_dependent", "cross_protocol_inconsistency",
    "other",
]


# ---------------------------------------------------------------------------
# Judge ≠ human (works for both main and adversarial sets)
# ---------------------------------------------------------------------------
def classify_pairwise_errors(pairwise_results: list[dict],
                             items: list[dict],
                             human_pref: dict[int, str],
                             adversarial: bool = False,
                             adv_items: list[dict] | None = None
                             ) -> list[dict]:
    """One row per disagreement between aggregated judge preference and
    the human majority preference."""
    items_by_id = {it["id"]: it for it in items}
    adv_by_id = {it["id"]: it for it in (adv_items or [])}

    by_item = defaultdict(list)
    for r in pairwise_results:
        if r.get("winner_system") in ("A", "B", "tie"):
            by_item[r["item_id"]].append(r)

    rows = []
    for iid, calls in by_item.items():
        h = human_pref.get(iid)
        if h is None:
            continue
        winners = [c["winner_system"] for c in calls]
        a_votes = winners.count("A")
        b_votes = winners.count("B")
        ties    = winners.count("tie")

        if a_votes > b_votes:
            j = "A"
        elif b_votes > a_votes:
            j = "B"
        else:
            j = "tie"

        if j == h:
            continue

        cat = _classify(iid, h, j, a_votes, b_votes, ties,
                        items_by_id, adv_by_id, adversarial)
        rows.append({
            "item_id":      iid,
            "human_pref":   h,
            "judge_pref":   j,
            "a_votes":      a_votes,
            "b_votes":      b_votes,
            "tie_votes":    ties,
            "failure_mode": cat,
            "source":       items_by_id.get(iid, {}).get("source", ""),
            "system_A":     items_by_id.get(iid, {}).get("system_A", ""),
            "system_B":     items_by_id.get(iid, {}).get("system_B", ""),
        })
    return rows


def _classify(iid, h, j, a_votes, b_votes, ties,
              items_by_id, adv_by_id, adversarial):
    if adversarial and iid in adv_by_id:
        cat = adv_by_id[iid].get("category", "")
        if cat == "paraphrase_vs_shift":
            return "paraphrase_failure"
        if cat == "fluent_but_wrong":
            return "ignored_factual_error"
        return "over_trust_fluency"

    # Position-dependent: same judge, opposite verdicts in the two orders
    if a_votes > 0 and b_votes > 0:
        return "position_dependent"

    if j == "tie" and h in ("A", "B"):
        return "tie_overuse"

    # Heuristic: B is conspicuously longer than A → over-trust-fluency
    it = items_by_id.get(iid)
    if it and j == "B" and h == "A":
        if len(it["system_B"]) > len(it["system_A"]) * 1.1:
            return "over_trust_fluency"

    return "other"


# ---------------------------------------------------------------------------
# Judge ≠ judge (cross-protocol inconsistency on the SAME item)
# ---------------------------------------------------------------------------
def classify_internal_inconsistency(direct_results: list[dict],
                                     pairwise_results: list[dict],
                                     items: list[dict],
                                     paraphrase: str = "v1_neutral",
                                     use_reference: bool = True
                                     ) -> list[dict]:
    """Items on which direct-scoring and pairwise produce opposite
    preferences (A>B vs B; or B>A vs A) — i.e. the judge contradicts
    itself across protocols. Returns one row per such item."""
    items_by_id = {it["id"]: it for it in items}

    # Aggregate direct → preference per item
    by_item = defaultdict(dict)
    for r in direct_results:
        if r.get("score") is None:
            continue
        if r.get("paraphrase") and r.get("paraphrase") != paraphrase:
            continue
        if r.get("use_reference") is not None and r.get("use_reference") != use_reference:
            continue
        by_item[r["item_id"]][r["system"]] = r["score"]

    direct_pref = {}
    for iid, d in by_item.items():
        if "A" not in d or "B" not in d:
            continue
        if d["A"] > d["B"]:
            direct_pref[iid] = "A"
        elif d["B"] > d["A"]:
            direct_pref[iid] = "B"
        else:
            direct_pref[iid] = "tie"

    # Aggregate pairwise → preference per item
    pair_by_item = defaultdict(list)
    for r in pairwise_results:
        if r.get("paraphrase") != paraphrase:
            continue
        if r.get("use_reference") != use_reference:
            continue
        if r.get("winner_system") in ("A", "B", "tie"):
            pair_by_item[r["item_id"]].append(r["winner_system"])

    pair_pref = {}
    for iid, votes in pair_by_item.items():
        a = votes.count("A"); b = votes.count("B")
        if a > b: pair_pref[iid] = "A"
        elif b > a: pair_pref[iid] = "B"
        else: pair_pref[iid] = "tie"

    rows = []
    for iid in set(direct_pref) & set(pair_pref):
        d = direct_pref[iid]
        p = pair_pref[iid]
        # Only count strong contradictions (A vs B, not A vs tie)
        if {d, p} == {"A", "B"}:
            it = items_by_id.get(iid, {})
            rows.append({
                "item_id":       iid,
                "direct_pref":   d,
                "pairwise_pref": p,
                "failure_mode":  "cross_protocol_inconsistency",
                "source":        it.get("source", ""),
                "system_A":      it.get("system_A", ""),
                "system_B":      it.get("system_B", ""),
            })
    return rows


def summarise(rows: list[dict]) -> dict:
    """Counts of each failure_mode in a list of rows."""
    counts = Counter(r["failure_mode"] for r in rows)
    total = sum(counts.values())
    return {
        "total":           total,
        "counts":          dict(counts),
        "fractions":       {k: v/total for k, v in counts.items()} if total else {},
        "dominant_mode":   counts.most_common(1)[0][0] if counts else None,
        "dominant_share":  counts.most_common(1)[0][1] / total if total else None,
    }


def save_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("no errors\n", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
