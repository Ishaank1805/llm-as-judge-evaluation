"""Step 10 — Generate all figures into results/figures/.

Figures produced:
  fig1_score_distributions.pdf      Score distributions per system (human + judge)
  fig2_judge_vs_human.pdf           Judge score vs human mean, with regression line
  fig3_per_paraphrase.pdf           Spearman ρ per prompt paraphrase (bar)
  fig4_verbosity.pdf                Score-diff vs length-diff scatter
  fig5_position_bias.pdf            Bar chart of position-bias rates
  fig6_adversarial.pdf              Per-category accuracy across protocols
  fig7_cot_vs_nocot.pdf             CoT vs no-CoT comparison (correlation + adv acc)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.dataset import load_main_dataset, load_human_annotations
from src.human_eval import mean_score
from src.meta_eval import (aggregate_direct_scores, aggregate_rubric_overall)

FIG = config.FIGURES_DIR
plt.rcParams.update({
    "figure.figsize": (5.5, 3.5),
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
})


def _load(name):
    p = config.RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------
def fig_score_distributions():
    annotations = load_human_annotations()["annotations"]
    direct = _load("judge_direct.json") or []
    h_A = list(mean_score(annotations, "A").values())
    h_B = list(mean_score(annotations, "B").values())
    j = aggregate_direct_scores(direct, paraphrase="v1_neutral",
                                use_reference=True)
    j_A = list(j["A"].values()); j_B = list(j["B"].values())

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    bins = np.arange(0.5, 6, 1)
    axes[0].hist([h_A, h_B], bins=bins, label=["System A (strong)",
                 "System B (weak)"], rwidth=0.85)
    axes[0].set_title("Human mean score")
    axes[0].set_xlabel("Score (1–5)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[1].hist([j_A, j_B], bins=bins, rwidth=0.85,
                 label=["System A", "System B"])
    axes[1].set_title("LLM-judge direct score")
    axes[1].set_xlabel("Score (1–5)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_score_distributions.pdf")
    plt.close(fig)


def fig_judge_vs_human():
    annotations = load_human_annotations()["annotations"]
    direct = _load("judge_direct.json") or []
    h = {}
    for iid, v in mean_score(annotations, "A").items(): h[(iid, "A")] = v
    for iid, v in mean_score(annotations, "B").items(): h[(iid, "B")] = v

    j = aggregate_direct_scores(direct, paraphrase="v1_neutral",
                                use_reference=True)
    pairs_A = [(h[(iid, "A")], j["A"][iid]) for iid in j["A"] if (iid, "A") in h]
    pairs_B = [(h[(iid, "B")], j["B"][iid]) for iid in j["B"] if (iid, "B") in h]

    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    if pairs_A:
        ax.scatter(*zip(*pairs_A), label="System A", alpha=0.7)
    if pairs_B:
        ax.scatter(*zip(*pairs_B), label="System B", alpha=0.7, marker="s")

    all_pts = pairs_A + pairs_B
    if all_pts:
        xs = np.array([p[0] for p in all_pts])
        ys = np.array([p[1] for p in all_pts])
        if len(xs) > 1:
            m, b = np.polyfit(xs, ys, 1)
            xx = np.linspace(min(xs), max(xs), 50)
            ax.plot(xx, m*xx + b, "k--", alpha=0.6, lw=1, label=f"fit (slope={m:.2f})")
        ax.plot([1, 5], [1, 5], "0.5", lw=0.8, label="y=x")
    ax.set_xlabel("Human mean score")
    ax.set_ylabel("Judge score")
    ax.set_title("Judge vs Human (direct, with reference)")
    ax.legend(fontsize=8)
    ax.set_xlim(1, 5); ax.set_ylim(1, 5)
    fig.savefig(FIG / "fig2_judge_vs_human.pdf")
    plt.close(fig)


def fig_per_paraphrase():
    meta = _load("meta_eval.json")
    if not meta: return
    per = meta["prompt_sensitivity"]["per_paraphrase_correlation"]
    paras, rs, los, his = [], [], [], []
    for p, v in per.items():
        if v is None: continue
        paras.append(p)
        rs.append(v["spearman"]["r"])
        los.append(v["spearman"]["lo"])
        his.append(v["spearman"]["hi"])

    fig, ax = plt.subplots()
    x = np.arange(len(paras))
    ax.bar(x, rs, yerr=[np.array(rs)-np.array(los), np.array(his)-np.array(rs)],
           capsize=4, color="#4878d0")
    ax.set_xticks(x); ax.set_xticklabels(paras, rotation=20)
    ax.set_ylabel("Spearman ρ vs human")
    ax.set_title("Prompt-sensitivity: ρ across paraphrases")
    ax.axhline(0, color="0.5", lw=0.8)
    fig.savefig(FIG / "fig3_per_paraphrase.pdf")
    plt.close(fig)


def fig_verbosity():
    bias = _load("bias_analysis.json")
    items = load_main_dataset()["items"]
    direct = _load("judge_direct.json") or []
    j = aggregate_direct_scores(direct, paraphrase="v1_neutral",
                                use_reference=True)
    pts = []
    for it in items:
        iid = it["id"]
        if iid in j["A"] and iid in j["B"]:
            pts.append((len(it["system_A"]) - len(it["system_B"]),
                        j["A"][iid] - j["B"][iid]))
    if not pts: return
    xs, ys = zip(*pts)
    fig, ax = plt.subplots()
    ax.scatter(xs, ys, alpha=0.7)
    if bias and bias.get("verbosity_bias", {}).get("slope") is not None:
        s = bias["verbosity_bias"]["slope"]
        b = np.mean(ys) - s * np.mean(xs)
        xx = np.linspace(min(xs), max(xs), 50)
        ax.plot(xx, s*xx + b, "k--", alpha=0.6,
                label=f"slope={s:.4f}")
        ax.legend()
    ax.axhline(0, color="0.5", lw=0.8); ax.axvline(0, color="0.5", lw=0.8)
    ax.set_xlabel("len(system_A) − len(system_B)  (chars)")
    ax.set_ylabel("score(A) − score(B)")
    ax.set_title("Verbosity bias")
    fig.savefig(FIG / "fig4_verbosity.pdf")
    plt.close(fig)


def fig_position_bias():
    bias = _load("bias_analysis.json")
    if not bias: return
    pos = bias.get("position_bias_all_prompts") or bias.get("position_bias_v1") or {}
    by_p = pos.get("by_paraphrase", {})
    if not by_p:
        # fall back to overall
        rate = pos.get("overall", {}).get("rate_winner_is_first")
        flip = pos.get("overall", {}).get("flip_rate")
        labels = ["overall"]
        rates = [rate or 0]
        flips = [flip or 0]
    else:
        labels = list(by_p.keys())
        rates = [by_p[k].get("rate_winner_is_first") or 0 for k in labels]
        flips = [by_p[k].get("flip_rate") or 0 for k in labels]

    fig, ax = plt.subplots()
    x = np.arange(len(labels))
    ax.bar(x - 0.18, rates, width=0.36, label="P(winner = first)")
    ax.bar(x + 0.18, flips, width=0.36, label="flip rate")
    ax.axhline(0.5, color="r", ls=":", lw=0.9, label="unbiased (0.5 / 0)")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title("Position bias")
    ax.legend(fontsize=8)
    fig.savefig(FIG / "fig5_position_bias.pdf")
    plt.close(fig)


def fig_adversarial():
    s = _load("adversarial_summary.json")
    if not s: return
    cats = ["fluent_but_wrong", "correct_but_awkward", "paraphrase_vs_shift"]
    protos = ["direct", "pairwise", "rubric"]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(cats))
    w = 0.25
    for i, proto in enumerate(protos):
        vals = []
        for c in cats:
            d = s.get(proto, {}).get("by_category", {}).get(c, {})
            vals.append(d.get("accuracy") if d.get("accuracy") is not None else 0)
        ax.bar(x + (i - 1) * w, vals, width=w, label=proto)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy (A correctly preferred)")
    ax.set_title("Adversarial accuracy by category × protocol")
    ax.legend()
    fig.savefig(FIG / "fig6_adversarial.pdf")
    plt.close(fig)


def fig_cot_vs_nocot():
    s = _load("extension_cot_summary.json")
    if not s: return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

    # left: correlation
    labels = []; rs = []; errs = []
    for k in ("no_cot", "cot"):
        v = s["main_correlation_with_human"].get(k)
        if v is None: continue
        labels.append(k)
        rs.append(v["spearman"]["r"])
        errs.append([v["spearman"]["r"] - v["spearman"]["lo"],
                     v["spearman"]["hi"] - v["spearman"]["r"]])
    if labels:
        errs = np.array(errs).T
        axes[0].bar(labels, rs, yerr=errs, capsize=5, color=["#888","#4878d0"])
        axes[0].set_ylabel("Spearman ρ vs human")
        axes[0].set_title("Main set: correlation with human")
        axes[0].set_ylim(0, 1)

    # right: adversarial accuracy
    cats = ["fluent_but_wrong", "correct_but_awkward", "paraphrase_vs_shift"]
    x = np.arange(len(cats))
    w = 0.4
    for i, k in enumerate(("no_cot", "cot")):
        d = s["adversarial_accuracy"].get(k, {})
        vals = [d.get("by_category", {}).get(c, {}).get("accuracy") or 0
                for c in cats]
        axes[1].bar(x + (i - 0.5) * w, vals, width=w, label=k)
    axes[1].set_xticks(x); axes[1].set_xticklabels(cats, rotation=15)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Adversarial set: accuracy by category")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG / "fig7_cot_vs_nocot.pdf")
    plt.close(fig)


def main():
    for fn in (fig_score_distributions, fig_judge_vs_human, fig_per_paraphrase,
               fig_verbosity, fig_position_bias, fig_adversarial,
               fig_cot_vs_nocot):
        try:
            fn()
            print(f"OK   {fn.__name__}")
        except Exception as e:
            print(f"SKIP {fn.__name__}: {e}")
    print(f"Figures in {FIG}")


if __name__ == "__main__":
    main()
