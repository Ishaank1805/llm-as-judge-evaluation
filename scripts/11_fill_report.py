"""Step 11 — Substitute results into report/report.tex.

Reads results/*.json and replaces \var{name} placeholders in the LaTeX
source. Writes report/report.filled.tex (build that one).

Placeholder convention: \var{some_dotted_path} where the path indexes
into a flat dictionary keyed by underscored fully-qualified names. See
the dictionary below for the full list.
"""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

REPORT_IN  = ROOT / "report" / "report.tex"
REPORT_OUT = ROOT / "report" / "report.filled.tex"


def _load(name):
    p = config.RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(v, kind="float"):
    if v is None:  return "n/a"
    if kind == "int":   return f"{int(v)}"
    if kind == "pct":   return f"{100*v:.1f}\\%"
    if kind == "p":
        return f"{v:.3f}" if v >= 1e-3 else f"{v:.1e}"
    return f"{v:.3f}"


def build_var_dict():
    iaa  = _load("human_iaa.json") or {}
    meta = _load("meta_eval.json") or {}
    bias = _load("bias_analysis.json") or {}
    adv  = _load("adversarial_summary.json") or {}
    cot  = _load("extension_cot_summary.json") or {}

    direct = meta.get("direct_v1_with_ref", {}).get(
        "correlation_with_human_score", {}) or {}
    rubric = meta.get("rubric_with_ref", {}).get(
        "correlation_with_human_score", {}) or {}
    pairw  = meta.get("pairwise_v1_with_ref", {}) or {}
    pswap  = pairw.get("swap_consistency", {}) or {}
    pagr   = pairw.get("agreement_with_human_majority", {}) or {}
    sweep  = meta.get("prompt_sensitivity", {}) or {}

    pos = bias.get("position_bias_v1", {}).get("overall", {}) or {}
    verb = bias.get("verbosity_bias", {}) or {}

    def D(key, val): out[key] = val
    out: dict[str, str] = {}

    # ---- Section 3: human eval ----
    D("n_items",          _fmt(iaa.get("n_items"), "int"))
    D("n_annotators",     _fmt(iaa.get("n_annotators"), "int"))
    D("fleiss_kappa",     _fmt(iaa.get("fleiss_kappa_preference")))
    D("alpha_score_A",    _fmt(iaa.get("krippendorff_alpha_score_A")))
    D("alpha_score_B",    _fmt(iaa.get("krippendorff_alpha_score_B")))

    gold = iaa.get("gold_ranking_system_level") or {}
    D("gold_winner",      str(gold.get("winner", "n/a")))
    D("gold_mean_diff",   _fmt(gold.get("mean_diff")))
    ci = gold.get("ci_95") or [None, None]
    D("gold_ci_lo",       _fmt(ci[0]))
    D("gold_ci_hi",       _fmt(ci[1]))
    D("gold_p",           _fmt(gold.get("wilcoxon_p"), "p"))
    D("gold_d",           _fmt(gold.get("cohens_d")))
    D("gold_n",           _fmt(gold.get("n"), "int"))

    # ---- Section 5: meta-eval ----
    sp = direct.get("spearman", {}) or {}
    kn = direct.get("kendall", {}) or {}
    D("direct_spearman",     _fmt(sp.get("r")))
    D("direct_spearman_lo",  _fmt(sp.get("lo")))
    D("direct_spearman_hi",  _fmt(sp.get("hi")))
    D("direct_kendall",      _fmt(kn.get("tau")))

    rsp = rubric.get("spearman", {}) or {}
    rkn = rubric.get("kendall", {}) or {}
    D("rubric_spearman",  _fmt(rsp.get("r")))
    D("rubric_kendall",   _fmt(rkn.get("tau")))

    D("pairwise_agreement",     _fmt(pagr.get("agreement"), "pct"))
    D("pairwise_agreement_lo",  _fmt(pagr.get("lo"), "pct"))
    D("pairwise_agreement_hi",  _fmt(pagr.get("hi"), "pct"))
    D("swap_consistency",       _fmt(pswap.get("consistency_rate"), "pct"))
    D("swap_flip_rate",         _fmt(pswap.get("flip_rate_position_bias"), "pct"))

    pc = sweep.get("score_consistency_across_paraphrases", {}) or {}
    D("paraphrase_var",         _fmt(pc.get("mean_variance_across_paraphrases")))
    D("paraphrase_unanimous",   _fmt(pc.get("fraction_unanimous"), "pct"))

    # Per-paraphrase pairwise-agreement spread (used by Q4 of Critical Qs)
    ppa = sweep.get("per_paraphrase_pairwise_agreement", {}) or {}
    ppa_vals = [v["agreement"] for v in ppa.values()
                if isinstance(v, dict) and v.get("agreement") is not None]
    if ppa_vals:
        D("ppa_min", _fmt(min(ppa_vals), "pct"))
        D("ppa_max", _fmt(max(ppa_vals), "pct"))
        D("ppa_spread", _fmt(max(ppa_vals) - min(ppa_vals), "pct"))
    else:
        D("ppa_min", "n/a"); D("ppa_max", "n/a"); D("ppa_spread", "n/a")

    # Per-tag correlation (used by Q1 of Critical Qs)
    ptag = meta.get("per_tag_correlation", {}) or {}
    D("best_tag",   str(ptag.get("best_tag")  or "n/a").replace("_", "\\_"))
    D("best_tag_r", _fmt(ptag.get("best_r")))
    D("worst_tag",  str(ptag.get("worst_tag") or "n/a").replace("_", "\\_"))
    D("worst_tag_r",_fmt(ptag.get("worst_r")))

    # ---- Section 6: bias ----
    D("position_first_rate",   _fmt(pos.get("rate_winner_is_first"), "pct"))
    D("position_p_value",      _fmt(pos.get("p_value_vs_50"), "p"))
    D("position_flip_rate",    _fmt(pos.get("flip_rate"), "pct"))
    D("verbosity_slope",       _fmt(verb.get("slope")))
    ci = verb.get("slope_ci") or [None, None]
    D("verbosity_ci_lo",       _fmt(ci[0]))
    D("verbosity_ci_hi",       _fmt(ci[1]))
    D("verbosity_p",           _fmt(verb.get("slope_p_value"), "p"))

    rb = bias.get("reference_bias", {}) or {}
    rA = rb.get("delta_with_ref_minus_no_ref_systemA") or {}
    rB = rb.get("delta_with_ref_minus_no_ref_systemB") or {}
    D("ref_delta_A",  _fmt(rA.get("mean")))
    D("ref_delta_B",  _fmt(rB.get("mean")))
    D("ref_p_A",      _fmt(rA.get("p_value"), "p"))
    D("ref_p_B",      _fmt(rB.get("p_value"), "p"))

    sp_ = bias.get("self_preference") or {}
    if sp_.get("skipped"):
        D("self_pref_gap",  "n/a (no secondary judge)")
        D("self_pref_p",    "n/a")
    else:
        D("self_pref_gap",  _fmt(sp_.get("gap"), "pct"))
        D("self_pref_p",    _fmt(sp_.get("p_value"), "p"))

    # ---- Section 7: adversarial ----
    for proto in ("direct", "pairwise", "rubric"):
        d = adv.get(proto, {}) or {}
        ov = d.get("overall", {}) or {}
        D(f"adv_{proto}_overall", _fmt(ov.get("accuracy"), "pct"))
        D(f"adv_{proto}_overall_p_two", _fmt(ov.get("p_vs_chance_two_sided"), "p"))
        for cat in ("fluent_but_wrong", "correct_but_awkward",
                    "paraphrase_vs_shift"):
            v = d.get("by_category", {}).get(cat, {})
            D(f"adv_{proto}_{cat}",
              _fmt(v.get("accuracy"), "pct"))
            D(f"adv_{proto}_{cat}_p_two",
              _fmt(v.get("p_vs_chance_two_sided"), "p"))
            D(f"adv_{proto}_{cat}_p_below",
              _fmt(v.get("p_below_chance"), "p"))

    # ---- Section 6: failure taxonomy ----
    fs = _load("failure_summary.json") or {}
    main_fail = (fs.get("main_set", {}) or {}).get("judge_vs_human", {}) or {}
    D("n_main_failures",       _fmt(main_fail.get("total"), "int"))
    D("dominant_failure_mode", str(main_fail.get("dominant_mode") or "n/a")
                                  .replace("_", "\\_"))
    D("dominant_failure_pct",  _fmt(main_fail.get("dominant_share"), "pct"))
    internal = (fs.get("main_set", {}) or {}).get("internal_inconsistency", {}) or {}
    D("n_internal_inconsistent", _fmt(internal.get("n_items_strong_disagreement"), "int"))
    D("pct_internal_inconsistent", _fmt(internal.get("fraction"), "pct"))

    # ---- Section 8: extension ----
    for k in ("no_cot", "cot"):
        c = (cot.get("main_correlation_with_human", {}) or {}).get(k) or {}
        sp = c.get("spearman", {}) or {}
        D(f"ext_{k}_spearman", _fmt(sp.get("r")))
        a = (cot.get("adversarial_accuracy", {}) or {}).get(k, {}) or {}
        ov = a.get("overall", {}) or {}
        D(f"ext_{k}_adv", _fmt(ov.get("accuracy"), "pct"))
        for cat in ("fluent_but_wrong", "correct_but_awkward",
                    "paraphrase_vs_shift"):
            v = a.get("by_category", {}).get(cat, {}).get("accuracy")
            D(f"ext_{k}_{cat}", _fmt(v, "pct"))

    # CoT vs noCoT significance tests
    diff = cot.get("main_correlation_difference_cot_minus_nocot", {}) or {}
    D("cot_diff_corr", _fmt(diff.get("diff")))
    ci = diff.get("ci_95") or [None, None]
    D("cot_diff_lo",   _fmt(ci[0]))
    D("cot_diff_hi",   _fmt(ci[1]))
    D("cot_diff_p",    _fmt(diff.get("p_bootstrap"), "p"))

    mn = cot.get("adversarial_mcnemar_cot_vs_nocot", {}) or {}
    D("cot_mcnemar_p",      _fmt(mn.get("p_exact"), "p"))
    D("cot_mcnemar_only_cot", _fmt(mn.get("only_a_correct"), "int"))
    D("cot_mcnemar_only_nocot", _fmt(mn.get("only_b_correct"), "int"))
    D("cot_mcnemar_both",   _fmt(mn.get("both_correct"), "int"))
    D("cot_mcnemar_neither",_fmt(mn.get("neither_correct"), "int"))

    return out


def main():
    if not REPORT_IN.exists():
        raise SystemExit(f"Missing {REPORT_IN}")

    src = REPORT_IN.read_text(encoding="utf-8")
    vars_ = build_var_dict()

    def replace(m):
        name = m.group(1)
        return vars_.get(name, f"\\textbf{{??{name}??}}")

    out = re.sub(r"\\var\{([a-zA-Z0-9_]+)\}", replace, src)
    REPORT_OUT.write_text(out, encoding="utf-8")
    n_unfilled = out.count("??")
    print(f"Wrote {REPORT_OUT}")
    if n_unfilled:
        print(f"WARNING: {n_unfilled//2} placeholders still unresolved "
              f"(search for ?? in the .tex).")
    else:
        print("All placeholders resolved.")


if __name__ == "__main__":
    main()
