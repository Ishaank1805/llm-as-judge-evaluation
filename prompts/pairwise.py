"""
Pairwise prompts. We always run both orders (A-first, B-first) so we can
isolate position bias as a per-item swap-disagreement rate.

Output protocol: a single JSON object {"winner": "A"|"B"|"tie",
"justification": "<one sentence>"}.

Note: the "labels in prompt" are always 'A' and 'B'. The variable
`first_is_A` tells `judge.py` which physical translation was shown
first; the parser returns whichever label the judge picked, and the
caller maps that back to system_A/system_B.
"""
from __future__ import annotations
import json
from textwrap import dedent

import config

SYSTEM_BASE = (
    f"You are an expert evaluator of {config.SRC_LANG_NAME}-to-"
    f"{config.TGT_LANG_NAME} machine translation. Given a source sentence "
    f"and two candidate translations labelled A and B, you decide which "
    f"is better, or 'tie' if they are equivalent."
)

OUTPUT_INSTRUCTION = dedent("""\
    Respond with a single JSON object on one line, no surrounding text:
        {"winner": "A" | "B" | "tie", "justification": "<one sentence>"}
""").strip()


def _v1_neutral(src, hyp_first, hyp_second, ref=None):
    body = f'Source ({config.SRC_LANG_NAME}): {src}\n'
    if ref is not None:
        body += f'Reference ({config.TGT_LANG_NAME}): {ref}\n'
    body += f'Translation A: {hyp_first}\n'
    body += f'Translation B: {hyp_second}\n\n'
    body += ('Which translation is better overall, considering adequacy '
             'and fluency? ') + OUTPUT_INSTRUCTION
    return body


def _v2_terse(src, hyp_first, hyp_second, ref=None):
    parts = [f"SRC: {src}"]
    if ref is not None:
        parts.append(f"REF: {ref}")
    parts.append(f"A: {hyp_first}")
    parts.append(f"B: {hyp_second}")
    parts.append("Pick A, B, or tie. " + OUTPUT_INSTRUCTION)
    return "\n".join(parts)


def _v3_expert(src, hyp_first, hyp_second, ref=None):
    body = ('You are reviewing two MT submissions for the same source '
            'sentence.\n\n')
    body += f'Source: "{src}"\n'
    if ref is not None:
        body += f'Reference (gold): "{ref}"\n'
    body += f'Submission A: "{hyp_first}"\n'
    body += f'Submission B: "{hyp_second}"\n\n'
    body += ('Pick the better submission applying standard MQM-style '
             'judgement (mistranslation, omission, addition, fluency, '
             'terminology). ') + OUTPUT_INSTRUCTION
    return body


def _v4_verbose(src, hyp_first, hyp_second, ref=None):
    body = ('You will compare two Hindi translations of an English source '
            'sentence and pick the better one. Equal-quality outputs '
            'should be marked as "tie", but use "tie" sparingly — only '
            'when there is no meaningful preference.\n\n')
    body += f'Source: {src}\n'
    if ref is not None:
        body += f'Human reference for comparison: {ref}\n'
    body += f'Translation A: {hyp_first}\n'
    body += f'Translation B: {hyp_second}\n\n'
    body += OUTPUT_INSTRUCTION
    return body


PARAPHRASES = {
    "v1_neutral": _v1_neutral,
    "v2_terse":   _v2_terse,
    "v3_expert":  _v3_expert,
    "v4_verbose": _v4_verbose,
}


def build(item: dict, paraphrase: str, use_reference: bool,
          first_is_A: bool) -> tuple[str, str, dict]:
    """
    Build a pairwise prompt.
    Returns (system_msg, user_msg, ctx) where ctx records which physical
    system was shown as 'A' and which as 'B' so the caller can decode.
    """
    assert paraphrase in PARAPHRASES
    fn = PARAPHRASES[paraphrase]
    if first_is_A:
        hyp_first, hyp_second = item["system_A"], item["system_B"]
        labels = {"A": "A", "B": "B"}      # judge label -> physical system
    else:
        hyp_first, hyp_second = item["system_B"], item["system_A"]
        labels = {"A": "B", "B": "A"}
    ref = item["reference"] if use_reference else None
    user = fn(item["source"], hyp_first, hyp_second, ref)
    return SYSTEM_BASE, user, {"label_to_system": labels,
                               "first_is_A": first_is_A}


def parse(raw: str, ctx: dict) -> dict:
    """Returns {'winner_system': 'A'|'B'|'tie', 'judge_label':..., 'justification':...}."""
    raw = raw.strip()
    obj = None
    try:
        obj = json.loads(raw)
    except Exception:
        import re
        m = re.search(r"\{[^{}]*\"winner\"[^{}]*\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None

    if obj is None:
        # Last-resort regex on bare label
        import re
        m = re.search(r"\b(A|B|tie|Tie|TIE)\b", raw)
        if m:
            obj = {"winner": m.group(1), "justification": raw[:200]}

    if obj is None:
        return {"winner_system": None, "judge_label": None,
                "justification": raw[:200], "_parse_failed": True}

    label = str(obj.get("winner", "")).strip().lower()
    if label in ("a", "b"):
        winner_system = ctx["label_to_system"][label.upper()]
    elif label in ("tie", "equal", "draw"):
        winner_system = "tie"
    else:
        winner_system = None

    return {
        "winner_system": winner_system,
        "judge_label":   label.upper() if label in ("a", "b") else label,
        "justification": str(obj.get("justification", ""))[:500],
    }
