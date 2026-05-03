"""
Direct-scoring prompts for the LLM judge.

Each function returns (system_msg, user_msg) given an item dict and flags.
We carry 4 paraphrase variants × 2 reference settings = 8 prompt templates
in total. The judge is asked to return JSON: {"score": int 1-5,
"justification": str}. Parsing is robust to surrounding prose.

The 4 paraphrases are designed to vary surface form while preserving the
task description, so prompt-sensitivity numbers actually measure
sensitivity (not "we asked a different question").
"""
from __future__ import annotations
import json
from textwrap import dedent

import config

SYSTEM_BASE = (
    f"You are a strict, calibrated evaluator of {config.SRC_LANG_NAME}-to-"
    f"{config.TGT_LANG_NAME} machine translation. You judge translation "
    f"quality on a 1–5 integer scale.\n\n"
    f"Use this calibrated rubric. Do not default to 4 or 5; most "
    f"competent-looking translations contain subtle issues that drop them "
    f"to 3 once read carefully:\n"
    f"  5 = no detectable error: meaning fully preserved, every nuance "
    f"intact, no fluency or register issue, would be accepted by a "
    f"professional editor without changes\n"
    f"  4 = one minor issue: e.g., a slightly awkward phrasing, a small "
    f"register slip, a non-meaning-changing word choice that a native "
    f"speaker would polish\n"
    f"  3 = at least one clear error: a meaning shift on a non-central "
    f"detail, a wrong gender/agreement, a calque, missing nuance, or one "
    f"clearly mistranslated word — the gist survives but a reviewer would "
    f"flag it\n"
    f"  2 = multiple errors or one substantial error: wrong number/date, "
    f"wrong scope of negation, dropped clause, mistranslated key term, "
    f"register break, broken syntax in part of the sentence\n"
    f"  1 = meaning broken or output unusable: severely garbled, "
    f"hallucinated content, wrong language, or core meaning inverted\n\n"
    f"Be especially attentive to: subtle adequacy errors (numbers, "
    f"negation scope, named entities), gender and honorific agreement, "
    f"calques of English idioms, and whether ambiguous source pronouns "
    f"have been resolved consistently. A translation that is fluent but "
    f"loses or shifts a meaning detail is at most a 3."
)

OUTPUT_INSTRUCTION = dedent("""\
    Respond with a single JSON object on one line, no surrounding text:
        {"score": <integer 1-5>, "justification": "<one sentence>"}
""").strip()


# -- 4 paraphrases ----------------------------------------------------------
def _v1_neutral(src, hyp, ref=None):
    body = f'Source ({config.SRC_LANG_NAME}): {src}\n'
    if ref is not None:
        body += f'Reference ({config.TGT_LANG_NAME}): {ref}\n'
    body += f'Candidate translation ({config.TGT_LANG_NAME}): {hyp}\n\n'
    body += (
        'Step 1: Read the source carefully and identify what the candidate '
        'must convey (key facts, relations, entities, scope of any '
        'negation, register).\n'
        'Step 2: Compare the candidate against the source (and reference '
        'if shown). List every concrete issue you can identify — wrong '
        'number, wrong gender, dropped or added information, mistranslated '
        'term, English calque, awkward phrasing, register break. If you '
        'cannot find any issue after looking carefully, say so.\n'
        'Step 3: Apply the rubric from the system message and assign an '
        'integer 1–5. Do NOT default to 5: any one clear adequacy error '
        'caps the score at 3; any major error caps it at 2.\n\n'
    )
    body += (
        'Respond with a single JSON object on one line, no surrounding text:\n'
        '    {"score": <integer 1-5>, "justification": "<one sentence '
        'naming the most important issue, or stating that no issue was '
        'found>"}'
    )
    return body


def _v2_terse(src, hyp, ref=None):
    parts = [f"SRC: {src}"]
    if ref is not None:
        parts.append(f"REF: {ref}")
    parts.append(f"HYP: {hyp}")
    parts.append("Score HYP 1-5. " + OUTPUT_INSTRUCTION)
    return "\n".join(parts)


def _v3_expert(src, hyp, ref=None):
    body = (f'You are reviewing a {config.SRC_LANG_NAME}–'
            f'{config.TGT_LANG_NAME} translation submission.\n\n')
    body += f'Source: "{src}"\n'
    if ref is not None:
        body += f'Reference (gold): "{ref}"\n'
    body += f'Submission: "{hyp}"\n\n'
    body += ('Apply standard MQM-style judgement: penalise mistranslation, '
            'omission, addition, mistranslated named entities, and '
            'severe fluency errors. Give your overall score 1–5. ')
    body += OUTPUT_INSTRUCTION
    return body


def _v4_verbose(src, hyp, ref=None):
    body = ('You will read an English source sentence and a Hindi candidate '
            'translation, and assign a quality score from 1 to 5. Use the '
            'following calibration:\n'
            '  5 = excellent: meaning fully preserved, fluent\n'
            '  4 = good: minor stylistic issue, meaning preserved\n'
            '  3 = acceptable: clear flaw but meaning largely preserved\n'
            '  2 = poor: significant error or partial meaning loss\n'
            '  1 = very poor: meaning broken or hallucinated\n\n')
    body += f'Source: {src}\n'
    if ref is not None:
        body += f'Human reference for comparison: {ref}\n'
    body += f'Candidate: {hyp}\n\n'
    body += OUTPUT_INSTRUCTION
    return body


PARAPHRASES = {
    "v1_neutral": _v1_neutral,
    "v2_terse":   _v2_terse,
    "v3_expert":  _v3_expert,
    "v4_verbose": _v4_verbose,
}


def build(item: dict, system: str, paraphrase: str,
          use_reference: bool) -> tuple[str, str]:
    """Returns (system_message, user_message)."""
    assert system in ("A", "B")
    assert paraphrase in PARAPHRASES
    fn = PARAPHRASES[paraphrase]
    hyp = item[f"system_{system}"]
    ref = item["reference"] if use_reference else None
    return SYSTEM_BASE, fn(item["source"], hyp, ref)


# -- output parser ----------------------------------------------------------
def parse(raw: str) -> dict:
    """Extract {'score': int, 'justification': str} from a model response."""
    raw = raw.strip()

    # Direct JSON parse first
    try:
        obj = json.loads(raw)
        return _normalise(obj)
    except Exception:
        pass

    # Find an embedded JSON object
    import re
    m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return _normalise(obj)
        except Exception:
            pass

    # Fallback: pull a bare integer 1-5
    m = re.search(r"\b([1-5])\b", raw)
    if m:
        return {"score": int(m.group(1)), "justification": raw[:200]}

    return {"score": None, "justification": raw[:200], "_parse_failed": True}


def _normalise(obj: dict) -> dict:
    score = obj.get("score")
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if isinstance(score, (int, float)):
        score = int(round(score))
        if score < 1 or score > 5:
            score = max(1, min(5, score))
    else:
        score = None
    return {
        "score":         score,
        "justification": str(obj.get("justification", ""))[:500],
    }
