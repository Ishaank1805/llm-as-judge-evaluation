"""
Chain-of-Thought vs no-reasoning judge prompts. Both protocols answer
the same direct-scoring question (1-5 score for one (src, hyp) pair),
differing only in whether the judge is asked to reason step-by-step
before answering.

Hypothesis: CoT improves correlation with humans on adversarial items
(forces the judge to articulate adequacy concerns) but adds noise on
clean items.

We hold reference setting and item set fixed across the two conditions
so the only delta is the reasoning instruction.
"""
from __future__ import annotations
import json
from textwrap import dedent

import config

SYSTEM = (
    f"You are an expert evaluator of {config.SRC_LANG_NAME}-to-"
    f"{config.TGT_LANG_NAME} machine translation. You score translations "
    f"on a 1-5 integer scale."
)

NO_COT_INSTRUCTION = dedent("""\
    Respond with a single JSON object on one line, no surrounding text:
        {"score": <integer 1-5>, "justification": "<one sentence>"}
""").strip()

COT_INSTRUCTION = dedent("""\
    First, think step by step about the translation:
      1. Does it preserve the source meaning? List any mistranslations.
      2. Is it grammatical and natural in the target language?
      3. Are named entities, numbers, and terms correctly rendered?
      4. Is the register appropriate?
    Then, on a NEW LINE, output a single JSON object — and nothing after it:
        {"score": <integer 1-5>, "justification": "<one sentence>"}
""").strip()


def build(item: dict, system: str, use_reference: bool,
          use_cot: bool) -> tuple[str, str]:
    assert system in ("A", "B")
    hyp = item[f"system_{system}"]
    body = f"Source ({config.SRC_LANG_NAME}): {item['source']}\n"
    if use_reference:
        body += f"Reference ({config.TGT_LANG_NAME}): {item['reference']}\n"
    body += f"Candidate ({config.TGT_LANG_NAME}): {hyp}\n\n"
    body += COT_INSTRUCTION if use_cot else NO_COT_INSTRUCTION
    return SYSTEM, body


def parse(raw: str) -> dict:
    """Extract the FINAL JSON object from a (possibly multi-line CoT) reply."""
    import re
    raw = raw.strip()

    # Find ALL JSON objects with a "score" key; take the last one.
    matches = list(re.finditer(r"\{[^{}]*\"score\"[^{}]*\}", raw, re.S))
    if matches:
        try:
            obj = json.loads(matches[-1].group(0))
            return _normalise(obj, raw)
        except Exception:
            pass

    # Fallback: a bare 1-5 integer in the final 100 chars
    tail = raw[-200:]
    m = re.search(r"\b([1-5])\b", tail)
    if m:
        return {"score": int(m.group(1)), "justification": tail,
                "reasoning": raw[:-len(tail)] if len(raw) > 200 else ""}

    return {"score": None, "justification": raw[:200],
            "reasoning": "", "_parse_failed": True}


def _normalise(obj: dict, raw: str) -> dict:
    score = obj.get("score")
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if isinstance(score, (int, float)):
        score = max(1, min(5, int(round(score))))
    else:
        score = None

    # Reasoning = everything before the final JSON
    import re
    last = list(re.finditer(r"\{[^{}]*\"score\"[^{}]*\}", raw, re.S))
    reasoning = raw[:last[-1].start()].strip() if last else ""

    return {
        "score":         score,
        "justification": str(obj.get("justification", ""))[:500],
        "reasoning":     reasoning[:2000],
    }
