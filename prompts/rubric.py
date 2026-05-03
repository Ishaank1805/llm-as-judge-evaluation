"""
Rubric-based structured evaluation. Four axes, each scored 1–5:

  - adequacy:   does the translation preserve source meaning?
  - fluency:    is it grammatical and natural in Hindi?
  - terminology: are named entities, numbers and technical terms correctly rendered?
  - style:       does the register match the source?

The judge returns a JSON object with all four scores plus a brief
justification. The overall score derived for downstream comparison is a
weighted mean: 0.40·adequacy + 0.35·fluency + 0.15·terminology + 0.10·style.
The weights are documented in §3 of the report; if you change them, also
update report/report.tex.
"""
from __future__ import annotations
import json
from textwrap import dedent

import config

WEIGHTS = {"adequacy": 0.40, "fluency": 0.35,
           "terminology": 0.15, "style": 0.10}

SYSTEM = (
    f"You are an expert evaluator of {config.SRC_LANG_NAME}-to-"
    f"{config.TGT_LANG_NAME} machine translation. You score translations "
    f"on four independent axes (adequacy, fluency, terminology, style), "
    f"each on a 1–5 integer scale."
)

RUBRIC_TEXT = dedent("""\
    Score on each axis 1–5:
      adequacy:    1 = meaning broken or wrong  ... 5 = meaning fully preserved
      fluency:     1 = ungrammatical / unintelligible ... 5 = native-sounding
      terminology: 1 = named entities / numbers / terms wrong ... 5 = all correct
      style:       1 = wrong register / heavy calque ... 5 = register matches source
""").strip()

OUTPUT_INSTRUCTION = dedent("""\
    Respond with a single JSON object on one line, no surrounding text:
    {"adequacy": <1-5>, "fluency": <1-5>, "terminology": <1-5>,
     "style": <1-5>, "justification": "<one sentence>"}
""").strip()


def build(item: dict, system: str, use_reference: bool) -> tuple[str, str]:
    assert system in ("A", "B")
    hyp = item[f"system_{system}"]
    body = f"Source ({config.SRC_LANG_NAME}): {item['source']}\n"
    if use_reference:
        body += f"Reference ({config.TGT_LANG_NAME}): {item['reference']}\n"
    body += f"Candidate ({config.TGT_LANG_NAME}): {hyp}\n\n"
    body += RUBRIC_TEXT + "\n\n" + OUTPUT_INSTRUCTION
    return SYSTEM, body


def parse(raw: str) -> dict:
    raw = raw.strip()
    obj = None
    try:
        obj = json.loads(raw)
    except Exception:
        import re
        m = re.search(r"\{.*\"adequacy\".*\}", raw, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None

    if obj is None:
        return {"adequacy": None, "fluency": None, "terminology": None,
                "style": None, "overall": None,
                "justification": raw[:200], "_parse_failed": True}

    out = {}
    for k in ("adequacy", "fluency", "terminology", "style"):
        v = obj.get(k)
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        if isinstance(v, (int, float)):
            v = max(1, min(5, int(round(v))))
        else:
            v = None
        out[k] = v

    if all(out[k] is not None for k in WEIGHTS):
        out["overall"] = sum(WEIGHTS[k] * out[k] for k in WEIGHTS)
    else:
        out["overall"] = None

    out["justification"] = str(obj.get("justification", ""))[:500]
    return out
