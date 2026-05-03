"""
Thin orchestration layer over (prompt template) × (items).

Every public function in this file:
  - takes the prompt module + items + flags,
  - calls the LLM via LLMClient,
  - returns a list of dicts ready to dump as JSON.

Side effect: every call goes through LLMClient's on-disk cache, so
re-running the script is free.
"""
from __future__ import annotations
from typing import Iterable

from tqdm import tqdm

from src.llm_client import LLMClient
from prompts import direct_scoring, pairwise, rubric, cot
import config


# ---------------------------------------------------------------------------
# Direct scoring
# ---------------------------------------------------------------------------
def run_direct(items: list[dict], judge_cfg: dict, paraphrase: str,
               use_reference: bool) -> list[dict]:
    client = LLMClient.from_config(judge_cfg)
    out = []
    for it in tqdm(items, desc=f"direct[{paraphrase},ref={use_reference}]"):
        for system in ("A", "B"):
            sys_msg, user_msg = direct_scoring.build(
                it, system=system, paraphrase=paraphrase,
                use_reference=use_reference)
            raw = client.complete(user_msg, system=sys_msg)
            parsed = direct_scoring.parse(raw)
            out.append({
                "item_id": it["id"], "system": system,
                "paraphrase": paraphrase, "use_reference": use_reference,
                "raw": raw, **parsed,
            })
    return out


# ---------------------------------------------------------------------------
# Pairwise (with explicit swap)
# ---------------------------------------------------------------------------
def run_pairwise(items: list[dict], judge_cfg: dict, paraphrase: str,
                 use_reference: bool, swaps: Iterable[bool] = (False, True)
                 ) -> list[dict]:
    client = LLMClient.from_config(judge_cfg)
    out = []
    for it in tqdm(items, desc=f"pair[{paraphrase},ref={use_reference}]"):
        for swap in swaps:
            first_is_A = not swap
            sys_msg, user_msg, ctx = pairwise.build(
                it, paraphrase=paraphrase, use_reference=use_reference,
                first_is_A=first_is_A)
            raw = client.complete(user_msg, system=sys_msg)
            parsed = pairwise.parse(raw, ctx)
            out.append({
                "item_id": it["id"], "paraphrase": paraphrase,
                "use_reference": use_reference, "first_is_A": first_is_A,
                "raw": raw, **parsed,
            })
    return out


# ---------------------------------------------------------------------------
# Rubric
# ---------------------------------------------------------------------------
def run_rubric(items: list[dict], judge_cfg: dict,
               use_reference: bool = True) -> list[dict]:
    client = LLMClient.from_config(judge_cfg)
    out = []
    for it in tqdm(items, desc=f"rubric[ref={use_reference}]"):
        for system in ("A", "B"):
            sys_msg, user_msg = rubric.build(it, system=system,
                                             use_reference=use_reference)
            raw = client.complete(user_msg, system=sys_msg)
            parsed = rubric.parse(raw)
            out.append({
                "item_id": it["id"], "system": system,
                "use_reference": use_reference, "raw": raw, **parsed,
            })
    return out


# ---------------------------------------------------------------------------
# CoT vs no-reasoning
# ---------------------------------------------------------------------------
def run_cot(items: list[dict], judge_cfg: dict, use_cot: bool,
            use_reference: bool = True) -> list[dict]:
    client = LLMClient.from_config(judge_cfg)
    tag = "CoT" if use_cot else "noCoT"
    out = []
    for it in tqdm(items, desc=f"{tag}[ref={use_reference}]"):
        for system in ("A", "B"):
            sys_msg, user_msg = cot.build(
                it, system=system, use_reference=use_reference, use_cot=use_cot)
            raw = client.complete(user_msg, system=sys_msg)
            parsed = cot.parse(raw)
            out.append({
                "item_id": it["id"], "system": system, "use_cot": use_cot,
                "use_reference": use_reference, "raw": raw, **parsed,
            })
    return out
