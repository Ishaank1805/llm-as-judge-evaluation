"""Central configuration. Edit knobs here; do not scatter them across scripts."""
from __future__ import annotations
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------
SRC_LANG = "en"
TGT_LANG = "hi"
SRC_LANG_NAME = "English"
TGT_LANG_NAME = "Hindi"

# ---------------------------------------------------------------------------
# Paths — heavy artifacts go to /scratch (HPC convention), small results
# (JSONs, figures, report) stay with the project so they're easy to find.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# SCRATCH_DIR holds large/regeneratable artifacts: HuggingFace weight
# cache and the LLM-call response cache. Override with $SCRATCH_DIR.
SCRATCH_DIR = Path(os.environ.get("SCRATCH_DIR",
                                  "/scratch/ishaan.karan/mt_llm_judge"))
HF_CACHE_DIR  = SCRATCH_DIR / "hf_cache"     # transformers + datasets weights
CACHE_DIR     = SCRATCH_DIR / "_llm_cache"   # judge + system call cache

# Point HuggingFace + datasets libraries at the scratch cache. Setting
# these env vars before transformers/datasets are imported is what
# actually redirects downloads — config.py is imported first by every
# script via `import config`, so this runs before any HF import.
# HF_HOME is the canonical setting and covers transformers + datasets +
# hub; the deprecated TRANSFORMERS_CACHE is intentionally not set.
os.environ.setdefault("HF_HOME",          str(HF_CACHE_DIR))
os.environ.setdefault("HF_DATASETS_CACHE",  str(HF_CACHE_DIR / "datasets"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR / "hub"))

# Use the hf_transfer streaming downloader if installed (Rust-based,
# faster + lower memory than the Python default). On HPC nodes the
# default downloader can buffer entire shards in RAM and trigger
# OOM-kill on multi-GB Gemma 3 shards.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

for d in (RESULTS_DIR, FIGURES_DIR, CACHE_DIR, HF_CACHE_DIR,
          HF_CACHE_DIR / "datasets",
          HF_CACHE_DIR / "hub"):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------
# 50 items hand-curated in data/build_dataset.py (CURATED_ITEMS list).
# Each item targets a known MT failure mode and ships with a
# hand-written Hindi reference. SAMPLING_SEED is kept for the
# annotator-packet shuffling and any other randomized-but-reproducible
# downstream step.
N_ITEMS = 50
SAMPLING_SEED = 20260503

# System A: Llama 3.3 70B Versatile (Meta), via Groq free tier.
# System B: GPT-OSS 120B (OpenAI), via OpenRouter free tier.
#
# Different families: Meta Llama (dense ~70B) vs OpenAI GPT-OSS
# (~120B Mixture-of-Experts). Both are open-weight LLMs at large
# scale, served via free hosted APIs; gated by $GROQ_API_KEY and
# $OPENROUTER_API_KEY respectively.
SYSTEM_A_MODEL = {
    "provider":   "groq",
    "model":      "llama-3.3-70b-versatile",
    "max_tokens": 512,
    "temperature": 0.0,
}

SYSTEM_B_MODEL = {
    "provider":   "openrouter",
    "model":      "openai/gpt-oss-120b:free",
    "max_tokens": 512,
    "temperature": 0.0,
}

# ---------------------------------------------------------------------------
# Judges (Gemini free tier; multi-key round-robin)
# ---------------------------------------------------------------------------
PRIMARY_JUDGE = {
    "provider": "gemini",
    "model":    "gemini-3.1-flash-lite-preview",
    "max_tokens": 1024,
    "temperature": 0.0,
}

# Self-preference analysis requires a different judge family. Set to None
# to skip (default). To enable, set OPENAI_API_KEY and uncomment:
# SECONDARY_JUDGE = {
#     "provider": "openai",
#     "model":    "gpt-4o-2024-08-06",
#     "max_tokens": 1024,
#     "temperature": 0.0,
# }
SECONDARY_JUDGE = None

# Self-preference: which model family wrote System A?
# Used by the optional self-preference analysis (only meaningful when a
# secondary judge from a different family is enabled). System A is
# Google's Gemma; System B is Alibaba's Qwen — different families, so
# any judge in either family could exhibit family-level self-preference.
SYSTEM_A_AUTHOR = "meta"

# ---------------------------------------------------------------------------
# Gemini rate-limit policy (matches phase2_04_gemini_judge.py pattern)
# ---------------------------------------------------------------------------
GEMINI_RPM = 15           # requests per minute per key
GEMINI_RPD = 500          # requests per day per key (free-tier guard)

# ---------------------------------------------------------------------------
# Prompt-sensitivity sweep
# ---------------------------------------------------------------------------
# NOTE on quota: 4 paraphrases × 50 items × 2 systems × 2 ref settings = 800
# direct calls. Plus pairwise sweep, plus headline runs, plus CoT, plus
# adversarial — full pipeline is ~2700 calls. With 6 Gemini keys × 500 RPD
# = 3000 calls/day, the entire pipeline fits in one day with margin to spare.
# Cache makes resumption free if you do hit a quota.
PROMPT_PARAPHRASES = ["v1_neutral", "v2_terse", "v3_expert", "v4_verbose"]
USE_REFERENCE = [True, False]
SWAP_AB = [False, True]

# ---------------------------------------------------------------------------
# API keys (read from env)
# ---------------------------------------------------------------------------
def _collect_gemini_keys() -> list[str]:
    keys = []
    for env in ("GEMINI_KEY_1", "GEMINI_KEY_2", "GEMINI_KEY_3",
                "GEMINI_KEY_4", "GEMINI_KEY_5", "GEMINI_KEY_6",
                "GEMINI_API_KEY"):
        k = os.environ.get(env, "").strip()
        if k and k not in keys:
            keys.append(k)
    return keys


GEMINI_API_KEYS    = _collect_gemini_keys()
ANTHROPIC_API_KEY  = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY     = os.environ.get("OPENAI_API_KEY")

# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 1000
RNG_SEED = 20260503
