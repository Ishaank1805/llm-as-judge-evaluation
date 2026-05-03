"""
Unified LLM client wrapping Gemini, Anthropic, and OpenAI.

Gemini (default for this project) uses the same multi-key round-robin and
per-key rate limiting as `phase2_04_gemini_judge.py`:
  - Round-robin across GEMINI_KEY_1..3 (and GEMINI_API_KEY if set).
  - GEMINI_RPM requests per minute per key (default 15).
  - GEMINI_RPD requests per day per key (default 500).
  - When all keys hit RPD, raise — re-run tomorrow; cached calls are free.

All providers share an SHA-256 on-disk cache keyed by (provider, model,
system, user, temperature, max_tokens). Cache hits are free.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

import config


class LLMClient:
    def __init__(self, provider: str, model: str,
                 max_tokens: int = 1024, temperature: float = 0.0,
                 cache_dir: Optional[Path] = None):
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.cache_dir = cache_dir or config.CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if provider == "gemini":
            self._setup_gemini()
        elif provider == "anthropic":
            self._setup_anthropic()
        elif provider == "openai":
            self._setup_openai()
        elif provider == "hf_local":
            self._setup_hf_local()
        elif provider == "hf_api":
            self._setup_hf_api()
        elif provider == "openrouter":
            self._setup_openrouter()
        elif provider == "groq":
            self._setup_groq()
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @classmethod
    def from_config(cls, cfg: dict) -> "LLMClient":
        return cls(
            provider=cfg["provider"],
            model=cfg["model"],
            max_tokens=cfg.get("max_tokens", 1024),
            temperature=cfg.get("temperature", 0.0),
        )

    # ------------------------------------------------------------------
    # Provider setup
    # ------------------------------------------------------------------
    def _setup_gemini(self):
        try:
            from google import genai  # noqa: F401
        except ImportError:
            raise SystemExit(
                "google-genai not installed. `pip install google-genai`."
            )
        from google import genai
        keys = config.GEMINI_API_KEYS
        if not keys:
            raise RuntimeError(
                "No Gemini keys found. Set GEMINI_KEY_1, GEMINI_KEY_2, "
                "GEMINI_KEY_3, or GEMINI_API_KEY in the environment."
            )
        self._gemini_clients = [genai.Client(api_key=k) for k in keys]
        self._n_keys = len(self._gemini_clients)
        self._key_idx = 0
        self._key_last_call = [0.0] * self._n_keys
        self._key_count = [0] * self._n_keys
        self._rpm = config.GEMINI_RPM
        self._rpd = config.GEMINI_RPD
        self._gemini_delay = 60.0 / self._rpm + 0.2
        self._gemini_total = 0
        self._gemini_failures = 0

    def _setup_anthropic(self):
        import anthropic
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError("ANTHROPIC_API_KEY not set.")
        self._client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    def _setup_openai(self):
        import openai
        if not config.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY not set.")
        self._client = openai.OpenAI(api_key=config.OPENAI_API_KEY)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def complete(self, user: str, system: str = "") -> str:
        key = self._cache_key(system, user)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        for attempt in range(4):
            try:
                if self.provider == "gemini":
                    text = self._call_gemini(system, user)
                elif self.provider == "anthropic":
                    text = self._call_anthropic(system, user)
                elif self.provider == "openai":
                    text = self._call_openai(system, user)
                elif self.provider == "hf_local":
                    text = self._call_hf_local(system, user)
                elif self.provider == "hf_api":
                    text = self._call_hf_api(system, user)
                elif self.provider == "openrouter":
                    text = self._call_openrouter(system, user)
                elif self.provider == "groq":
                    text = self._call_groq(system, user)
                else:
                    raise ValueError(self.provider)

                if not text:
                    raise RuntimeError("Empty response from model")

                self._cache_put(key, text)
                return text
            except QuotaExhausted:
                # Don't retry; tell the caller so they can stop the run.
                raise
            except Exception as e:
                wait = 2 ** attempt
                print(f"[{self.provider}] retry {attempt+1} after {wait}s: {e}")
                time.sleep(wait)

        raise RuntimeError("LLM call failed after retries")

    # ------------------------------------------------------------------
    # Gemini
    # ------------------------------------------------------------------
    def _call_gemini(self, system: str, user: str) -> str:
        from google.genai import types

        cfg_kwargs = dict(
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )
        if system:
            cfg_kwargs["system_instruction"] = system
        cfg = types.GenerateContentConfig(**cfg_kwargs)

        # Round-robin through keys; honour per-key RPM and RPD.
        for _ in range(self._n_keys):
            i = self._key_idx
            self._key_idx = (self._key_idx + 1) % self._n_keys

            if self._key_count[i] >= self._rpd:
                continue
            elapsed = time.time() - self._key_last_call[i]
            if elapsed < self._gemini_delay:
                time.sleep(self._gemini_delay - elapsed)

            try:
                self._key_last_call[i] = time.time()
                self._key_count[i] += 1
                self._gemini_total += 1
                r = self._gemini_clients[i].models.generate_content(
                    model=self.model, contents=user, config=cfg,
                )
                return self._extract_gemini_text(r)
            except Exception as e:
                self._gemini_failures += 1
                msg = str(e).lower()
                # If this key is rate-limited, mark it exhausted for today
                # rather than re-trying it on the next request.
                if "quota" in msg or "resource_exhausted" in msg or "429" in msg:
                    self._key_count[i] = self._rpd
                    continue
                # For other transient errors, raise to outer retry loop.
                raise

        # All keys are at RPD.
        if all(c >= self._rpd for c in self._key_count):
            raise QuotaExhausted(
                f"All {self._n_keys} Gemini keys hit RPD={self._rpd}. "
                "Re-run tomorrow; cached calls will skip and only the "
                "remaining ones will go through."
            )
        # Reached only on transient failure across every key.
        raise RuntimeError("All Gemini keys failed for this call")

    def _extract_gemini_text(self, r) -> str:
        try:
            parts = r.candidates[0].content.parts
            text = "".join(p.text for p in parts
                           if hasattr(p, "text") and p.text)
            if text.strip():
                return text.strip()
        except Exception:
            pass
        try:
            return (r.text or "").strip()
        except Exception:
            return ""

    def gemini_status(self) -> str:
        if self.provider != "gemini":
            return ""
        per_key = " | ".join(f"K{i+1}:{self._key_count[i]}"
                             for i in range(self._n_keys))
        remaining = sum(self._rpd - c for c in self._key_count)
        return (f"[{per_key}] total={self._gemini_total} "
                f"failures={self._gemini_failures} remaining_today={remaining}")

    # ------------------------------------------------------------------
    # Anthropic
    # ------------------------------------------------------------------
    def _call_anthropic(self, system: str, user: str) -> str:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": user}],
        )
        if system:
            kwargs["system"] = system
        msg = self._client.messages.create(**kwargs)
        parts = []
        for block in msg.content:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "".join(parts).strip()

    # ------------------------------------------------------------------
    # OpenAI
    # ------------------------------------------------------------------
    def _call_openai(self, system: str, user: str) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content.strip()

    # ------------------------------------------------------------------
    # Local HuggingFace (open-weight models running on local GPU)
    # ------------------------------------------------------------------
    def _setup_hf_local(self):
        try:
            import torch  # noqa: F401
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError:
            raise SystemExit(
                "transformers + torch required for hf_local provider. "
                "`pip install transformers torch`."
            )
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        print(f"[hf_local] Loading {self.model} ...")
        dtype = torch.bfloat16 if (torch.cuda.is_available() and
                                    torch.cuda.is_bf16_supported()) else torch.float16

        # If the model is large (≥20B), default to 4-bit quantization so
        # both systems fit in 48 GB VRAM with room for activations.
        # Override by passing model.startswith("HF_LOCAL_FP16_") in config.
        size_hint = self.model.lower()
        big = any(s in size_hint for s in ("27b", "32b", "70b", "72b"))

        load_kwargs = dict(
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
        if big:
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
                # device_map handled by bitsandbytes
                load_kwargs.pop("torch_dtype", None)
                print(f"[hf_local] Using 4-bit NF4 quantization for {self.model}")
            except ImportError:
                print(f"[hf_local] WARN: bitsandbytes not installed; "
                      f"loading {self.model} at full bf16/fp16 — may OOM.")

        # Gated repos (e.g. Gemma) authenticate via $HF_TOKEN or the
        # token written by `huggingface-cli login`. token=True picks up
        # whichever is present; harmless for ungated repos.
        self._hf_tok = AutoTokenizer.from_pretrained(self.model, token=True)
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            self.model, token=True, **load_kwargs,
        )
        self._hf_model.eval()
        if self._hf_tok.pad_token_id is None:
            self._hf_tok.pad_token_id = self._hf_tok.eos_token_id
        print(f"[hf_local] {self.model} ready on "
              f"{next(self._hf_model.parameters()).device}")

    def _call_hf_local(self, system: str, user: str) -> str:
        import torch

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        try:
            prompt = self._hf_tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            collapsed = (system + "\n\n" + user) if system else user
            prompt = self._hf_tok.apply_chat_template(
                [{"role": "user", "content": collapsed}],
                tokenize=False, add_generation_prompt=True,
            )

        # Constrain prompt length aggressively — translation prompts are
        # short (a sentence + scaffolding); 1024 tokens is plenty and
        # prevents accidental KV-cache blowup on long-context models
        # like Gemma 3 (which advertises 128K).
        inputs = self._hf_tok(
            prompt, return_tensors="pt", truncation=True, max_length=1024,
        ).to(self._hf_model.device)

        gen_kwargs = dict(
            max_new_tokens=self.max_tokens,
            do_sample=(self.temperature > 0),
            num_beams=1,                 # greedy — beam search holds N copies of the KV cache
            use_cache=True,
            pad_token_id=self._hf_tok.pad_token_id,
        )
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            out = self._hf_model.generate(**inputs, **gen_kwargs)

        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        text = self._hf_tok.decode(new_tokens, skip_special_tokens=True)
        return text.strip()

    def unload(self):
        """Release GPU memory (HF local only). Safe no-op for API providers."""
        if self.provider != "hf_local":
            return
        import gc
        # Drop model + tokenizer references and force CUDA cache flush.
        if hasattr(self, "_hf_model"):
            try:
                self._hf_model.cpu()
            except Exception:
                pass
            del self._hf_model
        if hasattr(self, "_hf_tok"):
            del self._hf_tok
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass
        print(f"[hf_local] Unloaded {self.model} from GPU.")

    # ------------------------------------------------------------------
    # HuggingFace Inference API (hosted; no local GPU needed)
    # ------------------------------------------------------------------
    def _setup_hf_api(self):
        try:
            from huggingface_hub import InferenceClient  # noqa: F401
        except ImportError:
            raise SystemExit(
                "huggingface_hub required for hf_api provider. "
                "`pip install -U huggingface_hub`."
            )
        from huggingface_hub import InferenceClient

        token = (os.environ.get("HF_TOKEN")
                 or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        if not token:
            raise RuntimeError(
                "hf_api requires $HF_TOKEN. Get one at "
                "https://huggingface.co/settings/tokens, then "
                "`export HF_TOKEN=hf_xxx`."
            )
        self._hf_api_client = InferenceClient(token=token)
        print(f"[hf_api] Configured for {self.model}")

    def _call_hf_api(self, system: str, user: str) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        try:
            resp = self._hf_api_client.chat_completion(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature if self.temperature > 0 else 0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            msg = str(e).lower()
            # Some models reject system role; retry with it folded into user
            if system and ("system" in msg or "role" in msg):
                collapsed = system + "\n\n" + user
                resp = self._hf_api_client.chat_completion(
                    model=self.model,
                    messages=[{"role": "user", "content": collapsed}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature if self.temperature > 0 else 0.0,
                )
                return resp.choices[0].message.content.strip()
            raise

    # ------------------------------------------------------------------
    # OpenRouter (OpenAI-compatible REST; free models available)
    # ------------------------------------------------------------------
    def _setup_openrouter(self):
        try:
            from openai import OpenAI
        except ImportError:
            raise SystemExit(
                "openai package required for openrouter provider. "
                "`pip install -U openai`."
            )
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "openrouter requires $OPENROUTER_API_KEY. Get one (free) "
                "at https://openrouter.ai/keys, then "
                "`export OPENROUTER_API_KEY=sk-or-...`."
            )
        # OpenRouter is OpenAI-compatible at /api/v1.
        self._client = OpenAI(
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
        )
        # Optional headers — set if present, harmless if missing.
        self._or_extra_headers = {}
        if os.environ.get("OPENROUTER_REFERER"):
            self._or_extra_headers["HTTP-Referer"] = os.environ["OPENROUTER_REFERER"]
        if os.environ.get("OPENROUTER_TITLE"):
            self._or_extra_headers["X-Title"] = os.environ["OPENROUTER_TITLE"]
        print(f"[openrouter] Configured for {self.model}")

    def _call_openrouter(self, system: str, user: str) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        kwargs = dict(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        if self._or_extra_headers:
            kwargs["extra_headers"] = self._or_extra_headers

        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            msg = str(e).lower()
            if system and ("system" in msg or "role" in msg):
                # Retry with system folded into user message
                kwargs["messages"] = [{"role": "user",
                                       "content": system + "\n\n" + user}]
                resp = self._client.chat.completions.create(**kwargs)
            else:
                raise
        # OpenRouter sometimes returns provider-error metadata instead of
        # content (e.g., when a free model is rate-limited). Surface it.
        msg = resp.choices[0].message
        if msg.content is None:
            raise RuntimeError(
                f"OpenRouter returned no content for {self.model}. "
                f"Full response: {resp}"
            )
        return msg.content.strip()

    # ------------------------------------------------------------------
    # Groq (OpenAI-compatible REST; very fast, generous free tier)
    # ------------------------------------------------------------------
    def _setup_groq(self):
        try:
            from openai import OpenAI
        except ImportError:
            raise SystemExit(
                "openai package required for groq provider. "
                "`pip install -U openai`."
            )
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError(
                "groq requires $GROQ_API_KEY. Get one (free) at "
                "https://console.groq.com/keys, then "
                "`export GROQ_API_KEY=gsk_...`."
            )
        self._client = OpenAI(
            api_key=key,
            base_url="https://api.groq.com/openai/v1",
        )
        print(f"[groq] Configured for {self.model}")

    def _call_groq(self, system: str, user: str) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        except Exception as e:
            msg = str(e).lower()
            if system and ("system" in msg or "role" in msg):
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user",
                               "content": system + "\n\n" + user}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            else:
                raise
        msg = resp.choices[0].message
        if msg.content is None:
            raise RuntimeError(
                f"Groq returned no content for {self.model}. "
                f"Full response: {resp}"
            )
        return msg.content.strip()

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------
    def _cache_key(self, system: str, user: str) -> str:
        h = hashlib.sha256()
        payload = json.dumps({
            "provider": self.provider, "model": self.model,
            "max_tokens": self.max_tokens, "temperature": self.temperature,
            "system": system, "user": user,
        }, ensure_ascii=False, sort_keys=True).encode()
        h.update(payload)
        return h.hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        p = self.cache_dir / f"{key}.txt"
        if p.exists():
            return p.read_text()
        return None

    def _cache_put(self, key: str, text: str) -> None:
        p = self.cache_dir / f"{key}.txt"
        p.write_text(text)


class QuotaExhausted(RuntimeError):
    """Raised when every Gemini key has hit its daily quota."""
