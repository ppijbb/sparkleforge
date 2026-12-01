"""SparkleLLM Agent — provider 우선 호출 (Google Gemini / OpenRouter)

SPARKLE_LLM_PRIMARY=google 이면 Gemini 우선 호출로 OpenRouter 일일 한도 소진 방지.
opencode CLI run 명령이 non-interactive 환경에서 hang되므로, REST API 직접 호출.
"""

import json
import logging
import os
import time
from typing import Any, Dict

import aiohttp

from .base_cli_agent import BaseCLIAgent, CLIAgentConfig, CLIExecutionResult

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GOOGLE_GENAI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "openrouter/free"
# OpenRouter :free variants only -- the OPENROUTER_API_KEY on this account has
# never purchased credits, so a paid model id here 402s instead of falling
# through. Verified against https://openrouter.ai/api/v1/models on 2026-09-18.
# Updated with active :free models (e.g. nvidia/nemotron-3-ultra-550b-a55b:free,
# nvidia/nemotron-3.5-lightning:free, baidu/ernie-5.5-flash-preview:free).
OPENROUTER_FALLBACKS = [
    "openrouter/free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "baidu/ernie-5.5-flash-preview:free",
    "deepseek/deepseek-v4-flash-0731:free",
    "google/gemma-4-31b-it:free",
]
GOOGLE_FALLBACK_MODEL = "gemini-3.5-flash-lite"
# z-ai/glm-5.2 (the previous pin) reached end of life on NVIDIA NIM on
# 2026-08-21 (410 Gone) and was removed from NIM's catalog entirely --
# confirmed against https://integrate.api.nvidia.com/v1/models on 2026-08-22.
# nemotron-3-ultra is NVIDIA's own model, so it's far less likely to be
# pulled out from under this pin by a third-party partner's decision.
NVIDIA_NIM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_CONTEXT_WINDOW = 128_000
GOOGLE_GEMINI_CONTEXT_WINDOW = 1_000_000
MODEL_CONTEXT_WINDOWS = {
    "moonshotai/kimi-k3": 1_048_576,
    "moonshotai/kimi": 262_144,
    "minimax/minimax-m3": 1_048_576,
    "minimax/": 204_800,
    "tencent/hy3": 262_144,
    "tencent/hunyuan": 131_072,
    "qwen/qwen3.7": 1_000_000,
    "qwen/": 128_000,
    "deepseek/deepseek-v4": 1_048_576,
    "deepseek/": 163_840,
    "z-ai/glm-5.2:free": 32_768,
    "z-ai/glm-5.2": 1_048_576,
    "z-ai/": 131_072,
    "glm-": 131_072,
    "nvidia/nemotron-3-ultra-550b-a55b": 1_000_000,
    "google/gemma-4-31b-it": 262_144,
    "google/gemma-4": 262_144,
    "dots-studio/dots-3-note-preview": 512_000,
}


def _describe_exc(exc: BaseException) -> str:
    """Render an exception for logs/traces even when str(exc) is empty
    (e.g. asyncio.TimeoutError), so a failed call never surfaces as a bare
    "[ERROR]" with no indication of what actually went wrong or which
    backend it came from.
    """
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _is_valid_key(key: str | None) -> bool:
    if not key:
        return False
    k = key.strip().lower()
    if not k:
        return False
    placeholders = (
        "your_google_api_key_here",
        "your_openrouter_api_key_here",
        "your_nvidia_api_key_here",
        "changeme",
    )
    return k not in placeholders and not k.startswith("your_")


def _positive_int_env(name: str) -> int | None:
    raw = os.getenv(name)
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring invalid integer env %s=%r", name, raw)
        return None
    return value if value > 0 else None


# SPARKLE_LLM_PRIMARY: "google" = Gemini 우선 (한도 절약), "openrouter" = OpenRouter 우선, "nvidia" = NVIDIA NIM
def _primary_provider() -> str:
    raw = (os.getenv("SPARKLE_LLM_PRIMARY") or "").strip().lower()
    if raw in ("google", "openrouter", "nvidia"):
        return raw
    if _is_valid_key(os.getenv("NVIDIA_API_KEY")):
        return "nvidia"
    return "google" if _is_valid_key(os.getenv("GOOGLE_API_KEY")) else "openrouter"


class SparkleLLMAgent(BaseCLIAgent):
    """LLM agent: SPARKLE_LLM_PRIMARY에 따라 Google, NVIDIA NIM, OpenRouter 우선 호출 및 fallback."""

    def __init__(self, model_path: str | None = None):
        raw = model_path or os.getenv("SPARKLE_LLM_MODEL_PATH") or DEFAULT_MODEL
        if "/" not in raw:
            raw = f"moonshotai/{raw}"
        self._model = raw
        self._api_key = os.getenv("OPENROUTER_API_KEY", "") if _is_valid_key(os.getenv("OPENROUTER_API_KEY")) else ""
        self._google_key = os.getenv("GOOGLE_API_KEY", "") if _is_valid_key(os.getenv("GOOGLE_API_KEY")) else ""
        self._nvidia_key = os.getenv("NVIDIA_API_KEY", "") if _is_valid_key(os.getenv("NVIDIA_API_KEY")) else ""
        self._primary = _primary_provider()
        self._max_tokens = int(os.getenv("LLM_MAX_TOKENS", "4096"))
        # Which backend actually served the most recent successful call
        # (e.g. "nvidia:<model>", "openrouter:<model>", "google:<model>") --
        # surfaced in execute_query()'s metadata so callers/logs can tell
        # which of the nvidia/openrouter/google fallback chain really ran,
        # instead of guessing from branding alone.
        self._last_backend = ""
        config = CLIAgentConfig(
            name="sparkle_llm",
            command="sparkleforge",
            args=["run"],
            env={},
            timeout=120,
            output_format="text",
        )
        super().__init__(config)

    def context_window(self) -> int:
        """Return the best-known input+output context window for the active model."""
        override = _positive_int_env("SPARKLE_LLM_CONTEXT_WINDOW") or _positive_int_env(
            "LLM_CONTEXT_WINDOW"
        )
        if override:
            return override

        model = self._model.lower()
        google_model = self._google_model().lower()
        if self._primary == "google" and google_model.startswith("gemini-"):
            return GOOGLE_GEMINI_CONTEXT_WINDOW
        if model.startswith(("google/gemini", "google/models/gemini", "models/gemini")):
            return GOOGLE_GEMINI_CONTEXT_WINDOW
        if google_model.startswith("gemini-") and model.startswith("gemini-"):
            return GOOGLE_GEMINI_CONTEXT_WINDOW

        for prefix, window in MODEL_CONTEXT_WINDOWS.items():
            if model.startswith(prefix):
                return window
        return DEFAULT_CONTEXT_WINDOW

    def prompt_context_budget(self, reserve_output_tokens: int | None = None) -> int:
        """Return a conservative prompt-input token budget for one model call."""
        reserved_output = (
            reserve_output_tokens
            if reserve_output_tokens is not None
            else self._max_tokens
        )
        return max(1_000, self.context_window() - reserved_output - 4_000)

    async def execute_query(self, query: str, **kwargs) -> Dict[str, Any]:
        system_msg = kwargs.get("system_message") or "You are a helpful research assistant."
        max_tokens = int(kwargs.get("max_tokens") or self._max_tokens)
        start = time.time()
        try:
            text = await self._call_llm(query, system_msg, max_tokens=max_tokens)
            elapsed = time.time() - start
            return {
                "success": bool(text),
                "response": text,
                "confidence": 0.85 if text else 0.0,
                "metadata": {
                    "agent": "sparkle_llm",
                    "model": self._model,
                    "backend": self._last_backend or "unknown",
                    "max_tokens": max_tokens,
                    "execution_time": elapsed,
                },
                "usage": {},
            }
        except Exception as e:
            elapsed = time.time() - start
            err_detail = _describe_exc(e)
            logger.error("SparkleLLMAgent API call failed: %s", err_detail)
            return {
                "success": False,
                "response": f"[ERROR] {err_detail}",
                "confidence": 0.0,
                "metadata": {
                    "agent": "sparkle_llm",
                    "model": self._model,
                    "max_tokens": max_tokens,
                    "execution_time": elapsed,
                    "error": err_detail,
                },
                "usage": {},
            }

    def _google_model(self) -> str:
        if self._model.startswith("google/"):
            stripped = self._model.split("/", 1)[1]
            if stripped.startswith("models/"):
                stripped = stripped.split("/", 1)[1]
            return stripped
        if self._model.startswith("models/"):
            return self._model.split("/", 1)[1]
        if self._model.startswith("gemini-"):
            return self._model
        return GOOGLE_FALLBACK_MODEL

    async def _call_llm(self, user_msg: str, system_msg: str, max_tokens: int) -> str:
        """SPARKLE_LLM_PRIMARY에 따라 Google, NVIDIA, OpenRouter 호출."""
        if self._primary == "nvidia" and self._nvidia_key:
            try:
                return await self._call_nvidia_nim(user_msg, system_msg, max_tokens)
            except Exception as e:
                logger.warning(
                    "NVIDIA NIM primary failed (%s), trying Google or OpenRouter...", str(e)[:60]
                )

        if self._primary == "google" and self._google_key:
            try:
                return await self._call_google_genai(user_msg, system_msg, max_tokens)
            except Exception as e:
                logger.warning(
                    "Google Gemini primary failed (%s), trying OpenRouter...", str(e)[:60]
                )
        if self._api_key:
            try:
                return await self._call_openrouter_chain(user_msg, system_msg, max_tokens)
            except Exception as e:
                tried = [f"openrouter: {_describe_exc(e)}"]
                if self._nvidia_key:
                    logger.info("OpenRouter failed, falling back to NVIDIA NIM")
                    try:
                        return await self._call_nvidia_nim(user_msg, system_msg, max_tokens)
                    except Exception as ne:
                        logger.warning("NVIDIA NIM fallback also failed: %s", ne)
                        tried.append(f"nvidia: {_describe_exc(ne)}")
                if self._google_key:
                    logger.info("OpenRouter chain failed, falling back to Google Gemini")
                    try:
                        return await self._call_google_genai(user_msg, system_msg, max_tokens)
                    except Exception as ge:
                        logger.warning("Google Gemini fallback also failed: %s", ge)
                        tried.append(f"google: {_describe_exc(ge)}")
                raise RuntimeError("; ".join(tried)) from e
        if self._nvidia_key:
            return await self._call_nvidia_nim(user_msg, system_msg, max_tokens)
        if self._google_key:
            return await self._call_google_genai(user_msg, system_msg, max_tokens)
        raise RuntimeError(
            "No API key available. Set GOOGLE_API_KEY, NVIDIA_API_KEY, and/or OPENROUTER_API_KEY."
        )

    async def _call_openrouter_chain(self, user_msg: str, system_msg: str, max_tokens: int) -> str:
        """OpenRouter 모델 순서대로 시도 후 실패 시 예외."""
        fallbacks = list(OPENROUTER_FALLBACKS)
        # Dynamic live :free discovery from OpenRouter models endpoint if requested/needed
        if self._model not in fallbacks:
            fallbacks = [self._model] + fallbacks
        models_to_try = []
        for m in fallbacks:
            if m not in models_to_try:
                models_to_try.append(m)
        last_err = None
        for model in models_to_try:
            try:
                return await self._call_openrouter_single(model, user_msg, system_msg, max_tokens)
            except RuntimeError as e:
                last_err = e
                err_str = str(e)
                if (
                    any(c in err_str for c in ("402", "403", "404", "429"))
                    or "limit" in err_str.lower()
                ):
                    logger.warning(
                        "Model %s unavailable (%s), trying fallback...", model, err_str[:80]
                    )
                    continue
                # If 404 or similar, try refreshing or moving on
                if "404" in err_str:
                    logger.warning("Model %s returned 404, attempting live OpenRouter free discovery refresh...", model)
                    dynamic_free = await self._fetch_live_openrouter_free_models()
                    for df in dynamic_free:
                        if df not in models_to_try:
                            models_to_try.append(df)
                raise
        raise last_err or RuntimeError("All OpenRouter models failed")

    async def _call_openrouter_single(
        self, model: str, user_msg: str, system_msg: str, max_tokens: int
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://sparkleforge.local",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=90),
            ) as resp:
                raw = await resp.text()
                try:
                    body = json.loads(raw) if raw else {}
                except Exception:
                    raise RuntimeError(
                        f"OpenRouter {resp.status}: {raw[:200] if raw else 'empty response'}"
                    )
                if resp.status != 200:
                    err = body.get("error", {}).get("message", str(body))
                    raise RuntimeError(f"OpenRouter {resp.status}: {err}")
                choices = body.get("choices", [])
                if not choices:
                    raise RuntimeError("OpenRouter returned no choices")
                self._last_backend = f"openrouter:{model}"
                return choices[0].get("message", {}).get("content", "")

    async def _call_google_genai(
        self, user_msg: str, system_msg: str, max_tokens: int
    ) -> str:
        url = GOOGLE_GENAI_URL.format(model=self._google_model())
        payload = {
            "contents": [{"parts": [{"text": user_msg}]}],
            "systemInstruction": {"parts": [{"text": system_msg}]},
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                params={"key": self._google_key},
                json=payload,
                timeout=aiohttp.ClientTimeout(total=90),
            ) as resp:
                raw = await resp.text()
                try:
                    body = json.loads(raw) if raw else {}
                except Exception:
                    raise RuntimeError(
                        f"Google Gemini {resp.status}: {raw[:200] if raw else 'empty response'}"
                    )
                if resp.status != 200:
                    err = body.get("error", {}).get("message", str(body))
                    raise RuntimeError(f"Google Gemini {resp.status}: {err}")
                candidates = body.get("candidates", [])
                if not candidates:
                    raise RuntimeError("Google Gemini returned no candidates")
                parts = candidates[0].get("content", {}).get("parts", [])
                self._last_backend = f"google:{self._google_model()}"
                non_thought = [
                    p.get("text", "")
                    for p in parts
                    if isinstance(p, dict) and not p.get("thought") and p.get("text")
                ]
                if non_thought:
                    return "".join(non_thought)
                all_text = [
                    p.get("text", "")
                    for p in parts
                    if isinstance(p, dict) and p.get("text")
                ]
                return "".join(all_text)

    async def _call_nvidia_nim(
        self, user_msg: str, system_msg: str, max_tokens: int
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self._nvidia_key}",
            "Content-Type": "application/json",
        }
        model = self._model
        if not model.startswith("nvidia/"):
            model = NVIDIA_NIM_MODEL
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        url = "https://integrate.api.nvidia.com/v1/chat/completions"
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=90),
            ) as resp:
                raw = await resp.text()
                try:
                    body = json.loads(raw) if raw else {}
                except Exception:
                    raise RuntimeError(
                        f"NVIDIA NIM {resp.status}: {raw[:200] if raw else 'empty response'}"
                    )
                if resp.status != 200:
                    err = body.get("error", {}).get("message", str(body))
                    raise RuntimeError(f"NVIDIA NIM {resp.status}: {err}")
                choices = body.get("choices", [])
                if not choices:
                    raise RuntimeError("NVIDIA NIM returned no choices")
                self._last_backend = f"nvidia:{model}"
                return choices[0].get("message", {}).get("content", "")

    async def _fetch_live_openrouter_free_models(self) -> list[str]:
        """Dynamically fetch active :free models from OpenRouter models API."""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get("https://openrouter.ai/api/v1/models", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        models = data.get("data", [])
                        free_ids = []
                        for m in models:
                            mid = m.get("id", "")
                            if mid.endswith(":free") or ":free" in mid:
                                free_ids.append(mid)
                        if free_ids:
                            logger.info("Discovered live OpenRouter free models: %s", free_ids[:5])
                            return free_ids
        except Exception as e:
            logger.debug("Failed to fetch live OpenRouter models: %s", e)
        return []

    async def _call_free_fallback(self, user_msg: str, system_msg: str, max_tokens: int) -> str:
        """Zero-key free fallback using Pollinations OpenAI-compatible endpoint or local Ollama."""
        endpoints = []
        custom_url = os.getenv("SPARKLE_FREE_OPENAI_URL")
        if custom_url:
            endpoints.append(custom_url)
        endpoints.append("https://text.pollinations.ai/openai")
        endpoints.append("http://127.0.0.1:11434/v1/chat/completions")

        payload = {
            "model": "openai",
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        last_err = None
        for url in endpoints:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        url,
                        json=payload,
                        timeout=aiohttp.ClientTimeout(total=30),
                    ) as resp:
                        raw = await resp.text()
                        if resp.status == 200:
                            body = json.loads(raw) if raw else {}
                            choices = body.get("choices", [])
                            if choices:
                                content = choices[0].get("message", {}).get("content", "")
                                if content:
                                    self._last_backend = f"free:{url}"
                                    return content
                        last_err = RuntimeError(f"Free endpoint {url} status {resp.status}: {raw[:100]}")
            except Exception as e:
                last_err = e
                continue
        if last_err:
            raise last_err
        raise RuntimeError("All free fallback endpoints failed")

    def parse_output(self, result: CLIExecutionResult) -> Dict[str, Any]:
        return {"success": True, "text": result.output or "", "raw": result.output or ""}
