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

from src.core.llm_manager.types import get_real_api_key

from .base_cli_agent import BaseCLIAgent, CLIAgentConfig, CLIExecutionResult

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
GOOGLE_GENAI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_FREE_OPENAI_URL = "https://text.pollinations.ai/openai"
DEFAULT_OLLAMA_OPENAI_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
# OpenRouter :free variants only -- a paid model id here 402s on uncredited
# accounts instead of falling through. Static defaults below are backed by
# live :free catalog discovery when entries rotate.
OPENROUTER_FALLBACKS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "nvidia/nemotron-3.5-lightning:free",
    "baidu/ernie-5.5-flash-preview:free",
    "scaledown/toolcall:free",
]
_CACHED_OPENROUTER_FREE_MODELS: list[str] | None = None
GOOGLE_FALLBACK_MODEL = "gemini-3.5-flash-lite"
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
    "nvidia/nemotron-3.5-lightning": 262_144,
    "baidu/ernie-5.5-flash-preview": 131_072,
    "scaledown/toolcall": 128_000,
    "openrouter/free": 128_000,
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


def _primary_provider() -> str:
    raw = (os.getenv("SPARKLE_LLM_PRIMARY") or "").strip().lower()
    if raw in ("google", "openrouter", "nvidia", "free"):
        return raw
    if get_real_api_key("NVIDIA_API_KEY"):
        return "nvidia"
    if get_real_api_key("GOOGLE_API_KEY"):
        return "google"
    if get_real_api_key("OPENROUTER_API_KEY"):
        return "openrouter"
    return "free"


class SparkleLLMAgent(BaseCLIAgent):
    """LLM agent: SPARKLE_LLM_PRIMARY에 따라 Google, NVIDIA NIM, OpenRouter 및 무키 free 폴백 호출."""

    def __init__(self, model_path: str | None = None):
        raw = model_path or os.getenv("SPARKLE_LLM_MODEL_PATH") or DEFAULT_MODEL
        if "/" not in raw:
            raw = f"moonshotai/{raw}"
        self._model = raw
        self._api_key = get_real_api_key("OPENROUTER_API_KEY")
        self._google_key = get_real_api_key("GOOGLE_API_KEY")
        self._nvidia_key = get_real_api_key("NVIDIA_API_KEY")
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
        """SPARKLE_LLM_PRIMARY에 따라 Google, NVIDIA, OpenRouter 및 무키 free 폴백 호출."""
        if self._primary == "free":
            return await self._call_free_fallback(user_msg, system_msg, max_tokens)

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
                if os.getenv("SPARKLE_FREE_FALLBACK_ON_ERROR", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                ):
                    try:
                        return await self._call_free_fallback(user_msg, system_msg, max_tokens)
                    except Exception as fe:
                        tried.append(f"free: {_describe_exc(fe)}")
                raise RuntimeError("; ".join(tried)) from e
        if self._nvidia_key:
            return await self._call_nvidia_nim(user_msg, system_msg, max_tokens)
        if self._google_key:
            return await self._call_google_genai(user_msg, system_msg, max_tokens)
        return await self._call_free_fallback(user_msg, system_msg, max_tokens)

    async def _discover_openrouter_free_models(self) -> list[str]:
        """Fetch active :free model IDs from OpenRouter's public catalog when static IDs rotate."""
        global _CACHED_OPENROUTER_FREE_MODELS
        if _CACHED_OPENROUTER_FREE_MODELS is not None:
            return list(_CACHED_OPENROUTER_FREE_MODELS)

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    OPENROUTER_MODELS_URL,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    if resp.status != 200:
                        return []
                    body = await resp.json()
        except Exception as exc:
            logger.debug("OpenRouter live :free discovery skipped: %s", exc)
            return []

        discovered: list[str] = []
        for entry in body.get("data", []) if isinstance(body, dict) else []:
            model_id = str(entry.get("id") or "")
            if not model_id.endswith(":free"):
                continue
            if int(entry.get("context_length") or 0) < 32_768:
                continue
            pricing = entry.get("pricing") or {}
            try:
                if float(pricing.get("prompt") or 0) == 0 and float(pricing.get("completion") or 0) == 0:
                    discovered.append(model_id)
            except (TypeError, ValueError):
                continue

        _CACHED_OPENROUTER_FREE_MODELS = discovered[:8]
        return list(_CACHED_OPENROUTER_FREE_MODELS)

    async def _call_openrouter_chain(self, user_msg: str, system_msg: str, max_tokens: int) -> str:
        """OpenRouter 모델 순서대로 시도 후 404/한도 시 동적 :free 후보까지 탐색."""
        models_to_try = [self._model] + [m for m in OPENROUTER_FALLBACKS if m != self._model]
        last_err = None
        saw_not_found = False

        for model in models_to_try:
            try:
                return await self._call_openrouter_single(model, user_msg, system_msg, max_tokens)
            except RuntimeError as e:
                last_err = e
                err_str = str(e)
                if "404" in err_str:
                    saw_not_found = True
                if (
                    any(c in err_str for c in ("402", "403", "404", "429"))
                    or "limit" in err_str.lower()
                ):
                    logger.warning(
                        "Model %s unavailable (%s), trying fallback...", model, err_str[:80]
                    )
                    continue
                raise

        extra_candidates: list[str] = []
        if saw_not_found:
            for m in await self._discover_openrouter_free_models():
                if m not in models_to_try and m not in extra_candidates:
                    extra_candidates.append(m)
        if "openrouter/free" not in models_to_try:
            extra_candidates.append("openrouter/free")

        for model in extra_candidates:
            try:
                return await self._call_openrouter_single(model, user_msg, system_msg, max_tokens)
            except RuntimeError as e:
                last_err = e
                err_str = str(e)
                if (
                    any(c in err_str for c in ("402", "403", "404", "429"))
                    or "limit" in err_str.lower()
                ):
                    continue
                raise

        raise last_err or RuntimeError("All OpenRouter models failed")

    async def _call_free_fallback(self, user_msg: str, system_msg: str, max_tokens: int) -> str:
        """API 키 없이 동작하는 무료 OpenAI-호환 엔드포인트 (및 선택적 로컬 Ollama) 호출."""
        capped_tokens = min(max_tokens, 8192)
        ollama_model = (os.getenv("SPARKLE_OLLAMA_MODEL") or "").strip()
        if ollama_model:
            ollama_url = os.getenv("SPARKLE_OLLAMA_OPENAI_URL", DEFAULT_OLLAMA_OPENAI_URL)
            try:
                text, resolved = await self._call_keyless_openai_endpoint(
                    ollama_url, ollama_model, user_msg, system_msg, capped_tokens
                )
                self._last_backend = f"free:ollama:{resolved}"
                return text
            except Exception as exc:
                logger.warning("Local Ollama fallback failed (%s), trying public free endpoint", exc)

        free_url = os.getenv("SPARKLE_FREE_OPENAI_URL", DEFAULT_FREE_OPENAI_URL)
        free_model = (os.getenv("SPARKLE_FREE_MODEL") or "openai").strip() or "openai"
        text, resolved = await self._call_keyless_openai_endpoint(
            free_url, free_model, user_msg, system_msg, capped_tokens
        )
        self._last_backend = f"free:{resolved}"
        return text

    async def _call_keyless_openai_endpoint(
        self, url: str, model: str, user_msg: str, system_msg: str, max_tokens: int
    ) -> tuple[str, str]:
        headers = {"Content-Type": "application/json"}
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
            for attempt in range(3):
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
                            f"Free endpoint {resp.status}: {raw[:200] if raw else 'empty response'}"
                        )
                    if (
                        resp.status in (402, 429)
                        and ("FREE_LIMIT" in raw or "retry after" in raw.lower())
                        and attempt < 2
                    ):
                        import asyncio
                        import re

                        m = re.search(r"retry after\s+(\d+)\s*s", raw, re.IGNORECASE)
                        wait_seconds = min(int(m.group(1)) + 2, 55) if m else 15 * (attempt + 1)
                        logger.info(
                            "Zero-key free endpoint rate-paced (attempt %d/3); waiting %ds...",
                            attempt + 1,
                            wait_seconds,
                        )
                        await asyncio.sleep(wait_seconds)
                        continue
                    if resp.status != 200:
                        err = (
                            body.get("error", {}).get("message", str(body))
                            if isinstance(body, dict)
                            else str(body)
                        )
                        raise RuntimeError(f"Free endpoint {resp.status}: {err}")
                    choices = body.get("choices", []) if isinstance(body, dict) else []
                    if not choices:
                        raise RuntimeError("Free endpoint returned no choices")
                    resolved_model = str(body.get("model") or model)
                    content = choices[0].get("message", {}).get("content", "")
                    return content, resolved_model
        raise RuntimeError("Free endpoint exhausted retries")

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

    def parse_output(self, result: CLIExecutionResult) -> Dict[str, Any]:
        return {"success": True, "text": result.output or "", "raw": result.output or ""}
