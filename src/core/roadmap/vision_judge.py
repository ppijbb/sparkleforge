"""OpenRouter vision call for the CLI UX self-audit.

`sparkleforge run`'s pipeline (used by the daily-roadmap prompt) is text-only
stdin/stdout, so it can't carry the rendered screenshots this audit needs --
this calls OpenRouter directly instead, mirroring the auth/endpoint pattern
already used in src/core/llm_manager/providers.py._execute_openrouter_model.
"""

from __future__ import annotations

import os
import re
import time

import requests

from src.core.llm_manager.types import get_real_api_key


def _extract_choice_text(data: object) -> str:
    """Extract non-empty assistant text from an OpenAI-compatible chat response.

    Reasoning models (such as ``nemotron-*-reasoning:free``) frequently return
    ``{"message": {"content": null, "reasoning": "..."}}`` when output tokens are
    spent on chain-of-thought. Returning ``None`` directly caused an uncaught
    ``AttributeError`` in ``cli-ux-audit-run`` and skipped Gemini/free fallbacks.
    """
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        joined = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        if joined.strip():
            return joined
    for key in ("reasoning", "reasoning_content"):
        reasoning = message.get(key)
        if isinstance(reasoning, str) and "NO_ACTIONABLE_CLI_UX_ISSUES" in reasoning:
            tail = reasoning.strip().splitlines()[-1].strip()
            if tail == "NO_ACTIONABLE_CLI_UX_ISSUES":
                return "NO_ACTIONABLE_CLI_UX_ISSUES"
    return ""

# :free -- the previous default (google/gemini-2.5-flash) is a paid model this
# project's free-tier OpenRouter key can't pay for (see issue #1761); this one
# is NVIDIA + nano-sized + $0 on OpenRouter, in line with the project's own
# lite-model bet rather than reaching for a bigger paid model.
DEFAULT_VISION_MODEL = os.getenv(
    "CLI_UX_AUDIT_VISION_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
)
DEFAULT_GEMINI_VISION_MODEL = os.getenv(
    "CLI_UX_AUDIT_GEMINI_MODEL", "gemini-3.1-flash-lite-preview"
)
DEFAULT_FREE_OPENAI_URL = "https://text.pollinations.ai/openai"


def _call_gemini_vision(prompt_text: str, image_data_urls: list[str], google_key: str, timeout: int) -> str:
    parts: list[dict] = [{"text": prompt_text}]
    for data_url in image_data_urls:
        if data_url.startswith("data:") and ";base64," in data_url:
            header, b64 = data_url.split(";base64,", 1)
            mime = header[len("data:") :] or "image/png"
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{DEFAULT_GEMINI_VISION_MODEL}:generateContent"
    resp = requests.post(
        url,
        params={"key": google_key},
        json={
            "contents": [{"parts": parts}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 4096},
        },
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini vision {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini vision returned no candidates")
    out_parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(
        p.get("text", "") for p in out_parts if isinstance(p, dict) and not p.get("thought")
    )
    if not text:
        text = "".join(p.get("text", "") for p in out_parts if isinstance(p, dict))
    if not text:
        raise RuntimeError("Gemini vision returned empty text")
    return text


def _call_free_vision_fallback(prompt_text: str, image_data_urls: list[str], timeout: int) -> str:
    endpoint = os.getenv("SPARKLE_FREE_OPENAI_URL", DEFAULT_FREE_OPENAI_URL)
    content: list[dict] = [{"type": "text", "text": prompt_text}]
    for url in image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    payload = {
        "model": os.getenv("SPARKLE_FREE_MODEL", "openai"),
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 4096,
    }
    resp = requests.post(endpoint, json=payload, timeout=timeout)
    if resp.status_code in (402, 429):
        match = re.search(r"Retry after\s+(\d+)\s*s", resp.text or "", re.IGNORECASE)
        wait_s = min(int(match.group(1)) + 1, 60) if match else 5
        time.sleep(wait_s)
        resp = requests.post(endpoint, json=payload, timeout=timeout)
    if resp.status_code == 400:
        # Fallback to text-only prompt (which already embeds the full PTY transcripts)
        resp = requests.post(
            endpoint,
            json={
                "model": os.getenv("SPARKLE_FREE_MODEL", "openai"),
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": 4096,
            },
            timeout=timeout,
        )
    if resp.status_code != 200:
        raise RuntimeError(f"Free vision fallback {resp.status_code}: {resp.text[:200]}")
    text = _extract_choice_text(resp.json())
    if not text:
        raise RuntimeError("Free vision fallback returned empty content")
    return text


def call_vision_judge(
    prompt_text: str,
    image_data_urls: list[str],
    *,
    model: str = DEFAULT_VISION_MODEL,
    timeout: int = 120,
    max_retries: int = 3,
) -> str:
    api_key = get_real_api_key("OPENROUTER_API_KEY")
    google_key = get_real_api_key("GOOGLE_API_KEY") or get_real_api_key("GEMINI_API_KEY")
    free_fallback = os.getenv("SPARKLE_FREE_FALLBACK_ON_ERROR", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    if not api_key and not google_key and not free_fallback:
        raise ValueError("OPENROUTER_API_KEY not found")

    last_error: object = None
    if api_key:
        content: list[dict] = [{"type": "text", "text": prompt_text}]
        for url in image_data_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://mcp-agent.local",
            "X-Title": "SparkleForge CLI UX Audit",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4096,
        }

        for attempt in range(max_retries):
            try:
                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
            except Exception as req_err:
                last_error = f"request error: {req_err}"
            else:
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except Exception as json_err:
                        last_error = f"invalid json: {json_err}"
                    else:
                        if isinstance(data, dict) and "error" in data:
                            last_error = data["error"]
                        else:
                            text = _extract_choice_text(data)
                            if text:
                                return text
                            last_error = {"error": "empty or null message.content"}
                else:
                    last_error = {"status": response.status_code, "body": response.text[:200]}

            if attempt < max_retries - 1:
                time.sleep(2**attempt)

    if google_key:
        try:
            return _call_gemini_vision(prompt_text, image_data_urls, google_key, timeout)
        except Exception as gem_err:
            last_error = f"{last_error}; gemini: {gem_err}" if last_error else gem_err

    if free_fallback:
        try:
            return _call_free_vision_fallback(prompt_text, image_data_urls, timeout)
        except Exception as free_err:
            last_error = f"{last_error}; free: {free_err}" if last_error else free_err

    raise RuntimeError(f"OpenRouter vision judge failed after {max_retries} attempts: {last_error}")
