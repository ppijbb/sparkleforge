"""Shared type/config/result dataclasses for the LLM manager package.

Split out of the former monolithic llm_manager.py (issue #582, mirroring the
Sigma-1 split of mcp_integration.py). Kept deliberately tiny and dependency-free
since TaskType/execute_llm_task are imported by ~30 files across the repo --
importing TaskType should not pull in the whole provider/orchestrator stack.
"""

import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

_PLACEHOLDER_KEY_VALUES = frozenset(
    {
        "changeme",
        "replace_me",
        "replaceme",
        "your_api_key",
        "your_key_here",
        "none",
        "null",
        "todo",
        "xxx",
    }
)


def is_placeholder_api_key(value: str | None) -> bool:
    """Return True when value is empty or an unedited template placeholder."""
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_KEY_VALUES:
        return True
    if lowered.startswith("your_") and lowered.endswith("_here"):
        return True
    if lowered.startswith("<") and lowered.endswith(">"):
        return True
    return False


def get_real_api_key(env_name: str) -> str:
    """Return stripped API key from environment, or '' if unset/placeholder."""
    raw = os.getenv(env_name, "")
    return "" if is_placeholder_api_key(raw) else raw.strip()


def has_real_api_key(*env_names: str) -> bool:
    """Return True if at least one named env var holds a non-placeholder key."""
    return any(bool(get_real_api_key(name)) for name in env_names)


# 기본 모델 정책: 개발 및 기본 런타임에서는 반드시 저비용(low-cost) 모델
# (예: gemini-3.1-flash-lite-preview, gemini-3.5-flash-lite, gpt-5-nano, $0 :free 티어)이
# default로 지정되어야 합니다. 고비용 Pro/Opus/Sonnet/Sol/Max 계열은 명시적 옵트인 없이는 기본 선택 금지.
LOW_COST_MAX_PER_TOKEN: float = 0.0002

_HIGH_COST_SUBSTRINGS: tuple[str, ...] = (
    "claude-opus",
    "claude-3-opus",
    "claude-3.5-opus",
    "claude-4-opus",
    "claude-sonnet",
    "claude-3-sonnet",
    "claude-3.5-sonnet",
    "claude-3.7-sonnet",
    "claude-4-sonnet",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gemini-4-",
    "mistral-large",
    "o1-preview",
    "o1-pro",
    "o3-pro",
)


def allow_high_cost_models() -> bool:
    """Return True only when high-cost models are explicitly unlocked via env."""
    return os.getenv("SPARKLE_ALLOW_HIGH_COST_MODELS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def is_high_cost_model_id(model_id: str | None, cost_per_token: float | None = None) -> bool:
    """Return True if ``model_id`` or ``cost_per_token`` belongs to a high-cost tier.

    Zero-cost ``:free`` models and low-cost lite/nano/mini variants return False.
    """
    if not model_id:
        return False
    lowered = model_id.strip().lower()
    if lowered.endswith(":free") or lowered.startswith("free/"):
        return False
    if cost_per_token is not None and cost_per_token > LOW_COST_MAX_PER_TOKEN:
        return True
    if "gpt-4" in lowered and "gpt-4o-mini" not in lowered and "gpt-4.1-mini" not in lowered and "gpt-4.1-nano" not in lowered:
        return True
    if any(token in lowered for token in _HIGH_COST_SUBSTRINGS):
        return True
    bare = lowered.split(":", 1)[0]
    if bare.endswith("-pro") or "-pro-" in bare or bare.endswith("-max") or "-max-" in bare:
        return True
    return False


class TaskType(Enum):
    """작업 유형."""

    PLANNING = "planning"
    DEEP_REASONING = "deep_reasoning"
    VERIFICATION = "verification"
    GENERATION = "generation"
    COMPRESSION = "compression"
    RESEARCH = "research"
    ANALYSIS = "analysis"
    SYNTHESIS = "synthesis"
    CREATIVE = "creative"
    MEMORY_EXTRACTION = "memory_extraction"  # 메모리 추출 (백서 요구사항)
    MEMORY_CONSOLIDATION = "memory_consolidation"  # 메모리 통합 (백서 요구사항)


class Provider(Enum):
    """LLM 제공자."""

    GOOGLE = "google"
    OPENROUTER = "openrouter"
    GROQ = "groq"
    OPENAI = "openai"
    LOCAL = "local"
    NVIDIA = "nvidia"
    FREE = "free"


@dataclass
class ModelConfig:
    """모델 설정."""

    name: str
    provider: str
    model_id: str
    temperature: float
    max_tokens: int
    cost_per_token: float
    speed_rating: float  # 1-10, 높을수록 빠름
    quality_rating: float  # 1-10, 높을수록 품질 좋음
    capabilities: List[TaskType]
    # Provider-side tokens-per-minute (or context window) cap, when known.
    # None = unknown/unbounded -- the cascade won't skip the model on size
    # grounds. Set this for models with a known small org-level TPM limit
    # (e.g. a free tier) so the cascade can skip them for oversized requests
    # instead of hitting a deterministic 413 (#1339).
    context_limit_tokens: int | None = None
    # Wall-clock timestamp (seconds since epoch) at which the learned
    # ``context_limit_tokens`` was last observed from a provider 413 response.
    # Used to re-validate the learned limit after a configurable interval so a
    # transient TPM throttle cannot permanently shrink the model pool (#1349).
    context_limit_learned_at: float | None = None

@dataclass
class ModelResult:
    """모델 실행 결과."""

    content: str
    model_used: str
    execution_time: float
    confidence: float
    cost: float
    metadata: Dict[str, Any] = field(default_factory=dict)


