"""Policy regression guard: low-cost models MUST always be designated as defaults.

Ensures neither human commits nor auto-fix PRs (e.g. c84f235) can re-introduce
high-cost Pro / Sonnet / Opus / Sol / Max models as default runtime selections
when ``SPARKLE_ALLOW_HIGH_COST_MODELS`` is unset (#2186).
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from src.core.cli_agents import computer_use_agent
from src.core.config import (
    ALLOWED_MINI_MODELS,
    DEFAULT_CHAIRMAN_MODEL,
    DEFAULT_COUNCIL_MODELS,
)
from src.core.llm_manager.model_registry import ModelRegistryMixin
from src.core.llm_manager.performance_tracker import ModelPerformanceTracker
from src.core.llm_manager.routing import RoutingMixin
from src.core.llm_manager.types import TaskType, is_high_cost_model_id
from src.core.mcp_integration.client import OpenRouterClient
from src.core.researcher_config import CouncilConfig


@pytest.fixture(autouse=True)
def _default_low_cost_mode(monkeypatch):
    monkeypatch.delenv("SPARKLE_ALLOW_HIGH_COST_MODELS", raising=False)
    monkeypatch.delenv("COMPUTER_USE_MODEL", raising=False)


class _DummyOrchestrator(ModelRegistryMixin, RoutingMixin):
    def __init__(self, provider_order: list[str]):
        self.models = {}
        self.provider_rotation_order = provider_order
        self.provider_rate_limited = {}
        self.provider_usage_count = {p: 0 for p in provider_order}
        self.performance_tracker = ModelPerformanceTracker()
        self.llm_config = SimpleNamespace(
            budget_limit=10.0,
            primary_model="non-existent-placeholder",
            planning_model="non-existent-placeholder",
            reasoning_model="non-existent-placeholder",
            verification_model="non-existent-placeholder",
            generation_model="non-existent-placeholder",
            compression_model="non-existent-placeholder",
        )


@pytest.mark.parametrize(
    "high_cost_id",
    [
        "gemini-3.8-pro",
        "gemini-2.5-pro",
        "google/gemini-3.1-pro-preview",
        "google/gemini-4-carbon",
        "anthropic/claude-3.5-sonnet",
        "claude-sonnet-4-5",
        "claude-opus-4",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-6-sol",
        "gpt-6.1-sol",
        "qwen/qwen4-max",
        "mistralai/mistral-large-4-1t-a52b",
        "o3-pro",
    ],
)
def test_classifier_flags_high_cost_models(high_cost_id: str):
    assert is_high_cost_model_id(high_cost_id) is True


@pytest.mark.parametrize(
    "low_cost_id",
    [
        "gemini-3.1-flash-lite-preview",
        "gemini-3.5-flash-lite",
        "google/gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gpt-5-nano",
        "openai/gpt-5-nano",
        "gpt-5-mini",
        "gpt-6-luna",
        "gpt-4o-mini",
        "anthropic/claude-haiku-4.5",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "free/openai",
    ],
)
def test_classifier_allows_low_cost_and_free_models(low_cost_id: str):
    assert is_high_cost_model_id(low_cost_id) is False


def test_google_registry_excludes_pro_models_by_default():
    orch = _DummyOrchestrator(["google"])
    orch._load_google_models()

    assert "gemini-pro" not in orch.models
    assert "gemini-flash-lite" in orch.models
    assert "gemini-3.1-flash-lite-preview" in orch.models
    for name, cfg in orch.models.items():
        assert not is_high_cost_model_id(cfg.model_id, cfg.cost_per_token), f"High-cost Google default: {name}"

    for task_type in TaskType:
        chosen = orch.select_model(task_type)
        cfg = orch.models[chosen]
        assert not is_high_cost_model_id(cfg.model_id, cfg.cost_per_token)


def test_openai_routing_never_selects_high_cost_sol_by_default():
    orch = _DummyOrchestrator(["openai"])
    orch._load_openai_models()

    for task_type in TaskType:
        chosen = orch.select_model(task_type)
        cfg = orch.models[chosen]
        assert chosen in ("gpt-5-nano", "gpt-6-luna", "gpt-5-mini", "gpt-4o-mini")
        assert not is_high_cost_model_id(cfg.model_id, cfg.cost_per_token)


def test_default_arguments_and_configs_are_strictly_low_cost():
    # OpenRouterClient.generate_response default model parameter
    sig = inspect.signature(OpenRouterClient.generate_response)
    default_client_model = sig.parameters["model"].default
    assert not is_high_cost_model_id(default_client_model)

    # ComputerUseAgent default model constant & __init__ default
    assert not is_high_cost_model_id(computer_use_agent.DEFAULT_MODEL)
    init_default = inspect.signature(computer_use_agent.ComputerUseAgent.__init__).parameters["model"].default
    assert not is_high_cost_model_id(init_default)

    # Config & CouncilConfig defaults
    assert "gpt-5-nano" in ALLOWED_MINI_MODELS
    assert "gemini-3.1-flash-lite-preview" in ALLOWED_MINI_MODELS
    assert not is_high_cost_model_id(DEFAULT_CHAIRMAN_MODEL)
    for m in DEFAULT_COUNCIL_MODELS:
        assert not is_high_cost_model_id(m)

    council = CouncilConfig()
    assert not is_high_cost_model_id(council.chairman_model)
    for m in council.council_models:
        assert not is_high_cost_model_id(m)


@pytest.mark.parametrize(
    "bad_model",
    [
        "google/gemini-3.8-pro",
        "anthropic/claude-3.5-sonnet",
        "claude-opus-4",
        "openai/gpt-6-sol",
        "qwen/qwen4-max",
        "openai/gpt-4",
    ],
)
def test_council_config_rejects_high_cost_models_by_default(bad_model: str):
    with pytest.raises(ValueError, match="High-cost"):
        CouncilConfig(council_models=[bad_model])
    with pytest.raises(ValueError, match="High-cost"):
        CouncilConfig(chairman_model=bad_model)
