"""Regression tests for #2084 (run_research final_state) and #2086 (zero-key MultiModelOrchestrator)."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core import researcher_config
from src.core.autonomous_orchestrator import AutonomousOrchestrator
from src.core.llm_manager import MultiModelOrchestrator, TaskType
from src.core.llm_manager.types import (
    get_real_api_key,
    has_real_api_key,
    is_placeholder_api_key,
)


def test_placeholder_api_keys_are_rejected(monkeypatch):
    assert is_placeholder_api_key(None) is True
    assert is_placeholder_api_key("") is True
    assert is_placeholder_api_key("your_google_api_key_here") is True
    assert is_placeholder_api_key("your_openrouter_api_key_here") is True
    assert is_placeholder_api_key("changeme") is True
    assert is_placeholder_api_key("sk-or-v1-real-token") is False

    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")
    monkeypatch.setenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")
    assert get_real_api_key("GOOGLE_API_KEY") == ""
    assert has_real_api_key("GOOGLE_API_KEY", "OPENROUTER_API_KEY") is False


@pytest.mark.asyncio
async def test_autonomous_orchestrator_run_research_returns_state_and_rejects_none():
    orchestrator = AutonomousOrchestrator.__new__(AutonomousOrchestrator)
    orchestrator.execute = AsyncMock(return_value={"success": True, "final_report": "ok"})

    result = await orchestrator.run_research("test topic", {"depth": "quick"})
    assert result == {"success": True, "final_report": "ok"}
    orchestrator.execute.assert_awaited_once_with("test topic", {"depth": "quick"})

    orchestrator.execute = AsyncMock(return_value=None)
    with pytest.raises(RuntimeError, match="run_research returned None"):
        await orchestrator.run_research("test topic")


@pytest.mark.asyncio
async def test_multimodel_orchestrator_zero_key_selects_and_executes_free_provider(monkeypatch):
    for key in (
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "NVIDIA_API_KEY",
        "CEREBRAS_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
        "SPARKLE_OLLAMA_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    # Simulate env.example placeholder values that previously caused 400/401/ValueError
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")
    monkeypatch.setenv("OPENROUTER_API_KEY", "your_openrouter_api_key_here")

    with patch("dotenv.load_dotenv", lambda *a, **kw: None):
        researcher_config.load_config_from_env()

    orchestrator = MultiModelOrchestrator()
    assert orchestrator.provider_rotation_order == ["free"]
    assert "free/openai" in orchestrator.models

    selected = orchestrator.select_model(TaskType.GENERATION)
    assert selected == "free/openai"
    assert orchestrator.select_model(TaskType.CREATIVE) == "free/openai"

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "model": "gpt-6-luna-classic",
        "choices": [{"message": {"role": "assistant", "content": "zero-key response"}}],
        "usage": {"total_tokens": 12},
    }

    with patch("src.core.llm_manager.providers.requests.post", return_value=fake_resp) as mock_post:
        model_result = await orchestrator.execute_with_model(
            prompt="Say hello",
            task_type=TaskType.GENERATION,
            use_cascade=False,
        )

    assert model_result.content == "zero-key response"
    assert model_result.model_used == "free/openai"
    assert model_result.cost == 0.0
    assert model_result.metadata["provider"] == "free"
    mock_post.assert_called_once()


@pytest.mark.asyncio
async def test_free_provider_paces_and_retries_on_anonymous_rate_window(monkeypatch):
    for key in (
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "NVIDIA_API_KEY",
        "CEREBRAS_API_KEY",
        "LLM_PROVIDER",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)

    with patch("dotenv.load_dotenv", lambda *a, **kw: None):
        researcher_config.load_config_from_env()

    orchestrator = MultiModelOrchestrator()

    throttled = MagicMock()
    throttled.status_code = 402
    throttled.text = '{"status":402,"error":{"code":"FREE_LIMIT","message":"Retry after 1s"}}'

    ok = MagicMock()
    ok.status_code = 200
    ok.json.return_value = {
        "model": "gpt-6-luna-classic",
        "choices": [{"message": {"role": "assistant", "content": "paced ok"}}],
        "usage": {"total_tokens": 8},
    }

    sleep_mock = AsyncMock()
    with (
        patch("src.core.llm_manager.providers.requests.post", side_effect=[throttled, ok]),
        patch("src.core.llm_manager.providers.asyncio.sleep", sleep_mock),
    ):
        res = await orchestrator.execute_with_model(
            prompt="Second turn",
            task_type=TaskType.GENERATION,
            use_cascade=False,
        )

    assert res.content == "paced ok"
    sleep_mock.assert_awaited_once_with(3)

