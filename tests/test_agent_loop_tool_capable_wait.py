"""Regression tests for issue #2131: 3 x 35 s waits for a provider that cannot exist."""

from types import SimpleNamespace

import pytest

from src.core import agent_loop
from src.core.agent_loop import AgentLoop
from src.core.llm_manager import ModelResult, TaskType


class _Hub:
    registry = SimpleNamespace(
        tools={"search": SimpleNamespace(description="Search", parameters={"type": "object", "properties": {}})}
    )

    async def initialize_mcp(self):
        return None


class _Orchestrator:
    """Always answers in plain text through the zero-key free model."""

    def __init__(self, *providers):
        self.models = {
            f"{p}-model": SimpleNamespace(provider=p, capabilities=[TaskType.RESEARCH]) for p in providers
        }

    async def execute_with_model(self, **kwargs):
        return ModelResult("The library closes at 5 pm.", "free-model", 0.1, 0.8, 0.0, {})


async def _run(monkeypatch, orchestrator):
    waits = []

    async def fake_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(agent_loop.asyncio, "sleep", fake_sleep)

    async def compress(history):
        return history

    loop = AgentLoop.__new__(AgentLoop)
    loop.orchestrator = orchestrator
    loop.mcp_hub = _Hub()
    loop.compressor = SimpleNamespace(compress_if_needed_background=compress)
    loop.memory = SimpleNamespace(get_context_block=lambda: "")
    loop.overseer = loop.mode_controller = loop.method_resolver = loop.intent_guardrail = None
    loop.agent_id = "test-agent"
    loop.mailbox = SimpleNamespace(drain=lambda agent_id: [])
    loop._paused = loop._cancelled = False

    result = await loop.run_conversation(
        [{"role": "user", "content": "Summarize in one sentence: The library closes at 5 pm."}], max_iterations=10
    )
    return result, waits


@pytest.mark.asyncio
async def test_keyless_setup_answers_without_waiting(monkeypatch):
    result, waits = await _run(monkeypatch, _Orchestrator("free"))

    assert waits == []
    assert result["content"] == "The library closes at 5 pm."
    # Still flagged, so an answer to a task that needed tools is not taken as verified work.
    assert result["metadata"]["tool_capable_model_unavailable"] is True
    assert result["errors"][-1]["type"] == "tool_capable_model_unavailable"


@pytest.mark.asyncio
async def test_registered_tool_capable_provider_is_still_waited_for(monkeypatch):
    _, waits = await _run(monkeypatch, _Orchestrator("free", "nvidia"))

    assert waits == [35, 35, 35]
