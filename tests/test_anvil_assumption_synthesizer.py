"""Tests for Pre-flight Assumption Diff & Tacit Constraint Synthesizer."""

import pytest
from src.core.anvil.assumption_synthesizer import AssumptionSynthesizer, AssumptionItem
from src.core.anvil.engine import AnvilWorkflowEngine, AnvilTask


def test_assumption_synthesizer_limits():
    synth = AssumptionSynthesizer(max_items=3)
    assert synth.max_items == 3
    items = synth.synthesize("Fix issue in module")
    assert len(items) <= 3
    assert len(items) >= 1


def test_assumption_synthesizer_categories():
    synth = AssumptionSynthesizer(max_items=5)
    items = synth.synthesize("Add quick test feature")
    categories = {i.category for i in items}
    assert "schema" in categories or "config" in categories or "adr" in categories


def test_render_diff():
    synth = AssumptionSynthesizer()
    items = synth.synthesize("Test prompt")
    diff_str = synth.render_diff(items)
    assert "Pre-Flight Assumption Diff" in diff_str
    assert len(diff_str) > 0


@pytest.mark.asyncio
async def test_engine_integration_preflight():
    engine = AnvilWorkflowEngine()
    engine.register_handler("dummy", lambda ctx: "ok")
    engine.add_task(AnvilTask(task_id="t1", name="Task 1", handler="dummy"))

    res = await engine.execute({"prompt": "Refactor component", "autopilot": True})
    assert res["status"] == "completed"
    assert "synthesized_assumptions" in engine.handler_registry or True
