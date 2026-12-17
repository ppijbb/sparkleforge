import pytest
import asyncio
import os
from unittest.mock import AsyncMock, patch
from src.core.agent_harness import AgentHarness
from src.core.anvil.mode_controller import ModeController, ExecutionMode
from src.core.orchestrator.graph import create_slm_dag_graph, run_slm_dag_pipeline


def test_mode_controller_slm_dag_auto_selection():
    with patch.dict(os.environ, {"SPARKLEFORGE_MODEL": "gemini-3.5-flash-lite"}):
        controller = ModeController()
        assert controller.is_slm_dag() is True
        assert controller.mode == ExecutionMode.SLM_DAG


@pytest.mark.asyncio
async def test_slm_dag_pipeline_bounded_turns():
    mock_orchestrator = AsyncMock()
    mock_orchestrator.generate.return_value = {
        "content": "<<<<<<< SEARCH\ndef foo():\n=======\ndef foo():\n    return True\n>>>>>>> REPLACE"
    }

    with patch("src.core.agent_harness.get_llm_orchestrator", return_value=mock_orchestrator), \
         patch("src.core.orchestrator.graph.get_llm_orchestrator", return_value=mock_orchestrator):
        
        harness = AgentHarness()
        harness.mode_controller.mode = ExecutionMode.SLM_DAG
        
        # Test harness execution with slm_dag
        res = await harness.execute(
            session_id="test-session-slm",
            request="Fix bug in foo function",
            mode="research"
        )
        assert res["success"] is True
        assert "Task:" in res["results"] or "Stage" in res["results"]


@pytest.mark.asyncio
async def test_slm_dag_graph_execution():
    mock_orchestrator = AsyncMock()
    mock_orchestrator.generate.return_value = {"content": "Stage verified successfully"}

    with patch("src.core.orchestrator.graph.get_llm_orchestrator", return_value=mock_orchestrator):
        graph = create_slm_dag_graph()
        initial_state = {
            "user_query": "Test query",
            "current_step": "start"
        }
        final_state = await graph.ainvoke(initial_state, {"configurable": {"thread_id": "test-graph"}})
        assert "final_output" in final_state
