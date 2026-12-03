import pytest
import asyncio
from src.core.agent_harness import AgentHarness
from src.core.harness_state import create_initial_harness_state
from src.core.shared_memory import get_shared_memory

@pytest.mark.asyncio
async def test_zero_copy_cow_and_paging():
    harness = AgentHarness()
    state = create_initial_harness_state(
        session_id="test_cow_session",
        user_query="Run massive subagent delegation with large tool outputs",
        max_iterations=5,
    )
    
    # Populate a large tool output (>2KB) in task result to trigger paging
    large_output = "A" * 5000
    state["workflow"]["tasks"] = [
        {
            "task_id": "task_1",
            "description": "Generate massive data",
            "status": "completed",
            "assigned_agent": "researcher",
            "tool_used": "exec",
            "result": large_output,
            "error": None,
            "execution_time": 1.2,
        }
    ]

    try:
        updated_state = await harness._node_subagent_delegate(state)
        
        # Verify CoW Reference Table created
        workflow_snap = updated_state["workflow"]
        assert "cow_reference_table" in workflow_snap
        ref_table = workflow_snap["cow_reference_table"]
        assert "workflow_snapshot_sha256" in ref_table
        assert "context_snapshot_sha256" in ref_table
        
        # Verify SharedMemory holds the CoW payload
        shared_mem = get_shared_memory()
        workflow_sha = ref_table["workflow_snapshot_sha256"]
        cached_workflow = shared_mem.read(workflow_sha)
        assert cached_workflow is not None
        assert cached_workflow["session_id"] == "test_cow_session"

        # Verify large tool output paging (>2KB)
        paged_task = workflow_snap["tasks"][0]
        assert "result_digest" in paged_task
        assert "[PAGED OUT >2KB]" in paged_task["result"]
        assert "sha256://" in paged_task["result_digest"]["handle"]

    finally:
        await harness.aclose()

