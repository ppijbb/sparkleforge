import asyncio
import pytest
from src.core.swarm.blackboard import get_global_blackboard
from src.core.swarm.mailbox import get_global_mailbox
from src.core.agent_loop import AgentLoop

def test_blackboard_role_enforcement():
    bb = get_global_blackboard("test_ctx_auth")
    
    # Worker should be able to write proposal, finding, artifact_ref, file_lease
    entry = bb.append("finding", "worker_1", "worker", {"msg": "found bug"})
    assert entry.entry_type == "finding"
    
    # Worker should NOT be able to write decision
    with pytest.raises(PermissionError):
        bb.append("decision", "worker_1", "worker", {"action": "approve"})

    # Coordinator / verifier can write decision
    dec = bb.append("decision", "coord_1", "coordinator", {"action": "approve"})
    assert dec.entry_type == "decision"

    # Worker lease conflict test
    bb.append("file_lease", "worker_1", "worker", {"file_path": "src/main.py"})
    with pytest.raises(ValueError):
        bb.append("file_lease", "worker_2", "worker", {"file_path": "src/main.py"})

    # Unauthorized lease revocation by worker
    with pytest.raises(PermissionError):
        bb.revoke_lease("src/main.py", "worker_1", "worker")

    # Authorized revocation by coordinator
    assert bb.revoke_lease("src/main.py", "coord_1", "coordinator") is True

@pytest.mark.asyncio
async def test_agent_loop_steering_and_cancel():
    mailbox = get_global_mailbox()
    
    class DummyLLMManager:
        async def generate_response(self, messages, tools=None):
            await asyncio.sleep(0.05)
            return type("Resp", (), {"content": "working...", "tool_calls": []})()

    llm = DummyLLMManager()
    setattr(llm, "agent_id", "agent_steer_test")
    setattr(llm, "context_id", "test_ctx_steering")

    loop = AgentLoop(llm_manager=llm)
    loop.agent_id = "agent_steer_test"
    loop.context_id = "test_ctx_steering"

    # Send steer directive
    mailbox.send("agent_steer_test", "steer", payload="Focus on security checks!", sender_id="coordinator", context_id="test_ctx_steering")

    # Run for 2 iterations max
    task = asyncio.create_task(loop.run_conversation([{"role": "user", "content": "start"}], max_iterations=3))
    
    await asyncio.sleep(0.1)
    # Send cancel directive
    mailbox.send("agent_steer_test", "cancel", payload=None, sender_id="coordinator", context_id="test_ctx_steering")

    await asyncio.wait_for(task, timeout=2.0)
    assert loop._cancelled is True

def test_mailbox_message_limits():
    mailbox = get_global_mailbox()
    mailbox.max_messages = 2
    ctx = "test_limit_ctx"
    mailbox.send("agent_x", "steer", payload="one", context_id=ctx)
    mailbox.send("agent_x", "steer", payload="two", context_id=ctx)
    
    with pytest.raises(RuntimeError):
        mailbox.send("agent_x", "steer", payload="three", context_id=ctx)

def test_convergence_edge_budget():
    # Test convergence loop budget tracking helper
    from src.core.agent_loop import AgentLoop
    loop = AgentLoop(llm_manager=object())
    edge_key = "nodeA->nodeB"
    loop.edge_turn_counts[edge_key] = loop.edge_turn_counts.get(edge_key, 0) + 1
    assert loop.edge_turn_counts[edge_key] == 1
