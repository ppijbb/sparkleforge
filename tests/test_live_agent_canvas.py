import asyncio
import pytest

from src.core.monitoring.live_agent_canvas import LiveAgentCanvasManager


@pytest.mark.asyncio
async def test_live_agent_canvas_stream_and_replay():
    manager = LiveAgentCanvasManager(ring_buffer_size=10)

    # Emit prior events before subscribing
    await manager.emit_event("node_spawned", {"node_id": "orchestrator", "action": "booting"})
    await manager.emit_event("state_changed", {"node_id": "orchestrator", "action": "idle", "elapsed_ms": 120})

    # Subscribe to test ring buffer replay
    sub_queue = await manager.subscribe()

    assert sub_queue.qsize() == 2
    event1 = await sub_queue.get()
    assert event1["type"] == "node_spawned"
    assert event1["payload"]["node_id"] == "orchestrator"

    event2 = await sub_queue.get()
    assert event2["type"] == "state_changed"
    assert event2["payload"]["action"] == "idle"

    # Emit a live event while subscribed
    await manager.emit_event("edge_packet_sent", {"from": "orchestrator", "to": "sub_agent_1", "tokens": 42})
    
    live_event = await sub_queue.get()
    assert live_event["type"] == "edge_packet_sent"
    assert live_event["payload"]["tokens"] == 42

    # Test snapshot
    snapshot = manager.get_snapshot()
    assert len(snapshot["nodes"]) == 1
    assert snapshot["nodes"][0]["node_id"] == "orchestrator"
    assert snapshot["nodes"][0]["action"] == "idle"

    await manager.unsubscribe(sub_queue)
    assert len(manager.subscribers) == 0
