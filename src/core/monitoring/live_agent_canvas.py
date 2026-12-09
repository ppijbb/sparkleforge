"""
Idler-style live agent node canvas and real-time packet/event stream management.
Provides low-overhead SSE/WebSocket delta stream with ring-buffer replay.
"""

import asyncio
import json
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set


class LiveAgentCanvasManager:
    """
    Manages active agent nodes, edge packets, and streams events via ring-buffer replay.
    """

    def __init__(self, ring_buffer_size: int = 1000):
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.packets: List[Dict[str, Any]] = []
        self.event_ring_buffer: deque = deque(maxlen=ring_buffer_size)
        self.subscribers: Set[asyncio.Queue] = set()
        self._lock = asyncio.Lock()

    async def emit_event(self, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        event = {
            "id": f"{time.time_ns()}",
            "type": event_type,
            "timestamp": time.time(),
            "payload": payload,
        }
        async with self._lock:
            self.event_ring_buffer.append(event)
            # Update internal state models if applicable
            if event_type == "node_spawned" or event_type == "state_changed":
                node_id = payload.get("node_id")
                if node_id:
                    self.nodes[node_id] = {**self.nodes.get(node_id, {}), **payload}
            elif event_type == "edge_packet_sent":
                self.packets.append(payload)
                if len(self.packets) > 500:
                    self.packets.pop(0)

            for queue in self.subscribers:
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    pass
        return event

    async def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=200)
        async with self._lock:
            # Replay ring buffer for newly connected clients
            for event in self.event_ring_buffer:
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    pass
            self.subscribers.add(queue)
        return queue

    async def unsubscribe(self, queue: asyncio.Queue) -> None:
        async with self._lock:
            if queue in self.subscribers:
                self.subscribers.remove(queue)

    def get_snapshot(self) -> Dict[str, Any]:
        return {
            "nodes": list(self.nodes.values()),
            "recent_packets": self.packets[-50:],
            "active_subscribers": len(self.subscribers),
        }


# Global singleton instance for engine-wide event broadcasting
_canvas_manager: Optional[LiveAgentCanvasManager] = None

def get_live_canvas_manager() -> LiveAgentCanvasManager:
    global _canvas_manager
    if _canvas_manager is None:
        _canvas_manager = LiveAgentCanvasManager()
    return _canvas_manager
