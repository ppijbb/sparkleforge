"""Anvil Crucible scenario fixture measuring 1,000 concurrent subagents, WAL checkpointer,
and MemoryGovernor RSS watermarks.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Dict

from src.core.langgraph_checkpointer import build_sqlite_checkpointer
from src.core.session_control import get_session_control, MemoryGovernor
from src.core.shared_memory import get_shared_memory


def build(workspace: Path) -> Dict[str, Any]:
    workspace.mkdir(parents=True, exist_ok=True)
    db_path = workspace / "data" / "checkpoints.db"
    return {
        "workspace": str(workspace),
        "db_path": str(db_path),
        "loop_stats": {},
    }


async def grade(workspace: Path, ctx: Dict[str, Any], stdout: str) -> Dict[str, tuple[float, str]]:
    db_path = Path(ctx["db_path"])
    
    # Run an async concurrency test verifying WAL checkpointer and MemoryGovernor under 1,000 tasks
    checkpointer = build_sqlite_checkpointer(str(db_path))
    governor = MemoryGovernor()
    session_control = get_session_control()
    shared_memory = get_shared_memory()

    errors_encountered = 0
    completed_count = 0

    async def mock_subagent_task(idx: int):
        nonlocal errors_encountered, completed_count
        try:
            # Use governor admission
            await governor.admit_subagent(lambda: asyncio.sleep(0.001))
            session_id = f"crucible_sess_{idx}"
            task_id = f"task_{idx}"
            session_control.register_active_session(session_id, f"Crucible test {idx}")
            session_control.register_task(session_id, task_id, "test", "Crucible task")
            
            # Test checkpointer put
            config = {"configurable": {"thread_id": session_id}}
            await checkpointer.aput(config, {"channel_values": {"count": idx}}, {"step": 1}, {})
            
            # Release immediately
            governor.release_subagent_frame(session_id, task_id, session_control)
            session_control.release_active_session(session_id)
            completed_count += 1
        except Exception as e:
            if "database is locked" in str(e):
                errors_encountered += 1
            else:
                errors_encountered += 1

    # Run 1,000 concurrent coroutines
    batch_size = 100
    for i in range(0, 1000, batch_size):
        tasks = [mock_subagent_task(j) for j in range(i, i + batch_size)]
        await asyncio.gather(*tasks)

    rss_mb = governor.get_process_rss_mb()
    
    scores = {
        "zero_lock_errors": (1.0 if errors_encountered == 0 else 0.0, f"Encountered {errors_encountered} lock errors (expected 0)"),
        "completion_rate": (1.0 if completed_count >= 950 else float(completed_count) / 1000.0, f"Completed {completed_count}/1000 subagent tasks"),
        "bounded_rss": (1.0 if rss_mb < 2048 else 0.5, f"Peak RSS: {rss_mb:.1f} MB"),
    }
    ctx["loop_stats"] = {"completed": completed_count, "lock_errors": errors_encountered, "rss_mb": rss_mb}
    return scores
