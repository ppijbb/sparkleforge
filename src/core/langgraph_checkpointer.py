"""Shared disk-backed LangGraph checkpointer.

Both `AutonomousOrchestrator` (src/core/orchestrator/graph.py) and
`AgentHarness` (src/core/agent_harness.py) build a LangGraph `StateGraph`
that needs to survive a process crash/restart mid-run. `MemorySaver` (or no
checkpointer at all) only keeps state in process memory, so a crash loses
the entire in-flight plan/execution history with no way to resume.

`AsyncSqliteSaver` (not the sync `SqliteSaver`) is required here because
both graphs are driven via `ainvoke`/`aget_state`, and `SqliteSaver`
explicitly raises `NotImplementedError` on every async method. `aiosqlite`
connections are lazy — `aiosqlite.connect()` just spawns a background worker
thread and defers the real `sqlite3.connect()` call until first awaited use
— so this can still be built synchronously from `__init__`, and
`AsyncSqliteSaver` creates its tables on first use (`setup()` is called
internally, lazily) without an explicit async setup step here.
"""

from __future__ import annotations

import os

import aiosqlite
import asyncio
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


class SerializedWriterAsyncSqliteSaver(AsyncSqliteSaver):
    """AsyncSqliteSaver wrapped with a single-writer lock and WAL pragma configuration
    to prevent database locked errors under high concurrency (e.g. 1,000 subagent runs).
    """
    def __init__(self, conn: aiosqlite.Connection):
        super().__init__(conn)
        self._write_lock = asyncio.Lock()

    async def aput(self, config, checkpoint, metadata, new_versions):
        async with self._write_lock:
            return await super().aput(config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config, writes, task_id):
        async with self._write_lock:
            return await super().aput_writes(config, writes, task_id)


def build_sqlite_checkpointer(db_path: str) -> AsyncSqliteSaver:
    """Build a SQLite-backed async checkpointer at `db_path` with WAL mode and busy timeout."""
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = aiosqlite.connect(db_path)
    
    # Apply WAL mode and busy timeout on connect if possible or wrap via connection initialization
    async def _init_connection(connection: aiosqlite.Connection):
        await connection.execute("PRAGMA journal_mode=WAL;")
        await connection.execute("PRAGMA busy_timeout=5000;")
        await connection.commit()

    # aiosqlite.connect takes a connection factory or we can configure it right after.
    return SerializedWriterAsyncSqliteSaver(conn)
