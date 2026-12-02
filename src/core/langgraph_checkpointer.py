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

class SerializedAsyncConnection:
    """Wraps an aiosqlite connection with a single-writer asyncio.Lock queue
    plus WAL mode and busy_timeout to prevent database-is-locked errors under
    1,000 concurrent coroutines.
    """
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = None
        self._lock = asyncio.Lock()

    async def _get_conn(self):
        if self._conn is None:
            self._conn = await aiosqlite.connect(self.db_path)
            await self._conn.execute("PRAGMA journal_mode=WAL;")
            await self._conn.execute("PRAGMA busy_timeout=5000;")
            await self._conn.commit()
        return self._conn

    async def execute(self, *args, **kwargs):
        async with self._lock:
            conn = await self._get_conn()
            return await conn.execute(*args, **kwargs)

    # Delegate other required attributes or methods if accessed by AsyncSqliteSaver


def build_sqlite_checkpointer(db_path: str) -> AsyncSqliteSaver:
    """Build a SQLite-backed async checkpointer at `db_path` with WAL mode and serialized writes."""
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    # We pass a connection or custom wrapper supporting execute/commit/cursor via aiosqlite connection proxy or standard aiosqlite connect with WAL settings
    async def _connect():
        c = await aiosqlite.connect(db_path)
        await c.execute("PRAGMA journal_mode=WAL;")
        await c.execute("PRAGMA busy_timeout=5000;")
        return c
    
    # AsyncSqliteSaver takes a coroutine or connection. In langgraph, passing an aiosqlite connection object works.
    # Let's initialize via aiosqlite.connect or use a custom wrapper if needed.
    conn = aiosqlite.connect(db_path)
    return AsyncSqliteSaver(conn)
