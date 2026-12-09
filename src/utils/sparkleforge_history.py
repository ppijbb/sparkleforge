"""SparkleForge-wide work/conversation history persistence (Local SQLite + Supabase).

Records what happened across every subsystem that produces work worth
remembering -- SDK/MCP tasks, REPL sessions, autofix CI, forge_master sessions --
as a first-class durable session + event stream in:
  1. Local SQLite (`~/.sparkleforge/history.db`, overridable via
     `SPARKLEFORGE_HISTORY_DB`) so zero-config local/CLI/MCP deployments never
     lose run history or multi-turn session context across restarts or session
     switches.
  2. Supabase (`sparkleforge_sessions` / `sparkleforge_history_events`, see
     `supabase_schema.sql`) asynchronously when configured.

Callers never block on network I/O and never see an exception from this
module: local SQLite writes are fail-open under a process lock, and Supabase
writes are enqueued to a background daemon thread.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.supabase_exporter import get_supabase_client

logger = logging.getLogger(__name__)

_queue: queue.Queue = queue.Queue()
_worker_thread: threading.Thread | None = None
_worker_lock = threading.Lock()
_stop_event = threading.Event()
_local_db_lock = threading.Lock()

_BATCH_MAX_SIZE = 25
_BATCH_MAX_WAIT_S = 2.0

_HISTORY_DB_PATH: Path | None = None


def _resolve_history_db_path() -> Path:
    import tempfile

    if _HISTORY_DB_PATH is not None:
        return Path(_HISTORY_DB_PATH)
    env_override = (os.environ.get("SPARKLEFORGE_HISTORY_DB") or "").strip()
    if env_override:
        p = Path(env_override).expanduser().resolve()
        allowed_roots = (Path.home().resolve(), Path(tempfile.gettempdir()).resolve())
        if not any(p == root or root in p.parents for root in allowed_roots):
            raise ValueError(
                f"Invalid SPARKLEFORGE_HISTORY_DB path: must be within {allowed_roots[0]} or {allowed_roots[1]}"
            )
        return p
    base_dir = Path.home().resolve()
    return base_dir / ".sparkleforge" / "history.db"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _connect_local_db() -> sqlite3.Connection:
    db_path = _resolve_history_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sparkleforge_sessions (
            id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            external_ref TEXT,
            title TEXT,
            status TEXT NOT NULL DEFAULT 'running',
            turn_count INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            ended_at TEXT,
            metadata TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sparkleforge_history_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            role TEXT,
            backend TEXT,
            level TEXT,
            content TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            metadata TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_sf_history_events_session
        ON sparkleforge_history_events(session_id, id)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_sf_sessions_updated
        ON sparkleforge_sessions(updated_at DESC)
        """
    )
    return conn


def _json_dumps_safe(value: Any) -> str:
    try:
        return json.dumps(value if value is not None else {}, ensure_ascii=False, default=str)
    except Exception:
        return "{}"


def _json_loads_safe(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _write_local_session_start(payload: Dict[str, Any]) -> bool:
    """Insert or resume a session in local SQLite. Returns True if newly inserted."""
    now_iso = _utc_now_iso()
    sid = str(payload.get("id") or "")
    if not sid:
        return False
    with _local_db_lock:
        try:
            conn = _connect_local_db()
            try:
                existing = conn.execute(
                    "SELECT id, title, metadata, turn_count FROM sparkleforge_sessions WHERE id = ?",
                    (sid,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO sparkleforge_sessions
                            (id, source, external_ref, title, status, turn_count, created_at, updated_at, ended_at, metadata)
                        VALUES (?, ?, ?, ?, ?, 1, ?, ?, NULL, ?)
                        """,
                        (
                            sid,
                            str(payload.get("source") or "sdk"),
                            payload.get("external_ref"),
                            payload.get("title"),
                            str(payload.get("status") or "running"),
                            now_iso,
                            now_iso,
                            _json_dumps_safe(payload.get("metadata") or {}),
                        ),
                    )
                    conn.commit()
                    return True

                merged_meta = _json_loads_safe(existing["metadata"])
                merged_meta.update(payload.get("metadata") or {})
                next_turns = int(existing["turn_count"] or 1) + 1
                title = existing["title"] or payload.get("title")
                conn.execute(
                    """
                    UPDATE sparkleforge_sessions
                    SET status = ?,
                        title = ?,
                        external_ref = COALESCE(?, external_ref),
                        turn_count = ?,
                        updated_at = ?,
                        ended_at = NULL,
                        metadata = ?
                    WHERE id = ?
                    """,
                    (
                        str(payload.get("status") or "running"),
                        title,
                        payload.get("external_ref"),
                        next_turns,
                        now_iso,
                        _json_dumps_safe(merged_meta),
                        sid,
                    ),
                )
                conn.commit()
                return False
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Local SQLite session_start failed: %s", exc)
            return True


def _write_local_event(payload: Dict[str, Any]) -> None:
    now_iso = _utc_now_iso()
    sid = str(payload.get("session_id") or "")
    if not sid:
        return
    with _local_db_lock:
        try:
            conn = _connect_local_db()
            try:
                conn.execute(
                    """
                    INSERT INTO sparkleforge_history_events
                        (session_id, event_type, role, backend, level, content, created_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        str(payload.get("event_type") or "log"),
                        payload.get("role"),
                        payload.get("backend"),
                        payload.get("level"),
                        str(payload.get("content") or ""),
                        now_iso,
                        _json_dumps_safe(payload.get("metadata") or {}),
                    ),
                )
                conn.execute(
                    "UPDATE sparkleforge_sessions SET updated_at = ? WHERE id = ?",
                    (now_iso, sid),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Local SQLite event write failed: %s", exc)


def _write_local_session_end(sid: str, fields: Dict[str, Any]) -> None:
    if not sid:
        return
    now_iso = str(fields.get("ended_at") or _utc_now_iso())
    status = str(fields.get("status") or "succeeded")
    with _local_db_lock:
        try:
            conn = _connect_local_db()
            try:
                existing = conn.execute(
                    "SELECT metadata FROM sparkleforge_sessions WHERE id = ?",
                    (sid,),
                ).fetchone()
                merged_meta = _json_loads_safe(existing["metadata"]) if existing else {}
                if isinstance(fields.get("metadata"), dict):
                    merged_meta.update(fields["metadata"])
                conn.execute(
                    """
                    UPDATE sparkleforge_sessions
                    SET status = ?, updated_at = ?, ended_at = ?, metadata = ?
                    WHERE id = ?
                    """,
                    (status, now_iso, now_iso, _json_dumps_safe(merged_meta), sid),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("Local SQLite session_end failed: %s", exc)


def _ensure_worker() -> None:
    global _worker_thread
    with _worker_lock:
        if _worker_thread and _worker_thread.is_alive():
            return
        _stop_event.clear()
        _worker_thread = threading.Thread(target=_worker_loop, daemon=True)
        _worker_thread.start()


def _worker_loop() -> None:
    client = get_supabase_client()
    if not client:
        # Local SQLite persistence already happened synchronously on enqueue;
        # drain the queue so callers never block on a full queue and do no network I/O.
        while not _stop_event.is_set():
            try:
                _queue.get(timeout=0.1)
                _queue.task_done()
            except queue.Empty:
                continue
        return

    while not _stop_event.is_set():
        batch = []
        deadline = time.monotonic() + _BATCH_MAX_WAIT_S
        while len(batch) < _BATCH_MAX_SIZE:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item = _queue.get(timeout=remaining)
            except queue.Empty:
                break
            batch.append(item)
            _queue.task_done()

        for kind, payload in batch:
            try:
                if kind == "session_start":
                    client.table("sparkleforge_sessions").insert(payload).execute()
                elif kind == "session_end":
                    client.table("sparkleforge_sessions").update(payload["fields"]).eq(
                        "id", payload["id"]
                    ).execute()
                elif kind == "event":
                    client.table("sparkleforge_history_events").insert(payload).execute()
                elif kind == "error_context":
                    client.table("agent_error_contexts").insert(payload).execute()
            except Exception as e:
                logger.debug("Failed to write sparkleforge history (%s): %s", kind, e)


def start_history_session(
    source: str,
    *,
    session_id: str | None = None,
    external_ref: str | None = None,
    title: str | None = None,
    metadata: Dict[str, Any] | None = None,
) -> str:
    """Begin a new history session (or resume an existing ``session_id``) and return its id."""
    resolved_id = (session_id or "").strip() or str(uuid.uuid4())
    payload = {
        "id": resolved_id,
        "source": source,
        "external_ref": external_ref,
        "title": title,
        "status": "running",
        "metadata": metadata or {},
    }
    inserted_new = _write_local_session_start(payload)
    _ensure_worker()
    if inserted_new:
        _queue.put(("session_start", payload))
    else:
        _queue.put(
            (
                "session_end",
                {
                    "id": resolved_id,
                    "fields": {"status": "running"},
                },
            )
        )
    return resolved_id


def log_history_event(
    session_id: str,
    event_type: str,
    content: str = "",
    *,
    role: str | None = None,
    backend: str | None = None,
    level: str | None = None,
    metadata: Dict[str, Any] | None = None,
) -> None:
    """Append one event to a session's history."""
    payload = {
        "session_id": session_id,
        "event_type": event_type,
        "role": role,
        "backend": backend,
        "level": level,
        "content": content,
        "metadata": metadata or {},
    }
    _write_local_event(payload)
    _ensure_worker()
    _queue.put(("event", payload))


def log_error_context(
    error_type: str,
    error_message: str,
    *,
    session_id: str | None = None,
    scenario_name: str | None = None,
    execution_context: Dict[str, Any] | None = None,
) -> None:
    """Record a structured failure to agent_error_contexts (see supabase_schema.sql)."""
    if session_id:
        _write_local_event(
            {
                "session_id": session_id,
                "event_type": "error",
                "role": "system",
                "backend": None,
                "level": "error",
                "content": f"{error_type}: {error_message}",
                "metadata": execution_context or {},
            }
        )
    _ensure_worker()
    _queue.put(
        (
            "error_context",
            {
                "session_id": session_id,
                "scenario_name": scenario_name,
                "error_type": error_type,
                "error_message": error_message,
                "execution_context": execution_context or {},
            },
        )
    )


def fetch_recent_patch_failures(issue_number: str, limit: int = 1) -> list:
    """Best-effort read of this issue's most recently recorded PatchApplyFailure rows."""
    client = get_supabase_client()
    if not client:
        return []
    try:
        resp = (
            client.table("agent_error_contexts")
            .select("error_message,execution_context,created_at")
            .eq("error_type", "PatchApplyFailure")
            .filter("execution_context->>issue_number", "eq", str(issue_number))
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return resp.data or []
    except Exception as e:
        logger.debug("Failed to fetch prior patch-failure context: %s", e)
        return []


def end_history_session(
    session_id: str,
    status: str,
    *,
    metadata: Dict[str, Any] | None = None,
) -> None:
    """Close a session. status is typically "succeeded" or "failed"."""
    fields: Dict[str, Any] = {
        "status": status,
        "ended_at": _utc_now_iso(),
    }
    if metadata is not None:
        fields["metadata"] = metadata
    _write_local_session_end(session_id, fields)
    _ensure_worker()
    _queue.put(("session_end", {"id": session_id, "fields": fields}))


def list_history_sessions(
    limit: int = 50,
    source: str | None = None,
) -> List[Dict[str, Any]]:
    """List locally persisted sessions ordered by most recent activity."""
    with _local_db_lock:
        try:
            db_path = _resolve_history_db_path()
            if not db_path.exists():
                return []
            conn = _connect_local_db()
            try:
                if source:
                    rows = conn.execute(
                        """
                        SELECT s.*,
                               (SELECT COUNT(*) FROM sparkleforge_history_events e WHERE e.session_id = s.id) AS event_count
                        FROM sparkleforge_sessions s
                        WHERE s.source = ?
                        ORDER BY s.updated_at DESC
                        LIMIT ?
                        """,
                        (source, int(limit)),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT s.*,
                               (SELECT COUNT(*) FROM sparkleforge_history_events e WHERE e.session_id = s.id) AS event_count
                        FROM sparkleforge_sessions s
                        ORDER BY s.updated_at DESC
                        LIMIT ?
                        """,
                        (int(limit),),
                    ).fetchall()
                result: List[Dict[str, Any]] = []
                for r in rows:
                    result.append(
                        {
                            "session_id": r["id"],
                            "source": r["source"],
                            "external_ref": r["external_ref"],
                            "title": r["title"] or r["id"],
                            "status": r["status"],
                            "turn_count": int(r["turn_count"] or 1),
                            "event_count": int(r["event_count"] or 0),
                            "created_at": r["created_at"],
                            "updated_at": r["updated_at"],
                            "ended_at": r["ended_at"],
                            "metadata": _json_loads_safe(r["metadata"]),
                        }
                    )
                return result
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("list_history_sessions failed: %s", exc)
            return []


def get_history_session(
    session_id: str,
    *,
    event_limit: int = 200,
) -> Dict[str, Any] | None:
    """Return a single session record with its ordered event timeline."""
    sid = (session_id or "").strip()
    if not sid:
        return None
    with _local_db_lock:
        try:
            db_path = _resolve_history_db_path()
            if not db_path.exists():
                return None
            conn = _connect_local_db()
            try:
                row = conn.execute(
                    "SELECT * FROM sparkleforge_sessions WHERE id = ?",
                    (sid,),
                ).fetchone()
                if row is None:
                    return None
                ev_rows = conn.execute(
                    """
                    SELECT id, event_type, role, backend, level, content, created_at, metadata
                    FROM sparkleforge_history_events
                    WHERE session_id = ?
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (sid, int(event_limit)),
                ).fetchall()
                events = [
                    {
                        "id": ev["id"],
                        "event_type": ev["event_type"],
                        "role": ev["role"],
                        "backend": ev["backend"],
                        "level": ev["level"],
                        "content": ev["content"],
                        "created_at": ev["created_at"],
                        "metadata": _json_loads_safe(ev["metadata"]),
                    }
                    for ev in ev_rows
                ]
                return {
                    "session_id": row["id"],
                    "source": row["source"],
                    "external_ref": row["external_ref"],
                    "title": row["title"] or row["id"],
                    "status": row["status"],
                    "turn_count": int(row["turn_count"] or 1),
                    "event_count": len(events),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "ended_at": row["ended_at"],
                    "metadata": _json_loads_safe(row["metadata"]),
                    "events": events,
                }
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("get_history_session failed: %s", exc)
            return None


def get_session_conversation_turns(
    session_id: str,
    *,
    max_turns: int = 12,
) -> List[Dict[str, str]]:
    """Return prior conversational (`user` / `assistant`) messages for multi-turn continuation."""
    detail = get_history_session(session_id, event_limit=200)
    if not detail:
        return []
    turns: List[Dict[str, str]] = []
    for ev in detail.get("events", []):
        role = ev.get("role")
        content = (ev.get("content") or "").strip()
        if ev.get("event_type") == "message" and role in ("user", "assistant") and content:
            turns.append({"role": role, "content": content[:4000]})
    return turns[-max_turns:]


def delete_history_session(session_id: str) -> bool:
    """Delete one session and all of its events from local history."""
    sid = (session_id or "").strip()
    if not sid:
        return False
    with _local_db_lock:
        try:
            db_path = _resolve_history_db_path()
            if not db_path.exists():
                return False
            conn = _connect_local_db()
            try:
                conn.execute("DELETE FROM sparkleforge_history_events WHERE session_id = ?", (sid,))
                cur = conn.execute("DELETE FROM sparkleforge_sessions WHERE id = ?", (sid,))
                conn.commit()
                return (cur.rowcount or 0) > 0
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("delete_history_session failed: %s", exc)
            return False


def clear_history_sessions(*, keep_running: bool = True) -> int:
    """Delete finished (or all) local sessions and return how many sessions were removed."""
    with _local_db_lock:
        try:
            db_path = _resolve_history_db_path()
            if not db_path.exists():
                return 0
            conn = _connect_local_db()
            try:
                if keep_running:
                    rows = conn.execute(
                        "SELECT id FROM sparkleforge_sessions WHERE status NOT IN ('running', 'pending')"
                    ).fetchall()
                else:
                    rows = conn.execute("SELECT id FROM sparkleforge_sessions").fetchall()
                ids = [r["id"] for r in rows]
                for sid in ids:
                    conn.execute("DELETE FROM sparkleforge_history_events WHERE session_id = ?", (sid,))
                    conn.execute("DELETE FROM sparkleforge_sessions WHERE id = ?", (sid,))
                conn.commit()
                return len(ids)
            finally:
                conn.close()
        except Exception as exc:
            logger.debug("clear_history_sessions failed: %s", exc)
            return 0


def stop_history_worker() -> None:
    """Stop the background worker thread."""
    global _worker_thread
    if _worker_thread and _worker_thread.is_alive():
        _queue.join()
    _stop_event.set()
    if _worker_thread:
        _worker_thread.join(timeout=_BATCH_MAX_WAIT_S + 1.0)
        _worker_thread = None
