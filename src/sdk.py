"""Programmatic entrypoint for running SparkleForge research in-process.

Equivalent to headless CLI mode (``sparkleforge --prompt "..."``), for callers
that want to embed SparkleForge in their own pipeline or drive it via MCP
without spawning a subprocess for every request.

Unifies:
- Multi-turn session continuity (``session_id``) across SDK, Orchestrator, and MCP
- Durable local + Supabase run-history timeline (``sparkleforge_history``)
- Cross-restart job persistence (``~/.sparkleforge/sdk_jobs.json``) with bounded
  in-memory eviction (#2099) and cross-loop thread-safe config bootstrap (#2100)
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from src.utils.logger import get_logger
from src.utils.sparkleforge_history import (
    delete_history_session,
    end_history_session,
    get_history_session,
    get_session_conversation_turns,
    log_history_event,
    start_history_session,
)

logger = get_logger(__name__)

# #2100: threading.Lock is safe across both coroutines and multiple event loops
# running in separate worker threads (load_config_from_env() is synchronous).
_config_load_lock = threading.Lock()

# Global in-memory registry for jobs submitted in-process.
_jobs: Dict[str, Dict[str, Any]] = {}
_job_tasks: Dict[str, asyncio.Task[Any]] = {}

# #1654: durable local fallback, one tier below _jobs and above Supabase.
_JOB_STORE_PATH = Path(
    os.getenv("SPARKLEFORGE_SDK_JOB_STORE", str(Path.home() / ".sparkleforge" / "sdk_jobs.json"))
)
_job_store_file_lock = threading.Lock()

_JOB_STORE_TTL_DAYS = 30
_MAX_IN_MEMORY_JOBS = 1000
_TERMINAL_JOB_STATUSES = ("completed", "failed", "cancelled")


def _prune_expired_jobs(store: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    cutoff = datetime.now(UTC) - timedelta(days=_JOB_STORE_TTL_DAYS)
    pruned: Dict[str, Dict[str, Any]] = {}
    for jid, job in store.items():
        completed_at = job.get("completed_at")
        if job.get("status") in _TERMINAL_JOB_STATUSES and completed_at:
            try:
                if datetime.fromisoformat(completed_at) < cutoff:
                    continue
            except (ValueError, TypeError):
                pass
        pruned[jid] = job
    return pruned


def _evict_in_memory_jobs() -> None:
    """#2099: prune finished tasks from ``_job_tasks`` and cap terminal ``_jobs``."""
    finished_task_ids = [jid for jid, task in list(_job_tasks.items()) if task.done()]
    for jid in finished_task_ids:
        _job_tasks.pop(jid, None)

    pruned = _prune_expired_jobs(dict(_jobs))
    for jid in list(_jobs.keys()):
        if jid not in pruned and _jobs[jid].get("status") in _TERMINAL_JOB_STATUSES:
            _jobs.pop(jid, None)

    try:
        max_cap = max(1, int(os.getenv("SPARKLEFORGE_MAX_IN_MEMORY_JOBS", str(_MAX_IN_MEMORY_JOBS))))
    except (TypeError, ValueError):
        max_cap = _MAX_IN_MEMORY_JOBS

    terminal_items = [
        (jid, jdata)
        for jid, jdata in _jobs.items()
        if jdata.get("status") in _TERMINAL_JOB_STATUSES and jid not in _job_tasks
    ]
    if len(terminal_items) > max_cap:
        terminal_items.sort(
            key=lambda pair: str(pair[1].get("completed_at") or pair[1].get("submitted_at") or "")
        )
        excess = len(terminal_items) - max_cap
        for jid, _ in terminal_items[:excess]:
            _jobs.pop(jid, None)


def _load_job_store() -> Dict[str, Dict[str, Any]]:
    """Best-effort read of the durable job-record file."""
    with _job_store_file_lock:
        try:
            if not _JOB_STORE_PATH.exists():
                return {}
            return json.loads(_JOB_STORE_PATH.read_text(encoding="utf-8"))
        except Exception as e:
            logger.debug(f"Failed to read SDK job store at {_JOB_STORE_PATH}: {e}")
            return {}


def _persist_job(job_id: str) -> None:
    """Durably record one job's current state so it survives a restart."""
    job = _jobs.get(job_id)
    if job is None:
        return
    with _job_store_file_lock:
        try:
            _JOB_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
            store: Dict[str, Any] = {}
            if _JOB_STORE_PATH.exists():
                try:
                    store = json.loads(_JOB_STORE_PATH.read_text(encoding="utf-8"))
                except Exception:
                    store = {}
            store[job_id] = job
            store = _prune_expired_jobs(store)
            _JOB_STORE_PATH.write_text(
                json.dumps(store, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
        except Exception as e:
            logger.debug(f"Failed to persist job {job_id} to {_JOB_STORE_PATH}: {e}")


def _extract_assistant_text(result: Any) -> str:
    """Extract readable assistant report/output text from an orchestrator state dict."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        for key in (
            "final_report",
            "synthesis_report",
            "report",
            "content",
            "answer",
            "summary",
            "output",
        ):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        try:
            return json.dumps(result, ensure_ascii=False, default=str)[:8000]
        except Exception:
            return str(result)[:8000]
    return str(result or "")[:8000]


def _collect_prior_turns_for_session(session_id: str | None) -> List[Dict[str, str]]:
    """Load prior conversation turns from history DB, falling back to legacy job records."""
    sid = (session_id or "").strip()
    if not sid:
        return []
    turns = get_session_conversation_turns(sid)
    if turns:
        return turns

    # Fallback: check completed jobs matching sid (either by session_id or legacy job_id)
    candidates: List[Dict[str, Any]] = []
    for rec in list_jobs():
        if rec.get("session_id") == sid or rec.get("job_id") == sid:
            candidates.append(rec)
    candidates.sort(key=lambda r: str(r.get("submitted_at") or ""))
    fallback_turns: List[Dict[str, str]] = []
    for rec in candidates:
        prompt_txt = str(rec.get("prompt") or rec.get("topic") or "").strip()
        if prompt_txt:
            fallback_turns.append({"role": "user", "content": prompt_txt[:4000]})
        if rec.get("status") == "completed" and rec.get("result") is not None:
            ans_txt = _extract_assistant_text(rec.get("result"))
            if ans_txt:
                fallback_turns.append({"role": "assistant", "content": ans_txt[:4000]})
    return fallback_turns[-12:]


def sync_jobs_to_history() -> None:
    """Backfill legacy ``sdk_jobs.json`` entries into ``history.db`` so no run is orphaned."""
    try:
        for job in list_jobs():
            jid = str(job.get("job_id") or "").strip()
            if not jid:
                continue
            sid = str(job.get("session_id") or jid).strip()
            if get_history_session(sid) is not None:
                continue
            topic = str(job.get("topic") or job.get("prompt") or jid)
            start_history_session(
                "mcp",
                session_id=sid,
                external_ref=jid,
                title=topic[:120],
                metadata={"job_id": jid, "backfilled": True},
            )
            log_history_event(sid, "message", topic, role="user", metadata={"job_id": jid})
            jstatus = str(job.get("status") or "pending")
            if jstatus == "completed":
                if job.get("result") is not None:
                    log_history_event(
                        sid,
                        "message",
                        _extract_assistant_text(job.get("result")),
                        role="assistant",
                        metadata={"job_id": jid},
                    )
                end_history_session(sid, "succeeded", metadata={"last_job_id": jid})
            elif jstatus in ("failed", "cancelled"):
                err_txt = str(job.get("error") or "Job failed")
                log_history_event(
                    sid,
                    "error",
                    err_txt,
                    role="system",
                    level="error",
                    metadata={"job_id": jid},
                )
                end_history_session(sid, "failed", metadata={"last_job_id": jid, "error": err_txt})
    except Exception as exc:
        logger.debug(f"sync_jobs_to_history skipped: {exc}")


@dataclass
class JobStatus:
    """Represents the execution and progress status of a research job."""

    job_id: str
    status: str  # "pending", "running", "completed", "failed"
    topic: str | None = None
    prompt: str | None = None
    submitted_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    result: Dict[str, Any] | None = None
    user_id: str | None = None
    session_id: str | None = None
    current_step: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert job status to a serializable dictionary."""
        data: Dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
        }
        if self.topic is not None:
            data["topic"] = self.topic
        if self.prompt is not None:
            data["prompt"] = self.prompt
        if self.submitted_at is not None:
            data["submitted_at"] = self.submitted_at
        if self.completed_at is not None:
            data["completed_at"] = self.completed_at
        if self.error is not None:
            data["error"] = self.error
        if self.result is not None:
            data["result"] = self.result
        if self.user_id is not None:
            data["user_id"] = self.user_id
        if self.session_id is not None:
            data["session_id"] = self.session_id
        if self.current_step is not None:
            data["current_step"] = self.current_step
        return data

    def __getitem__(self, item: str) -> Any:
        return self.to_dict()[item]

    def get(self, item: str, default: Any = None) -> Any:
        return self.to_dict().get(item, default)


@dataclass
class ProgressEvent:
    """One intermediate progress notification from a `run()` call (#1621)."""

    phase: str
    agent_name: str | None
    message: str
    percentage: float | None
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "agent_name": self.agent_name,
            "message": self.message,
            "percentage": self.percentage,
            "timestamp": self.timestamp,
        }


async def _ensure_config_loaded() -> None:
    from src.core import researcher_config

    with _config_load_lock:
        if researcher_config.config is None:
            researcher_config.load_config_from_env()


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


async def run(
    prompt: str,
    *,
    session_id: str | None = None,
    context: Dict[str, Any] | None = None,
    on_progress: Callable[[ProgressEvent], Awaitable[None]] | None = None,
    _record_history: bool = True,
) -> Dict[str, Any]:
    """Run one research request and return its result dict, optionally continuing ``session_id``."""
    await _ensure_config_loaded()

    prior_turns: List[Dict[str, str]] = []
    if context and isinstance(context.get("conversation_history"), list):
        prior_turns = list(context["conversation_history"])
    elif session_id:
        prior_turns = _collect_prior_turns_for_session(session_id)

    hist_sid: str | None = session_id
    if _record_history:
        hist_sid = start_history_session(
            "sdk",
            session_id=session_id,
            title=prompt[:120],
        )
        log_history_event(hist_sid, "message", prompt, role="user")

    from src.core.autonomous_orchestrator import AutonomousOrchestrator

    orchestrator = AutonomousOrchestrator()

    try:
        if on_progress is None and session_id is None and context is None:
            result = await orchestrator.run_research(prompt)
        elif on_progress is None:
            merged_ctx = dict(context or {})
            if hist_sid:
                merged_ctx["session_id"] = hist_sid
            if prior_turns:
                merged_ctx.setdefault("conversation_history", prior_turns)
            if _supports_kwarg(orchestrator.run_research, "session_id"):
                result = await orchestrator.run_research(
                    prompt, merged_ctx, session_id=hist_sid
                )
            else:
                result = await orchestrator.run_research(prompt, merged_ctx)
        else:
            from src.core.streaming_manager import get_streaming_manager

            objective_id = f"sdk_{uuid.uuid4().hex[:12]}"
            manager = get_streaming_manager()

            async def _relay(event: Any) -> None:
                if event.workflow_id != objective_id:
                    return
                try:
                    await on_progress(
                        ProgressEvent(
                            phase=event.event_type.value,
                            agent_name=event.agent_id,
                            message=str(
                                event.data.get("message") or event.data.get("action") or ""
                            ),
                            percentage=event.data.get("progress")
                            or event.data.get("percentage"),
                            timestamp=event.timestamp.isoformat(),
                        )
                    )
                except Exception:
                    logger.warning(
                        "sdk.run on_progress callback raised; continuing.", exc_info=True
                    )

            async def _on_node_step(node_name: str) -> None:
                try:
                    await on_progress(
                        ProgressEvent(
                            phase="node_complete",
                            agent_name=node_name,
                            message=f"Completed stage: {node_name}",
                            percentage=None,
                            timestamp=datetime.now(UTC).isoformat(),
                        )
                    )
                except Exception:
                    logger.warning(
                        "sdk.run node progress callback raised; continuing.", exc_info=True
                    )

            merged_ctx = dict(context or {})
            if hist_sid:
                merged_ctx["session_id"] = hist_sid
            if prior_turns:
                merged_ctx.setdefault("conversation_history", prior_turns)

            manager.add_local_listener(_relay)
            try:
                exec_kwargs: Dict[str, Any] = {"objective_id": objective_id}
                if (session_id is not None or context is not None) and _supports_kwarg(
                    orchestrator.execute, "context"
                ):
                    exec_kwargs["context"] = merged_ctx
                if hist_sid and _supports_kwarg(orchestrator.execute, "session_id"):
                    exec_kwargs["session_id"] = hist_sid
                if _supports_kwarg(orchestrator.execute, "on_node_complete"):
                    exec_kwargs["on_node_complete"] = _on_node_step
                result = await orchestrator.execute(prompt, **exec_kwargs)
            finally:
                manager.remove_local_listener(_relay)

        if _record_history and hist_sid:
            if isinstance(result, dict) and result.get("success") is False and result.get("error"):
                log_history_event(
                    hist_sid,
                    "error",
                    str(result.get("error")),
                    role="system",
                    level="error",
                )
                end_history_session(hist_sid, "failed")
            else:
                log_history_event(
                    hist_sid,
                    "message",
                    _extract_assistant_text(result),
                    role="assistant",
                )
                end_history_session(hist_sid, "succeeded")

        if session_id is not None and isinstance(result, dict) and hist_sid:
            result = dict(result)
            result.setdefault("session_id", hist_sid)
        return result
    except Exception as exc:
        if _record_history and hist_sid:
            log_history_event(
                hist_sid,
                "error",
                str(exc),
                role="system",
                level="error",
            )
            end_history_session(hist_sid, "failed")
        raise


async def _execute_job(
    job_id: str,
    topic: str,
    user_id: str | None = None,
    session_id: str | None = None,
    prior_turns: List[Dict[str, str]] | None = None,
) -> None:
    """Execute research job asynchronously and update status in local, session, and remote stores."""
    from src.utils.supabase_exporter import (
        SupabaseExporter,
        get_supabase_client,
        update_job_status,
    )

    if job_id in _jobs:
        _jobs[job_id]["status"] = "running"
        _jobs[job_id]["current_step"] = "initializing"
    await asyncio.to_thread(_persist_job, job_id)
    if get_supabase_client() is not None:
        try:
            await update_job_status(job_id, "running")
        except Exception as e:
            logger.warning(f"Failed to update running status in Supabase for job {job_id}: {e}")

    async def _job_progress(ev: ProgressEvent) -> None:
        step_label = ev.agent_name or ev.phase or "working"
        if job_id in _jobs:
            _jobs[job_id]["current_step"] = step_label
            await asyncio.to_thread(_persist_job, job_id)

    try:
        if _supports_kwarg(run, "_record_history"):
            result = await run(
                topic,
                session_id=session_id,
                context={
                    "session_id": session_id,
                    "conversation_history": prior_turns or [],
                },
                on_progress=_job_progress,
                _record_history=False,
            )
        else:
            result = await run(
                topic, session_id=session_id, _record_history=False
            )

        if isinstance(result, dict) and result.get("success") is False and result.get("error"):
            raise RuntimeError(str(result.get("error")))

        if job_id in _jobs:
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["current_step"] = "completed"
            _jobs[job_id]["result"] = result
        await asyncio.to_thread(_persist_job, job_id)

        if session_id:
            log_history_event(
                session_id,
                "message",
                _extract_assistant_text(result),
                role="assistant",
                metadata={"job_id": job_id},
            )
            end_history_session(session_id, "succeeded", metadata={"last_job_id": job_id})

        if get_supabase_client() is not None:
            try:
                await update_job_status(job_id, "completed")
                if isinstance(result, dict):
                    report_payload = dict(result)
                    report_payload.setdefault("id", job_id)
                    report_payload.setdefault("topic", topic)
                    if user_id:
                        report_payload.setdefault("user_id", user_id)
                    exporter = SupabaseExporter()
                    await exporter.publish_report(report_payload)
            except Exception as e:
                logger.warning(f"Failed to export completed job {job_id} to Supabase: {e}")
    except asyncio.CancelledError:
        if job_id in _jobs:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["current_step"] = "cancelled"
            _jobs[job_id].setdefault("error", "Cancelled by user")
            await asyncio.to_thread(_persist_job, job_id)
        if session_id:
            log_history_event(
                session_id,
                "error",
                "Cancelled by user",
                role="system",
                level="warning",
                metadata={"job_id": job_id},
            )
            end_history_session(session_id, "failed", metadata={"last_job_id": job_id})
        raise
    except Exception as e:
        if job_id in _jobs:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["current_step"] = "failed"
            _jobs[job_id]["error"] = str(e)
        await asyncio.to_thread(_persist_job, job_id)

        if session_id:
            log_history_event(
                session_id,
                "error",
                str(e),
                role="system",
                level="error",
                metadata={"job_id": job_id},
            )
            end_history_session(
                session_id,
                "failed",
                metadata={"last_job_id": job_id, "error": str(e)},
            )

        if get_supabase_client() is not None:
            try:
                await update_job_status(job_id, "failed", error_message=str(e))
            except Exception as err:
                logger.warning(
                    f"Failed to update failed status in Supabase for job {job_id}: {err}"
                )
    finally:
        completed_at = datetime.now(UTC).isoformat()
        if job_id in _jobs:
            _jobs[job_id]["completed_at"] = completed_at
            await asyncio.to_thread(_persist_job, job_id)
        _job_tasks.pop(job_id, None)
        _evict_in_memory_jobs()


async def submit_job(
    topic: str,
    *,
    user_id: str | None = None,
    session_id: str | None = None,
    **kwargs: Any,
) -> str:
    """Submit a research job asynchronously and return its unique job_id."""
    _evict_in_memory_jobs()
    job_id: str | None = None

    from src.utils.supabase_exporter import create_job, get_supabase_client

    if get_supabase_client() is not None:
        try:
            created = await create_job(topic, user_id=user_id)
            if created and "id" in created:
                job_id = str(created["id"])
        except Exception as e:
            logger.warning(f"Failed to create job in Supabase, falling back to local: {e}")

    if not job_id:
        job_id = str(uuid.uuid4())

    prior_turns = _collect_prior_turns_for_session(session_id) if session_id else []
    resolved_session_id = start_history_session(
        "mcp",
        session_id=session_id,
        external_ref=job_id,
        title=topic[:120],
        metadata={"job_id": job_id, "user_id": user_id},
    )
    log_history_event(
        resolved_session_id,
        "message",
        topic,
        role="user",
        metadata={"job_id": job_id},
    )

    now = datetime.now(UTC).isoformat()
    _jobs[job_id] = {
        "job_id": job_id,
        "session_id": resolved_session_id,
        "topic": topic,
        "prompt": topic,
        "status": "running",
        "current_step": "queued",
        "submitted_at": now,
        "user_id": user_id,
    }
    await asyncio.to_thread(_persist_job, job_id)

    task = asyncio.create_task(
        _execute_job(
            job_id,
            topic,
            user_id=user_id,
            session_id=resolved_session_id,
            prior_turns=prior_turns,
        )
    )
    _job_tasks[job_id] = task
    task.add_done_callback(lambda _t, jid=job_id: _job_tasks.pop(jid, None))
    return job_id


def get_job_session_id(job_id: str) -> str | None:
    """Return the ``session_id`` bound to ``job_id`` if known."""
    if job_id in _jobs:
        return _jobs[job_id].get("session_id")
    persisted = _load_job_store().get(job_id)
    if persisted:
        return persisted.get("session_id")
    return None


async def get_job_status(job_id: str) -> JobStatus:
    """Get the current progress status, error, and completion status of a job."""
    job = _jobs.get(job_id)
    if job is None:
        from src.utils.supabase_exporter import (
            SupabaseQueryError,
            get_supabase_client,
        )
        from src.utils.supabase_exporter import (
            get_job_status as sb_get_job_status,
        )

        if get_supabase_client() is not None:
            try:
                sb_row = await sb_get_job_status(job_id)
                if sb_row is not None:
                    return JobStatus(
                        job_id=str(sb_row.get("id", job_id)),
                        status=sb_row.get("status", "pending"),
                        topic=sb_row.get("topic"),
                        prompt=sb_row.get("topic"),
                        submitted_at=sb_row.get("created_at"),
                        completed_at=sb_row.get("updated_at")
                        if sb_row.get("status") in ("completed", "failed")
                        else None,
                        error=sb_row.get("error_message"),
                        user_id=sb_row.get("user_id"),
                    )
            except SupabaseQueryError:
                raise
            except Exception as e:
                logger.warning(f"Failed to query job status from Supabase: {e}")

    job = _jobs.get(job_id)
    if job is not None:
        return JobStatus(
            job_id=job_id,
            status=job.get("status", "pending"),
            topic=job.get("topic"),
            prompt=job.get("prompt"),
            submitted_at=job.get("submitted_at"),
            completed_at=job.get("completed_at"),
            error=job.get("error"),
            result=job.get("result"),
            user_id=job.get("user_id"),
            session_id=job.get("session_id"),
            current_step=job.get("current_step"),
        )

    job_store = await asyncio.to_thread(_load_job_store)
    persisted = job_store.get(job_id)
    if persisted is not None:
        status_val = persisted.get("status", "pending")
        error_val = persisted.get("error")
        if status_val in ("pending", "running") and job_id not in _job_tasks:
            status_val = "failed"
            error_val = "Job was in progress when the process restarted and cannot resume."
        return JobStatus(
            job_id=job_id,
            status=status_val,
            topic=persisted.get("topic"),
            prompt=persisted.get("prompt"),
            submitted_at=persisted.get("submitted_at"),
            completed_at=persisted.get("completed_at"),
            error=error_val,
            result=persisted.get("result"),
            user_id=persisted.get("user_id"),
            session_id=persisted.get("session_id"),
            current_step=persisted.get("current_step"),
        )

    raise ValueError(f"Job not found: {job_id}")


async def get_report(job_id: str) -> Dict[str, Any] | None:
    """Get the finished report result for a completed job, or None if not found/unfinished."""
    from src.utils.supabase_exporter import (
        SupabaseQueryError,
        get_supabase_client,
    )
    from src.utils.supabase_exporter import (
        get_report as sb_get_report,
    )

    if get_supabase_client() is not None:
        try:
            sb_report = await sb_get_report(job_id)
            if sb_report is not None:
                return sb_report
        except SupabaseQueryError:
            raise
        except Exception:
            pass

    job = _jobs.get(job_id)
    if job is not None and job.get("result") is not None:
        return job.get("result")

    job_store = await asyncio.to_thread(_load_job_store)
    persisted = job_store.get(job_id)
    if persisted is not None and persisted.get("result") is not None:
        return persisted.get("result")

    return None


def list_jobs() -> list[Dict[str, Any]]:
    """Return a list of all known in-process and persisted jobs, reconciling stale orphans."""
    _evict_in_memory_jobs()
    all_jobs: Dict[str, Dict[str, Any]] = {}
    job_store = _load_job_store()
    for jid, jdata in job_store.items():
        rec = dict(jdata)
        if rec.get("status") in ("pending", "running") and jid not in _job_tasks and jid not in _jobs:
            rec["status"] = "failed"
            rec.setdefault(
                "error",
                "Job was in progress when the process restarted and cannot resume.",
            )
        all_jobs[jid] = rec
    for jid, jdata in _jobs.items():
        all_jobs[jid] = dict(jdata)
    return list(all_jobs.values())


async def cancel_job(job_id: str) -> bool:
    """Cancel an active in-process job/task by job_id."""
    task = _job_tasks.get(job_id)
    sid = get_job_session_id(job_id)
    if task and not task.done():
        task.cancel()
        if job_id in _jobs:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["current_step"] = "cancelled"
            _jobs[job_id]["error"] = "Cancelled by user"
            _jobs[job_id]["completed_at"] = datetime.now(UTC).isoformat()
            await asyncio.to_thread(_persist_job, job_id)
        if sid:
            end_history_session(sid, "failed", metadata={"cancelled": True})
        _job_tasks.pop(job_id, None)
        return True
    if job_id in _jobs and _jobs[job_id].get("status") in ("pending", "running"):
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["current_step"] = "cancelled"
        _jobs[job_id]["error"] = "Cancelled by user"
        _jobs[job_id]["completed_at"] = datetime.now(UTC).isoformat()
        await asyncio.to_thread(_persist_job, job_id)
        if sid:
            end_history_session(sid, "failed", metadata={"cancelled": True})
        return True
    return False


async def delete_job(job_id: str, *, delete_session: bool = False) -> bool:
    """Delete one job record (cancelling if active) from memory and ``sdk_jobs.json``."""
    jid = (job_id or "").strip()
    if not jid:
        return False
    sid = get_job_session_id(jid)
    task = _job_tasks.pop(jid, None)
    if task and not task.done():
        task.cancel()
    existed = _jobs.pop(jid, None) is not None
    with _job_store_file_lock:
        try:
            if _JOB_STORE_PATH.exists():
                store = json.loads(_JOB_STORE_PATH.read_text(encoding="utf-8"))
                if jid in store:
                    store.pop(jid, None)
                    existed = True
                    _JOB_STORE_PATH.write_text(
                        json.dumps(store, ensure_ascii=False, default=str),
                        encoding="utf-8",
                    )
        except Exception as exc:
            logger.debug(f"Failed to delete job {jid} from store: {exc}")
    if delete_session and sid:
        delete_history_session(sid)
    return existed


async def clear_jobs(*, keep_active: bool = True) -> int:
    """Remove terminal (or all) jobs from memory and ``sdk_jobs.json``."""
    removed = 0
    if not keep_active:
        for jid, task in list(_job_tasks.items()):
            if not task.done():
                task.cancel()
            _job_tasks.pop(jid, None)
    for jid in list(_jobs.keys()):
        if not keep_active or _jobs[jid].get("status") in _TERMINAL_JOB_STATUSES:
            _jobs.pop(jid, None)
            removed += 1
    with _job_store_file_lock:
        try:
            if _JOB_STORE_PATH.exists():
                store = json.loads(_JOB_STORE_PATH.read_text(encoding="utf-8"))
                kept: Dict[str, Any] = {}
                for jid, rec in store.items():
                    is_active = rec.get("status") in ("pending", "running") and jid in _job_tasks
                    if keep_active and is_active:
                        kept[jid] = rec
                    else:
                        removed += 1
                _JOB_STORE_PATH.write_text(
                    json.dumps(kept, ensure_ascii=False, default=str),
                    encoding="utf-8",
                )
        except Exception as exc:
            logger.debug(f"Failed to clear jobs in store: {exc}")
    return removed


async def steer_job(job_id: str, action: str, message: str = "") -> bool:
    """Record or forward steering action for a job."""
    job = _jobs.get(job_id)
    if job is not None:
        job["steering_action"] = {
            "action": action,
            "message": message,
            "at": datetime.now(UTC).isoformat(),
        }
        sid = job.get("session_id")
        if sid:
            log_history_event(
                sid,
                "log",
                f"Steer ({action}): {message}".strip(),
                role="user",
                metadata={"job_id": job_id, "action": action},
            )
        await asyncio.to_thread(_persist_job, job_id)
        return True
    return True
