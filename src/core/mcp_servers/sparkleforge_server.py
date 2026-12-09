"""SparkleForge MCP Server (Anvil Phase B-1, extended #1551, #2122, #2126).

Exposes SparkleForge as an MCP server and SEP-1865 MCP App Control Board so
external MCP clients (Antigravity, Claude Code, Codex, Claude Desktop) can
drive SparkleForge's capabilities as tool calls, maintain multi-turn session
continuity across conversation switches, and manage durable local run history
(`ui://sparkleforge/board.html`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

try:
    from fastmcp import FastMCP

    FASTMCP_AVAILABLE = True
except ImportError:
    FASTMCP_AVAILABLE = False
    FastMCP = None

logger = logging.getLogger(__name__)

mcp = FastMCP("sparkleforge") if FASTMCP_AVAILABLE else None

_DEFAULT_SKILL_SHARE_DIR = os.path.expanduser("~/.sparkleforge/skill_marketplace")
_BOARD_HTML_PATH = Path(__file__).with_name("board_app.html")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_UI_STATE_LOCK = threading.Lock()

_APP_ONLY_META = {"ui": {"visibility": ["app"]}}
_APP_AND_MODEL_META = {"ui": {"visibility": ["app", "model"]}}
_BOARD_PANE_META = {
    "ui": {"resourceUri": "ui://sparkleforge/board.html"},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "SparkleForge"},
            {"type": "global", "title": "SparkleForge"},
        ]
    },
}

_GITHUB_CACHE: dict[str, Any] = {"ts": 0.0, "data": None, "refreshing": False}
_GITHUB_CACHE_TTL_SECONDS = 30.0
_GITHUB_CACHE_LOCK = threading.Lock()
_DEFAULT_FREE_OR_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


_PLACEHOLDER_KEYS = frozenset(
    {"changeme", "replace_me", "replaceme", "your_api_key", "your_key_here", "none", "null", "todo", "xxx"}
)


def _has_env_key(*names: str) -> bool:
    for name in names:
        val = (os.environ.get(name) or "").strip()
        if not val:
            continue
        low = val.lower()
        if low in _PLACEHOLDER_KEYS or (low.startswith("your_") and low.endswith("_here")) or (low.startswith("<") and low.endswith(">")):
            continue
        return True
    return False


def _detect_active_provider_and_model() -> tuple[str, str]:
    """Resolve active provider/model in <1ms without importing heavy LLM/ONNX stacks.

    기본 모델 정책: 반드시 low-cost 모델(gemini-3.1-flash-lite-preview, :free 등)이 default로 표시/지정되어야 합니다.
    """
    explicit = (os.environ.get("LLM_PROVIDER") or "").strip().lower()
    if explicit == "free":
        primary = "free"
    elif _has_env_key("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        primary = "google"
    elif _has_env_key("OPENROUTER_API_KEY"):
        primary = "openrouter"
    elif _has_env_key("NVIDIA_API_KEY"):
        primary = "nvidia"
    elif _has_env_key("GROQ_API_KEY"):
        primary = "groq"
    elif _has_env_key("CEREBRAS_API_KEY"):
        primary = "cerebras"
    else:
        primary = "free"

    active_model = os.environ.get("SPARKLE_LLM_MODEL_PATH") or os.environ.get("LLM_MODEL") or (
        "free/openai-fast (zero-key)"
        if primary == "free"
        else ("gemini-3.1-flash-lite-preview" if primary == "google" else _DEFAULT_FREE_OR_MODEL)
    )
    return primary, active_model


def _ui_state_path() -> Path:
    import tempfile

    override = (os.environ.get("SPARKLEFORGE_BOARD_UI_STATE") or "").strip()
    if override:
        p = Path(override).expanduser().resolve()
        allowed_roots = (Path.home().resolve(), Path(tempfile.gettempdir()).resolve())
        if not any(p == root or root in p.parents for root in allowed_roots):
            raise ValueError(
                f"Invalid SPARKLEFORGE_BOARD_UI_STATE path: must be within {allowed_roots[0]} or {allowed_roots[1]}"
            )
        return p
    base_dir = Path.home().resolve()
    return base_dir / ".sparkleforge" / "board_ui_state.json"


def _load_ui_state() -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "active_tab": "overview",
        "active_session_id": "",
        "active_session_title": "",
        "selected_session_id": "",
        "updated_at": 0.0,
    }
    with _UI_STATE_LOCK:
        try:
            path = _ui_state_path()
            if not path.exists():
                return default_state
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                default_state.update(raw)
        except Exception:
            pass
    return default_state


def _save_ui_state(updates: dict[str, Any]) -> dict[str, Any]:
    current = _load_ui_state()
    for key in (
        "active_tab",
        "active_session_id",
        "active_session_title",
        "selected_session_id",
    ):
        if key in updates and updates[key] is not None:
            current[key] = str(updates[key])
    current["updated_at"] = time.time()
    with _UI_STATE_LOCK:
        try:
            path = _ui_state_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            logger.debug("Failed to save board UI state: %s", exc)
    return current


def _skill_share_backend():
    from src.core.anvil.skill_marketplace import LocalSkillShareBackend

    share_dir = os.environ.get("SPARKLEFORGE_SKILL_MARKETPLACE_DIR", _DEFAULT_SKILL_SHARE_DIR)
    backend = LocalSkillShareBackend(share_dir)
    backend.is_mock = getattr(backend, "is_mock", False)
    return backend


def _load_board_html() -> str:
    override = (os.environ.get("SPARKLEFORGE_BOARD_HTML") or "").strip()
    target = Path(override) if override else _BOARD_HTML_PATH
    return target.read_text(encoding="utf-8")


def _parse_skill_md(skill_md: Path) -> dict[str, Any] | None:
    try:
        raw = skill_md.read_text(encoding="utf-8")
    except OSError:
        return None
    name = skill_md.parent.name
    desc = ""
    fm = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, flags=re.DOTALL)
    if fm:
        for line in fm.group(1).splitlines():
            if line.startswith("name:"):
                name = line.split(":", 1)[1].strip().strip("\"'") or name
            elif line.startswith("description:"):
                desc = line.split(":", 1)[1].strip().strip("\"'")
    return {
        "name": name,
        "description": desc or f"SKILL.md bundle ({skill_md.parent.name})",
        "kind": "SKILL.md",
        "source": str(skill_md),
        "preview": raw[:2000],
    }


def _discover_all_skills() -> list[dict[str, Any]]:
    seen: set[str] = set()
    skills: list[dict[str, Any]] = []

    candidate_roots = [
        _REPO_ROOT / "skills",
        Path.home() / ".gemini" / "config" / "plugins" / "sparkleforge" / "skills",
        Path.home() / ".sparkleforge" / "skills",
    ]
    for root in candidate_roots:
        if not root.is_dir():
            continue
        for md in sorted(root.glob("*/SKILL.md")):
            parsed = _parse_skill_md(md)
            if parsed and parsed["name"] not in seen:
                seen.add(parsed["name"])
                skills.append(parsed)

    share_path = Path(
        os.environ.get("SPARKLEFORGE_SKILL_MARKETPLACE_DIR", _DEFAULT_SKILL_SHARE_DIR)
    ).expanduser()
    try:
        has_shared = share_path.is_dir() and any(share_path.iterdir())
    except OSError:
        has_shared = True
    backend_instance = _skill_share_backend()
    if not has_shared and getattr(backend_instance, "is_mock", False):
        return skills

    try:
        for item in backend_instance.search(""):
            sname = str(item.get("name") or "")
            if sname and sname not in seen:
                seen.add(sname)
                manifest = backend_instance.read_manifest(sname)
                skills.append(
                    {
                        "name": sname,
                        "description": str(item.get("description") or ""),
                        "kind": "marketplace",
                        "source": _DEFAULT_SKILL_SHARE_DIR,
                        "preview": getattr(manifest, "code", "")[:2000] if manifest else "",
                    }
                )
    except Exception as e:
        logger.warning(
            "[SparkleForgeMCPServer] Failed to discover skills from marketplace backend: %s",
            e,
        )

    return skills


def _detect_github_repo() -> str:
    env_repo = (os.environ.get("GITHUB_REPOSITORY") or "").strip()
    if env_repo:
        return env_repo
    try:
        proc = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        m = re.search(r"github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?$", proc.stdout.strip())
        if m:
            return m.group(1)
    except Exception:
        pass
    return "ppijbb/sparkleforge"


def _fetch_github_summary_sync() -> dict[str, Any]:
    if os.environ.get("SPARKLEFORGE_BOARD_SKIP_GH", "").strip().lower() in ("1", "true", "yes"):
        return {"repo": _detect_github_repo(), "counts": {}, "open_prs": [], "recent_runs": []}

    now = time.time()
    if (
        _GITHUB_CACHE["data"] is not None
        and (now - float(_GITHUB_CACHE["ts"])) < _GITHUB_CACHE_TTL_SECONDS
    ):
        return _GITHUB_CACHE["data"]

    repo = _detect_github_repo()
    summary: dict[str, Any] = {
        "repo": repo,
        "counts": {"open_prs": 0, "open_issues": 0},
        "open_prs": [],
        "recent_runs": [],
    }
    try:
        pr_proc = subprocess.run(
            [
                "gh",
                "pr",
                "list",
                "--repo",
                repo,
                "--state",
                "open",
                "--limit",
                "12",
                "--json",
                "number,title,headRefName,isDraft,mergeStateStatus,url",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if pr_proc.returncode == 0 and pr_proc.stdout.strip():
            prs_raw = json.loads(pr_proc.stdout)
            summary["counts"]["open_prs"] = len(prs_raw)
            summary["open_prs"] = [
                {
                    "number": p.get("number"),
                    "title": p.get("title"),
                    "head": p.get("headRefName"),
                    "is_draft": bool(p.get("isDraft")),
                    "merge_state": p.get("mergeStateStatus"),
                    "url": p.get("url"),
                }
                for p in prs_raw[:10]
            ]

        iss_proc = subprocess.run(
            [
                "gh",
                "issue",
                "list",
                "--repo",
                repo,
                "--state",
                "open",
                "--limit",
                "200",
                "--json",
                "number",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if iss_proc.returncode == 0 and iss_proc.stdout.strip():
            summary["counts"]["open_issues"] = len(json.loads(iss_proc.stdout))

        run_proc = subprocess.run(
            [
                "gh",
                "run",
                "list",
                "--repo",
                repo,
                "--limit",
                "6",
                "--json",
                "workflowName,status,conclusion,displayTitle,createdAt,url",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if run_proc.returncode == 0 and run_proc.stdout.strip():
            runs_raw = json.loads(run_proc.stdout)
            summary["recent_runs"] = [
                {
                    "workflow": r.get("workflowName"),
                    "status": r.get("status"),
                    "conclusion": r.get("conclusion"),
                    "title": r.get("displayTitle"),
                    "created_at": r.get("createdAt"),
                    "url": r.get("url"),
                }
                for r in runs_raw[:6]
            ]
    except Exception as exc:
        logger.debug("GitHub board snapshot skipped: %s", exc)

    _GITHUB_CACHE["ts"] = time.time()
    _GITHUB_CACHE["data"] = summary
    return summary


def _get_github_summary_fast() -> dict[str, Any]:
    """Return cached GitHub summary immediately (<1ms) and refresh asynchronously."""
    if os.environ.get("SPARKLEFORGE_BOARD_SKIP_GH", "").strip().lower() in ("1", "true", "yes"):
        return {"repo": _detect_github_repo(), "counts": {}, "open_prs": [], "recent_runs": []}

    now = time.time()
    cached = _GITHUB_CACHE.get("data")
    stale = cached is None or (now - float(_GITHUB_CACHE.get("ts") or 0.0)) >= _GITHUB_CACHE_TTL_SECONDS

    if stale:
        should_spawn = False
        with _GITHUB_CACHE_LOCK:
            if not _GITHUB_CACHE.get("refreshing"):
                _GITHUB_CACHE["refreshing"] = True
                should_spawn = True
        if should_spawn:

            def _bg_refresh() -> None:
                try:
                    _fetch_github_summary_sync()
                finally:
                    with _GITHUB_CACHE_LOCK:
                        _GITHUB_CACHE["refreshing"] = False

            threading.Thread(target=_bg_refresh, name="sf-gh-board-cache", daemon=True).start()

    if cached is not None:
        return cached
    return {
        "repo": _detect_github_repo(),
        "counts": {"open_prs": 0, "open_issues": 0},
        "open_prs": [],
        "recent_runs": [],
    }


async def _collect_board_snapshot() -> dict[str, Any]:
    from src.core.nightwelding.models import NightweldingQueue
    from src.sdk import list_jobs, sync_jobs_to_history
    from src.utils.sparkleforge_history import (
        get_history_session,
        list_history_sessions,
    )

    try:
        sync_jobs_to_history()
    except Exception:
        pass

    try:
        jobs = list_jobs()
        jobs = sorted(jobs, key=lambda j: str(j.get("submitted_at") or ""), reverse=True)[:40]
    except Exception:
        jobs = []

    try:
        sessions = list_history_sessions(limit=40)
    except Exception:
        sessions = []

    # Reconcile any stale 'running' session that has no active job running for it
    active_session_ids = {
        str(j.get("session_id") or j.get("job_id") or "")
        for j in jobs
        if j.get("status") in ("running", "pending")
    }
    for sess in sessions:
        if sess.get("status") == "running" and sess.get("source") == "mcp":
            if sess.get("session_id") not in active_session_ids:
                sess["status"] = "failed"

    try:
        nw_items = [item.to_dict() for item in NightweldingQueue().list()][:25]
    except Exception:
        nw_items = []

    skills = _discover_all_skills()
    primary, active_model = _detect_active_provider_and_model()
    active_jobs = sum(1 for j in jobs if j.get("status") in ("running", "pending"))

    gh_summary = _get_github_summary_fast()
    ui_state = _load_ui_state()
    selected_detail = None
    sel_sid = (ui_state.get("selected_session_id") or "").strip()
    if sel_sid:
        try:
            selected_detail = get_history_session(sel_sid, event_limit=150)
        except Exception:
            selected_detail = None

    workers = [
        {
            "name": "mcp_server",
            "status": "ready",
            "detail": f"provider={primary} ({active_model})",
        },
        {
            "name": "sdk_job_runner",
            "status": "working" if active_jobs > 0 else "ready",
            "detail": f"{active_jobs} active / {len(jobs)} tracked",
        },
        {
            "name": "session_history_store",
            "status": "ready",
            "detail": f"{len(sessions)} durable session(s) in ~/.sparkleforge/history.db",
        },
        {
            "name": "nightwelding_queue",
            "status": "ready",
            "detail": f"{len(nw_items)} local record(s)",
        },
    ]

    return {
        "status": "ok",
        "generated_at": time.time(),
        "ui_state": ui_state,
        "selected_session_detail": selected_detail,
        "runtime": {
            "primary_provider": primary,
            "model": active_model,
            "active_jobs": active_jobs,
            "session_count": len(sessions),
        },
        "workers": workers,
        "sessions": sessions,
        "jobs": jobs,
        "nightwelding": nw_items,
        "skills": skills,
        "github": gh_summary,
    }


if mcp is not None:

    if hasattr(mcp, "resource"):

        @mcp.resource(
            "ui://sparkleforge/board.html",
            name="SparkleForge Control Board",
            mime_type="text/html;profile=mcp-app",
            meta={"ui": {"prefersBorder": False}},
        )
        def get_board_resource() -> str:
            """SparkleForge Swarm & Task Control Board UI."""
            return _load_board_html()

    @mcp.tool(
        description="Open SparkleForge Swarm Control Board UI",
        meta=_BOARD_PANE_META,
    )
    async def open_board(args: dict | None = None) -> dict:
        """Open the interactive board UI and return live board snapshot."""
        snapshot = await _collect_board_snapshot()
        return {
            "content": [
                {"type": "text", "text": json.dumps(snapshot, ensure_ascii=False, default=str)}
            ],
            "structuredContent": snapshot,
        }

    @mcp.tool(meta=_APP_ONLY_META)
    async def board_snapshot() -> dict:
        """Get live swarm roster, sessions, jobs, Nightwelding, skills, and GitHub snapshot."""
        payload = await _collect_board_snapshot()
        return {
            "content": [
                {"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}
            ],
            "structuredContent": payload,
        }

    @mcp.tool(meta=_APP_ONLY_META)
    async def save_board_ui_state(
        active_tab: str | None = None,
        active_session_id: str | None = None,
        active_session_title: str | None = None,
        selected_session_id: str | None = None,
    ) -> str:
        """Persist board UI tab and session selection across Antigravity conversation switches."""
        updated = _save_ui_state(
            {
                "active_tab": active_tab,
                "active_session_id": active_session_id,
                "active_session_title": active_session_title,
                "selected_session_id": selected_session_id,
            }
        )
        return json.dumps({"success": True, "ui_state": updated}, ensure_ascii=False)

    @mcp.tool(meta=_APP_ONLY_META)
    async def steer_task(job_id: str, action: str, message: str = "") -> str:
        """Steer, approve, or reject a paused task."""
        try:
            from src.sdk import steer_job

            success = await steer_job(job_id, action, message)
            return json.dumps(
                {"success": success, "job_id": job_id, "action": action}, ensure_ascii=False
            )
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def cancel_task(job_id: str) -> str:
        """Cancel an active task or job."""
        try:
            from src.sdk import cancel_job

            success = await cancel_job(job_id)
            if not success:
                return json.dumps(
                    {"success": False, "error": f"Job {job_id} not active or not found."},
                    ensure_ascii=False,
                )
            return json.dumps({"success": True, "job_id": job_id}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def run_task(prompt: str, session_id: str | None = None) -> str:
        """Run a SparkleForge research/coworker request (optionally continuing ``session_id``)."""
        from src.sdk import run

        try:
            clean_sid = (session_id or "").strip() or None
            if clean_sid is None:
                result = await run(prompt)
            else:
                result = await run(prompt, session_id=clean_sid)
            return json.dumps(result, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] run_task failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def start_research(query: str, session_id: str | None = None) -> str:
        """Submit a SparkleForge research/coworker request and return immediately."""
        from src.sdk import get_job_session_id, submit_job

        try:
            clean_sid = (session_id or "").strip() or None
            if clean_sid is None:
                job_id = await submit_job(query)
                resolved_sid = get_job_session_id(job_id)
                if resolved_sid:
                    _save_ui_state(
                        {
                            "active_session_id": resolved_sid,
                            "active_session_title": query[:80],
                            "selected_session_id": resolved_sid,
                        }
                    )
                return json.dumps({"job_id": job_id}, ensure_ascii=False)

            job_id = await submit_job(query, session_id=clean_sid)
            resolved_sid = get_job_session_id(job_id) or clean_sid
            _save_ui_state(
                {
                    "active_session_id": resolved_sid,
                    "selected_session_id": resolved_sid,
                }
            )
            return json.dumps(
                {"job_id": job_id, "session_id": resolved_sid},
                ensure_ascii=False,
            )
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] start_research failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def get_report(job_id: str) -> str:
        """Get the status of (and, once finished, the report from) a job started with start_research."""
        from src.sdk import get_job_status
        from src.sdk import get_report as sdk_get_report

        try:
            status = await get_job_status(job_id)
        except ValueError as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] get_report failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        payload: dict[str, Any] = {"job_id": job_id, "status": status.status}
        sid = getattr(status, "session_id", None)
        if sid:
            payload["session_id"] = sid
        step = getattr(status, "current_step", None)
        if step:
            payload["current_step"] = step
        if status.status == "completed":
            payload["result"] = await sdk_get_report(job_id)
        elif status.status == "failed":
            payload["error"] = status.error
        return json.dumps(payload, ensure_ascii=False, default=str)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def list_sessions(limit: int = 30, source: str = "") -> str:
        """List durable SparkleForge run-history sessions across MCP, SDK, REPL, and AutoFix."""
        try:
            from src.sdk import sync_jobs_to_history
            from src.utils.sparkleforge_history import list_history_sessions

            sync_jobs_to_history()
            sessions = list_history_sessions(
                limit=max(1, min(int(limit), 200)),
                source=source.strip() or None,
            )
            return json.dumps(sessions, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] list_sessions failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def get_session_detail(session_id: str) -> str:
        """Return full event timeline and linked jobs for a SparkleForge session."""
        try:
            from src.sdk import list_jobs, sync_jobs_to_history
            from src.utils.sparkleforge_history import get_history_session

            sync_jobs_to_history()
            sid = (session_id or "").strip()
            detail = get_history_session(sid, event_limit=250)
            if detail is None:
                return json.dumps(
                    {"success": False, "error": f"Session '{sid}' not found."},
                    ensure_ascii=False,
                )
            linked_jobs = [
                j
                for j in list_jobs()
                if j.get("session_id") == sid or j.get("job_id") == sid
            ]
            detail["jobs"] = linked_jobs
            _save_ui_state({"selected_session_id": sid})
            return json.dumps(detail, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] get_session_detail failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def continue_session(session_id: str, prompt: str) -> str:
        """Continue an existing SparkleForge session with a multi-turn follow-up prompt."""
        try:
            from src.sdk import get_job_session_id, submit_job

            sid = (session_id or "").strip()
            if not sid:
                return json.dumps(
                    {"success": False, "error": "session_id is required"}, ensure_ascii=False
                )
            job_id = await submit_job(prompt, session_id=sid)
            resolved_sid = get_job_session_id(job_id) or sid
            _save_ui_state(
                {
                    "active_tab": "sessions",
                    "active_session_id": resolved_sid,
                    "selected_session_id": resolved_sid,
                }
            )
            return json.dumps(
                {"success": True, "job_id": job_id, "session_id": resolved_sid},
                ensure_ascii=False,
            )
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] continue_session failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def delete_session(session_id: str = "", job_id: str = "") -> str:
        """Delete a SparkleForge session and/or job from local history."""
        try:
            from src.sdk import delete_job, list_jobs
            from src.utils.sparkleforge_history import delete_history_session

            sid = (session_id or "").strip()
            jid = (job_id or "").strip()
            deleted_jobs = 0
            deleted_session = False

            if jid:
                if await delete_job(jid, delete_session=bool(sid)):
                    deleted_jobs += 1
            if sid:
                for rec in list_jobs():
                    r_jid = str(rec.get("job_id") or "")
                    if r_jid and (rec.get("session_id") == sid or r_jid == sid):
                        if await delete_job(r_jid, delete_session=False):
                            deleted_jobs += 1
                deleted_session = delete_history_session(sid)
                ui_state = _load_ui_state()
                state_patch: dict[str, str] = {}
                if ui_state.get("active_session_id") == sid:
                    state_patch["active_session_id"] = ""
                    state_patch["active_session_title"] = ""
                if ui_state.get("selected_session_id") == sid:
                    state_patch["selected_session_id"] = ""
                if state_patch:
                    _save_ui_state(state_patch)

            return json.dumps(
                {
                    "success": deleted_session or deleted_jobs > 0,
                    "deleted_session": deleted_session,
                    "deleted_jobs": deleted_jobs,
                },
                ensure_ascii=False,
            )
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] delete_session failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def clear_run_history(keep_active: bool = True) -> str:
        """Clear finished SparkleForge jobs and history sessions."""
        try:
            from src.sdk import clear_jobs
            from src.utils.sparkleforge_history import clear_history_sessions

            removed_jobs = await clear_jobs(keep_active=keep_active)
            removed_sessions = clear_history_sessions(keep_running=keep_active)
            _save_ui_state(
                {
                    "active_session_id": "",
                    "active_session_title": "",
                    "selected_session_id": "",
                }
            )
            return json.dumps(
                {
                    "success": True,
                    "removed_jobs": removed_jobs,
                    "removed_sessions": removed_sessions,
                },
                ensure_ascii=False,
            )
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] clear_run_history failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def nightwelding_status() -> str:
        """List Nightwelding auto-fix items this machine has tracked."""
        try:
            from src.core.nightwelding.models import NightweldingQueue

            items = NightweldingQueue().list()
            return json.dumps([item.to_dict() for item in items], ensure_ascii=False)
        except Exception as e:
            logger.error(
                "[SparkleForgeMCPServer] nightwelding_status failed: %s", e, exc_info=True
            )
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def search_skills(query: str) -> str:
        """Search the skill marketplace's local share directory."""
        try:
            results = _skill_share_backend().search(query)
            return json.dumps(results, ensure_ascii=False)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] search_skills failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def get_skill(skill_id: str) -> str:
        """Get one published skill's manifest by name from the local share directory."""
        try:
            manifest = _skill_share_backend().read_manifest(skill_id)
            if manifest is None:
                return json.dumps(
                    {"success": False, "error": f"skill '{skill_id}' not found"},
                    ensure_ascii=False,
                )
            payload = manifest.to_dict()
            payload["code"] = manifest.code
            return json.dumps(payload, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] get_skill failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)


def run():
    """Run the SparkleForge MCP server (stdio transport)."""
    if mcp is None:
        raise RuntimeError(
            "fastmcp is not installed; cannot run the SparkleForge MCP server. "
            "Install with: pip install fastmcp"
        )
    mcp.run(show_banner=False)


if __name__ == "__main__":
    run()
