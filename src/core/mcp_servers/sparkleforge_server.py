"""SparkleForge MCP Server (Anvil Phase B-1, extended #1551, #2122).

Exposes SparkleForge as an MCP server and SEP-1865 MCP App Control Board so
external MCP clients (Antigravity, Claude Code, Codex, Claude Desktop) can
drive SparkleForge's capabilities as tool calls and render a live interactive
control pane (`ui://sparkleforge/board.html`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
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

_GITHUB_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_GITHUB_CACHE_TTL_SECONDS = 30.0


def _skill_share_backend():
    from src.core.anvil.skill_marketplace import LocalSkillShareBackend

    share_dir = os.environ.get("SPARKLEFORGE_SKILL_MARKETPLACE_DIR", _DEFAULT_SKILL_SHARE_DIR)
    return LocalSkillShareBackend(share_dir)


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

    try:
        for item in _skill_share_backend().search(""):
            sname = str(item.get("name") or "")
            if sname and sname not in seen:
                seen.add(sname)
                manifest = _skill_share_backend().read_manifest(sname)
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
        logger.warning("[SparkleForgeMCPServer] Failed to discover skills from marketplace backend: %s", e)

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
    if _GITHUB_CACHE["data"] is not None and (now - float(_GITHUB_CACHE["ts"])) < _GITHUB_CACHE_TTL_SECONDS:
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

    _GITHUB_CACHE["ts"] = now
    _GITHUB_CACHE["data"] = summary
    return summary


async def _collect_board_snapshot() -> dict[str, Any]:
    from src.core.cli_agents.sparkle_llm_agent import DEFAULT_MODEL, _primary_provider
    from src.core.nightwelding.models import NightweldingQueue
    from src.sdk import list_jobs

    try:
        jobs = list_jobs()
        jobs = sorted(jobs, key=lambda j: str(j.get("submitted_at") or ""), reverse=True)[:30]
    except Exception:
        jobs = []

    try:
        nw_items = [item.to_dict() for item in NightweldingQueue().list()][:25]
    except Exception:
        nw_items = []

    skills = _discover_all_skills()
    primary = _primary_provider()
    active_model = os.environ.get("SPARKLE_LLM_MODEL_PATH") or (
        "free/openai (zero-key)" if primary == "free" else DEFAULT_MODEL
    )
    active_jobs = sum(1 for j in jobs if j.get("status") in ("running", "pending"))

    gh_summary = await asyncio.to_thread(_fetch_github_summary_sync)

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
            "name": "nightwelding_queue",
            "status": "ready",
            "detail": f"{len(nw_items)} local record(s)",
        },
    ]

    return {
        "status": "ok",
        "runtime": {
            "primary_provider": primary,
            "model": active_model,
            "active_jobs": active_jobs,
        },
        "workers": workers,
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
            "content": [{"type": "text", "text": json.dumps(snapshot, ensure_ascii=False, default=str)}],
            "structuredContent": snapshot,
        }

    @mcp.tool(meta=_APP_ONLY_META)
    async def board_snapshot() -> dict:
        """Get live swarm roster, jobs, Nightwelding, skills, and GitHub snapshot for the board UI."""
        payload = await _collect_board_snapshot()
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False, default=str)}],
            "structuredContent": payload,
        }

    @mcp.tool(meta=_APP_ONLY_META)
    async def steer_task(job_id: str, action: str, message: str = "") -> str:
        """Steer, approve, or reject a paused task."""
        try:
            from src.sdk import steer_job

            success = await steer_job(job_id, action, message)
            return json.dumps({"success": success, "job_id": job_id, "action": action}, ensure_ascii=False)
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
    async def run_task(prompt: str) -> str:
        """Run a SparkleForge research/coworker request and return its result."""
        from src.sdk import run

        try:
            result = await run(prompt)
            return json.dumps(result, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] run_task failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(meta=_APP_AND_MODEL_META)
    async def start_research(query: str) -> str:
        """Submit a SparkleForge research/coworker request and return immediately."""
        from src.sdk import submit_job

        try:
            job_id = await submit_job(query)
            return json.dumps({"job_id": job_id}, ensure_ascii=False)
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
        if status.status == "completed":
            payload["result"] = await sdk_get_report(job_id)
        elif status.status == "failed":
            payload["error"] = status.error
        return json.dumps(payload, ensure_ascii=False, default=str)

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
