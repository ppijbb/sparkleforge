"""SparkleForge MCP Server (Anvil Phase B-1, extended #1551).

Exposes SparkleForge itself as an MCP server, so an external MCP client
(e.g. a separate Claude Code session, Codex, Claude Desktop -- see the
top-level ``.mcp.json`` or the Claude Code plugin manifest at
``.claude-plugin/plugin.json``) can drive SparkleForge's distinctive
capabilities as tool calls instead of shelling out to the
``sparkleforge``/``sparkle`` CLI.

Tools:
- ``run_task``: blocking one-shot -- runs a request and waits for the result.
  Thin wrapper around ``src.sdk.run()``.
- ``start_research`` / ``get_report``: non-blocking job model for anything
  that might take longer than an MCP client's request timeout. Thin wrapper
  around ``src.sdk.submit_job()`` / ``get_job_status()`` / ``get_report()``
  (the same durable-to-restart job registry ``src/web/status_api.py`` uses,
  see #1654).
- ``nightwelding_status``: lists tracked Nightwelding auto-fix items
  (``src/core/nightwelding/models.py``'s local queue).
- ``search_skills`` / ``get_skill``: query the skill marketplace's local
  share directory (``src/core/anvil/skill_marketplace.py``).

Every tool returns a JSON string and never raises: a failure comes back as
``{"success": false, "error": "..."}`` (or a tool-specific not-found shape),
so MCP clients always get a structured response.
"""

import json
import logging
import os

try:
    from fastmcp import FastMCP

    FASTMCP_AVAILABLE = True
except ImportError:
    FASTMCP_AVAILABLE = False
    FastMCP = None

logger = logging.getLogger(__name__)

mcp = FastMCP("sparkleforge") if FASTMCP_AVAILABLE else None

_DEFAULT_SKILL_SHARE_DIR = os.path.expanduser("~/.sparkleforge/skill_marketplace")


def _skill_share_backend():
    from src.core.anvil.skill_marketplace import LocalSkillShareBackend

    share_dir = os.environ.get("SPARKLEFORGE_SKILL_MARKETPLACE_DIR", _DEFAULT_SKILL_SHARE_DIR)
    return LocalSkillShareBackend(share_dir)


if mcp is not None:

    _BOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline';">
<title>SparkleForge Swarm Board</title>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 16px; background: var(--vscode-editor-background, #1e1e1e); color: var(--vscode-editor-foreground, #d4d4d4); }
h2 { margin-top: 0; border-bottom: 1px solid #333; padding-bottom: 8px; }
.tab-bar { display: flex; gap: 8px; margin-bottom: 16px; }
.tab-btn { background: #333; color: #fff; border: none; padding: 6px 12px; cursor: pointer; border-radius: 4px; }
.tab-btn.active { background: #007acc; }
.card { background: #252526; border: 1px solid #3c3c3c; border-radius: 6px; padding: 12px; margin-bottom: 12px; }
.badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: bold; }
.badge.working { background: #264f78; color: #9cdcfe; }
.badge.waiting, .badge.input_required { background: #b58900; color: #fff; }
.badge.completed { background: #0e639c; color: #fff; }
.badge.failed { background: #f14c4c; color: #fff; }
button.action-btn { background: #0e639c; color: white; border: none; padding: 4px 8px; border-radius: 3px; cursor: pointer; margin-right: 4px; }
button.action-btn:hover { background: #1177bb; }
</style>
</head>
<body>
<h2>SparkleForge Swarm Control Board</h2>
<div class="tab-bar">
  <button class="tab-btn active" onclick="switchTab('roster')">Swarm & Roster</button>
  <button class="tab-btn" onclick="switchTab('feed')">Feed & Inbox</button>
  <button class="tab-btn" onclick="switchTab('nightwelding')">Nightwelding</button>
</div>
<div id="tab-roster">
  <div class="card" id="roster-content">Loading roster...</div>
</div>
<div id="tab-feed" style="display:none;">
  <div class="card" id="feed-content">Loading feed...</div>
</div>
<div id="tab-nightwelding" style="display:none;">
  <div class="card" id="nightwelding-content">Loading nightwelding...</div>
</div>
<script>
function switchTab(tab) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  event.target.classList.add('active');
  document.getElementById('tab-roster').style.display = tab === 'roster' ? 'block' : 'none';
  document.getElementById('tab-feed').style.display = tab === 'feed' ? 'block' : 'none';
  document.getElementById('tab-nightwelding').style.display = tab === 'nightwelding' ? 'block' : 'none';
}
async function refreshSnapshot() {
  try {
    const res = await new Promise((resolve, reject) => {
      const id = Math.floor(Math.random() * 100000);
      const handler = (event) => {
        if (event.data && event.data.id === id) {
          window.removeEventListener("message", handler);
          resolve(event.data);
        }
      };
      window.addEventListener("message", handler);
      window.parent.postMessage({ jsonrpc: "2.0", method: "tools/call", params: { name: "board_snapshot", arguments: {} }, id: id }, "*");
      setTimeout(() => {
        window.removeEventListener("message", handler);
        reject(new Error("timeout"));
      }, 5000);
    });
    if (res && res.result) {
      let data = res.result;
      if (typeof data === "string") {
        try { data = JSON.parse(data); } catch(e){}
      }
      if (data && data.structuredContent) {
        data = data.structuredContent;
      }
      renderSnapshot(data);
    }
  } catch (e) {
    console.error("Failed to refresh snapshot", e);
  }
}
async function callTool(name, args) {
  try {
    const id = Math.floor(Math.random() * 100000);
    await new Promise((resolve, reject) => {
      const handler = (event) => {
        if (event.data && event.data.id === id) {
          window.removeEventListener("message", handler);
          resolve(event.data);
        }
      };
      window.addEventListener("message", handler);
      window.parent.postMessage({ jsonrpc: "2.0", method: "tools/call", params: { name: name, arguments: args }, id: id }, "*");
      setTimeout(() => {
        window.removeEventListener("message", handler);
        reject(new Error("timeout"));
      }, 5000);
    });
    refreshSnapshot();
  } catch (e) {
    console.error("Tool call failed", name, e);
  }
}
function renderSnapshot(data) {
  const rosterDiv = document.getElementById('roster-content');
  const feedDiv = document.getElementById('feed-content');
  const nwDiv = document.getElementById('nightwelding-content');
  
  let workersHtml = '<h3>Workers & Swarm</h3><ul>';
  (data.workers || []).forEach(w => {
    workersHtml += `<li><strong>${w.name}</strong>: <span class="badge ${w.status}">${w.status}</span></li>`;
  });
  workersHtml += '</ul>';
  rosterDiv.innerHTML = workersHtml;

  let jobsHtml = '<h3>Jobs & Tasks</h3>';
  if (!data.jobs || data.jobs.length === 0) {
    jobsHtml += '<p>No active tasks in inbox.</p>';
  } else {
    jobsHtml += '<ul>';
    data.jobs.forEach(j => {
      jobsHtml += `<li>[${j.job_id}] <strong>${j.topic || j.prompt || 'Job'}</strong> - <span class="badge ${j.status}">${j.status}</span>`;
      if (j.status === 'running' || j.status === 'pending') {
        jobsHtml += ` <button class="action-btn" onclick="callTool('cancel_task', {job_id: '${j.job_id}'})">Cancel</button>`;
      }
      jobsHtml += '</li>';
    });
    jobsHtml += '</ul>';
  }
  feedDiv.innerHTML = jobsHtml;

  let nwHtml = '<h3>Nightwelding Queue</h3>';
  if (!data.nightwelding || data.nightwelding.length === 0) {
    nwHtml += '<p>Nightwelding queue idle.</p>';
  } else {
    nwHtml += '<ul>';
    data.nightwelding.forEach(n => {
      nwHtml += `<li>Issue #${n.issue_number}: <span class="badge ${n.status}">${n.status}</span> (${n.branch || 'main'})</li>`;
    });
    nwHtml += '</ul>';
  }
  nwDiv.innerHTML = nwHtml;
}
document.addEventListener("DOMContentLoaded", () => {
  refreshSnapshot();
  setInterval(refreshSnapshot, 10000);
});
</script>
</body>
</html>"""

    if hasattr(mcp, "resource"):
        @mcp.resource("ui://sparkleforge/board.html", mime_type="text/html;profile=mcp-app")
        def get_board_resource() -> str:
            """SparkleForge Swarm & Task Control Board UI."""
            return _BOARD_HTML

    @mcp.tool(
        description="Open SparkleForge Swarm Control Board UI",
        meta={
            "ui": {"resourceUri": "ui://sparkleforge/board.html"},
            "com.google.antigravity/ui": {
                "entrypoints": [
                    {"type": "aux_pane", "title": "SparkleForge"},
                    {"type": "global", "title": "SparkleForge"},
                ]
            },
        }
    )
    async def open_board(args: dict | None = None) -> dict:
        """Open the interactive board UI and return board snapshot summary."""
        from src.sdk import list_jobs
        snapshot = {"status": "ok", "workers": [{"name": "coordinator", "status": "working"}], "jobs": list_jobs()}
        return {
            "content": [{"type": "text", "text": json.dumps(snapshot, ensure_ascii=False)}],
            "structuredContent": snapshot,
        }

    @mcp.tool(app={"visibility": ["app"]})
    async def board_snapshot() -> dict:
        """Get live swarm roster and task snapshot for the board UI."""
        from src.core.nightwelding.models import NightweldingQueue
        from src.sdk import list_jobs
        try:
            nw_items = [item.to_dict() for item in NightweldingQueue().list()]
        except Exception:
            nw_items = []
        payload = {
            "workers": [{"name": "coordinator", "status": "working"}],
            "jobs": list_jobs(),
            "nightwelding": nw_items,
        }
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "structuredContent": payload,
        }

    @mcp.tool(app={"visibility": ["app"]})
    async def steer_task(job_id: str, action: str, message: str = "") -> str:
        """Steer, approve, or reject a paused task."""
        try:
            from src.sdk import steer_job
            success = await steer_job(job_id, action, message)
            return json.dumps({"success": success, "job_id": job_id, "action": action}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool(app={"visibility": ["app", "model"]})
    async def cancel_task(job_id: str) -> str:
        """Cancel an active task or job."""
        try:
            from src.sdk import cancel_job
            success = await cancel_job(job_id)
            if not success:
                return json.dumps({"success": False, "error": f"Job {job_id} not active or not found."}, ensure_ascii=False)
            return json.dumps({"success": True, "job_id": job_id}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def run_task(prompt: str) -> str:
        """Run a SparkleForge research/coworker request and return its result.

        Runs the same code path as ``sparkleforge run "<prompt>"``, in-process
        (see ``src/sdk.py``). Blocks until finished -- for anything that might
        run long, prefer ``start_research``/``get_report`` instead. Returns a
        JSON string; on failure, a JSON object with ``success: false`` and an
        ``error`` field instead of raising, so MCP clients always get a
        structured response.
        """
        from src.sdk import run

        try:
            result = await run(prompt)
            return json.dumps(result, ensure_ascii=False, default=str)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] run_task failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def start_research(query: str) -> str:
        """Submit a SparkleForge research/coworker request and return immediately.

        Returns ``{"job_id": "..."}``; poll ``get_report(job_id)`` for status
        and the eventual result. Use this instead of ``run_task`` for anything
        that might exceed an MCP client's request timeout.
        """
        from src.sdk import submit_job

        try:
            job_id = await submit_job(query)
            return json.dumps({"job_id": job_id}, ensure_ascii=False)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] start_research failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def get_report(job_id: str) -> str:
        """Get the status of (and, once finished, the report from) a job
        started with ``start_research``.

        Always returns ``{"job_id", "status"}``; adds ``"result"`` once
        ``status`` is ``"completed"``, or ``"error"`` if ``"failed"``. A
        ``job_id`` that was never submitted here returns
        ``{"success": false, "error": "..."}``.
        """
        from src.sdk import get_job_status
        from src.sdk import get_report as sdk_get_report

        try:
            status = await get_job_status(job_id)
        except ValueError as e:
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] get_report failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

        payload = {"job_id": job_id, "status": status.status}
        if status.status == "completed":
            payload["result"] = await sdk_get_report(job_id)
        elif status.status == "failed":
            payload["error"] = status.error
        return json.dumps(payload, ensure_ascii=False, default=str)

    @mcp.tool()
    async def nightwelding_status() -> str:
        """List Nightwelding auto-fix items this machine has tracked.

        Each item: issue_number, status (queued/writing_test/red/implementing/
        green/draft_opened/failed), branch, pr_url, failure_reason, updated_at.
        Local to this machine's ``~/.sparkleforge/nightwelding/queue.json`` --
        not a live query against GitHub.
        """
        try:
            from src.core.nightwelding.models import NightweldingQueue

            items = NightweldingQueue().list()
            return json.dumps([item.to_dict() for item in items], ensure_ascii=False)
        except Exception as e:
            logger.error(
                "[SparkleForgeMCPServer] nightwelding_status failed: %s", e, exc_info=True
            )
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def search_skills(query: str) -> str:
        """Search the skill marketplace's local share directory.

        Returns a JSON list of ``{"name", "description", "score"}``, best
        match first. Empty list if nothing has been published there yet.
        """
        try:
            results = _skill_share_backend().search(query)
            return json.dumps(results, ensure_ascii=False)
        except Exception as e:
            logger.error("[SparkleForgeMCPServer] search_skills failed: %s", e, exc_info=True)
            return json.dumps({"success": False, "error": str(e)}, ensure_ascii=False)

    @mcp.tool()
    async def get_skill(skill_id: str) -> str:
        """Get one published skill's manifest (name, description, code, metadata)
        by name from the skill marketplace's local share directory.

        Returns ``{"success": false, "error": "..."}`` if no skill with that
        name has been published there.
        """
        try:
            manifest = _skill_share_backend().read_manifest(skill_id)
            if manifest is None:
                return json.dumps(
                    {"success": False, "error": f"skill '{skill_id}' not found"},
                    ensure_ascii=False,
                )
            # to_dict() deliberately omits raw code (only its sha256) -- the
            # on-disk bundle format (LocalSkillShareBackend.publish()) adds it
            # back explicitly; mirror that here so get_skill returns the code.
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
