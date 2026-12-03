import asyncio
import json

import pytest


@pytest.mark.asyncio
async def test_sparkleforge_mcp_app_components():
    try:
        from src.core.mcp_servers.sparkleforge_server import FASTMCP_AVAILABLE, mcp
    except ImportError:
        pytest.skip("sparkleforge_server or fastmcp not available")

    if not FASTMCP_AVAILABLE or mcp is None:
        pytest.skip("FastMCP not installed")

    tools_by_name = {t.name: t for t in await mcp.list_tools()}
    assert {"open_board", "cancel_task"}.issubset(tools_by_name)
    for app_only in ("board_snapshot", "steer_task"):
        if app_only in tools_by_name:
            assert (tools_by_name[app_only].meta or {}).get("ui", {}).get("visibility") == ["app"]

    resources = {str(r.uri) for r in await mcp.list_resources()}
    assert "ui://sparkleforge/board.html" in resources


@pytest.mark.asyncio
async def test_open_board_and_tools(monkeypatch):
    monkeypatch.setenv("SPARKLEFORGE_BOARD_SKIP_GH", "1")
    try:
        from src.core.mcp_servers.sparkleforge_server import (
            board_snapshot,
            cancel_task,
            get_board_resource,
            open_board,
            steer_task,
        )
        from src.sdk import _job_tasks, _jobs
    except ImportError:
        pytest.skip("MCP App tools not defined")

    html = get_board_resource()
    assert "ui/initialize" in html
    assert "ui/notifications/initialized" in html
    assert "SparkleForge Control Board" in html

    res = await open_board({})
    assert isinstance(res, dict)
    assert "content" in res
    assert "structuredContent" in res
    assert "nightwelding" in res["structuredContent"]
    assert "skills" in res["structuredContent"]
    assert "runtime" in res["structuredContent"]

    snap = await board_snapshot()
    assert isinstance(snap, dict)
    assert "workers" in snap["structuredContent"]
    assert "nightwelding" in snap["structuredContent"]

    job_id = "test_mcp_app_job"
    _jobs[job_id] = {"job_id": job_id, "status": "running", "topic": "test"}
    dummy_task = asyncio.create_task(asyncio.sleep(60))
    _job_tasks[job_id] = dummy_task
    try:
        steer_res = await steer_task(job_id, "approve", "Looks good")
        steer_data = json.loads(steer_res)
        assert steer_data.get("success") is True

        cancel_res = await cancel_task(job_id)
        cancel_data = json.loads(cancel_res)
        assert cancel_data.get("success") is True
    finally:
        dummy_task.cancel()
        _job_tasks.pop(job_id, None)
        _jobs.pop(job_id, None)
