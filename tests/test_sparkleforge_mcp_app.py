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
async def test_open_board_and_tools(monkeypatch, tmp_path):
    monkeypatch.setenv("SPARKLEFORGE_BOARD_SKIP_GH", "1")
    monkeypatch.setattr("src.sdk._JOB_STORE_PATH", tmp_path / "jobs.json")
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


@pytest.mark.asyncio
async def test_mcp_board_session_and_history_tools(monkeypatch, tmp_path):
    monkeypatch.setenv("SPARKLEFORGE_BOARD_SKIP_GH", "1")
    from unittest.mock import patch

    from src import sdk
    from src.core import researcher_config
    from src.core.mcp_servers import sparkleforge_server

    if sparkleforge_server.mcp is None:
        pytest.skip("FastMCP not installed")

    monkeypatch.setattr(sdk, "_JOB_STORE_PATH", tmp_path / "mcp_sdk_jobs.json")
    monkeypatch.setattr(researcher_config, "config", object())
    sdk._jobs.clear()
    sdk._job_tasks.clear()

    with patch("src.core.autonomous_orchestrator.AutonomousOrchestrator") as MockOrch:
        async def fake_execute(prompt, context=None, objective_id=None, **_kwargs):
            return {"final_report": f"Answer: {prompt}"}

        MockOrch.return_value.execute = fake_execute

        start_raw = await sparkleforge_server.start_research("한화시스템 주가 전망은?")
        j1 = json.loads(start_raw)["job_id"]
        for _ in range(50):
            rep1 = json.loads(await sparkleforge_server.get_report(j1))
            if rep1["status"] == "completed":
                break
            await asyncio.sleep(0.01)

        sid = rep1["session_id"]
        assert sid

        # Save UI state and verify board_snapshot restores it across conversation switches
        await sparkleforge_server.save_board_ui_state(
            active_tab="sessions",
            active_session_id=sid,
            active_session_title="한화시스템 주가 전망은?",
            selected_session_id=sid,
        )
        snap = (await sparkleforge_server.board_snapshot())["structuredContent"]
        assert snap["generated_at"] > 0
        assert snap["ui_state"]["active_tab"] == "sessions"
        assert snap["ui_state"]["active_session_id"] == sid
        assert snap["selected_session_detail"]["session_id"] == sid

        # Continue same session
        cont_raw = await sparkleforge_server.continue_session(sid, "수주 잔고 추이도 알려줘")
        cont = json.loads(cont_raw)
        assert cont["success"] is True
        assert cont["session_id"] == sid
        j2 = cont["job_id"]
        for _ in range(50):
            rep2 = json.loads(await sparkleforge_server.get_report(j2))
            if rep2["status"] == "completed":
                break
            await asyncio.sleep(0.01)

        detail = json.loads(await sparkleforge_server.get_session_detail(sid))
        assert detail["turn_count"] == 2
        user_msgs = [e["content"] for e in detail["events"] if e["role"] == "user"]
        assert user_msgs == ["한화시스템 주가 전망은?", "수주 잔고 추이도 알려줘"]

        # Delete session & clear history
        del_res = json.loads(await sparkleforge_server.delete_session(session_id=sid))
        assert del_res["success"] is True
        sessions_after = json.loads(await sparkleforge_server.list_sessions())
        assert all(s["session_id"] != sid for s in sessions_after)


@pytest.mark.asyncio
async def test_board_snapshot_is_fast_and_nonblocking(monkeypatch):
    import sys
    import time

    from src.core.mcp_servers import sparkleforge_server

    # Even if GitHub refresh is slow (e.g. 2s), board_snapshot must return immediately (<0.5s)
    # without dragging in heavy cli_agents / onnxruntime imports.
    def slow_gh():
        time.sleep(2.0)
        return {"repo": "ppijbb/sparkleforge", "counts": {"open_prs": 5, "open_issues": 10}, "open_prs": [], "recent_runs": []}

    monkeypatch.delenv("SPARKLEFORGE_BOARD_SKIP_GH", raising=False)
    monkeypatch.setattr(sparkleforge_server, "_fetch_github_summary_sync", slow_gh)
    sparkleforge_server._GITHUB_CACHE.update({"ts": 0.0, "data": None, "refreshing": False})
    sys.modules.pop("src.core.cli_agents.sparkle_llm_agent", None)

    t0 = time.perf_counter()
    res = await sparkleforge_server.board_snapshot()
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.8, f"board_snapshot blocked for {elapsed:.2f}s"
    assert "workers" in res["structuredContent"]
    assert "src.core.cli_agents.sparkle_llm_agent" not in sys.modules
    html = sparkleforge_server.get_board_resource()
    assert "Reconnecting to local MCP server" in html
