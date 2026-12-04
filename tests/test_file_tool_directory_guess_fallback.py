"""When a model guesses a directory name with a made-up extension (e.g. reads
"wal.rs" for the actual directory "wal/"), read_file must fall back to
listing the real directory instead of raising FileNotFoundError.

Regression for: coworker sessions on directory-per-module codebases (see
issue #1261) silently gave up on every such module and fabricated its
description from the name alone, because read_file's failure had no recovery
path and the model never retried with list_files.
"""

import pytest

from src.core.mcp_integration.executors.file import _execute_file_tool


@pytest.mark.asyncio
async def test_read_file_on_guessed_extension_falls_back_to_list_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module_dir = tmp_path / "wal"
    module_dir.mkdir()
    (module_dir / "segment.rs").write_text("pub struct Segment;")

    result = await _execute_file_tool("filesystem", {"operation": "read", "path": "wal.rs"})

    assert result.success
    assert result.data["directory"].endswith("wal")
    assert any(f["name"] == "segment.rs" for f in result.data["files"])


@pytest.mark.asyncio
async def test_read_file_still_fails_when_nothing_matches(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    result = await _execute_file_tool("filesystem", {"operation": "read", "path": "missing.rs"})

    assert not result.success
    assert "not found" in result.error.lower()


@pytest.mark.asyncio
async def test_filesystem_allows_tmp_scenario_workspaces_and_creates_parent_dirs(tmp_path):
    # Do NOT chdir into tmp_path -- simulates scenario runner spawning from repo root
    # while operating on a /tmp/sparkleforge_scenario_* directory (#2074).
    nested_report = tmp_path / "reports" / "cleanup_summary.md"
    junk_file = tmp_path / "junk" / "cache.tmp"
    junk_file.parent.mkdir(parents=True, exist_ok=True)
    junk_file.write_text("stale")

    list_res = await _execute_file_tool(
        "filesystem", {"operation": "ls", "path": str(tmp_path), "recursive": True}
    )
    assert list_res.success is True
    assert any(item["name"] == "cache.tmp" for item in list_res.data["files"])

    del_res = await _execute_file_tool("filesystem", {"operation": "rm", "path": str(junk_file)})
    assert del_res.success is True
    assert not junk_file.exists()

    write_res = await _execute_file_tool(
        "filesystem",
        {"path": str(nested_report), "content": "# Cleanup Report\nRemoved 1 junk file.\n"},
    )
    assert write_res.success is True
    assert nested_report.read_text(encoding="utf-8").startswith("# Cleanup Report")

    blocked_res = await _execute_file_tool("filesystem", {"operation": "read", "path": "/etc/shadow"})
    assert blocked_res.success is False
    assert "unsafe" in blocked_res.error.lower()
