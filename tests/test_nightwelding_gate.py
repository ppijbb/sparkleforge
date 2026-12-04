"""Unit tests for src/core/nightwelding/gate.py's scope guard, eligibility, and retry loop."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from src.core.nightwelding.gate import (
    _collect_relevant_file_excerpts,
    _touched_test_files,
    is_reproducible_bug_eligible,
    write_reproduction_test,
)


def _init_repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "conftest.py").write_text("# fixtures\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "chore: initial commit"], cwd=tmp_path, check=True)
    return tmp_path


def test_guard_accepts_isolated_repro_test(tmp_path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "tests" / "test_repro_issue_1.py").write_text("def test_x():\n    assert False\n", encoding="utf-8")

    all_ok, touched = _touched_test_files(repo)

    assert all_ok is True
    assert touched == ["tests/test_repro_issue_1.py"]


def test_guard_rejects_conftest_edit(tmp_path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "tests" / "conftest.py").write_text("# fixtures\n# modified\n", encoding="utf-8")
    (repo / "tests" / "test_repro_issue_1.py").write_text("def test_x():\n    assert False\n", encoding="utf-8")

    all_ok, touched = _touched_test_files(repo)

    assert all_ok is False
    assert "tests/conftest.py" in touched


def test_guard_rejects_benchmark_subdir(tmp_path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "tests" / "benchmark").mkdir()
    (repo / "tests" / "benchmark" / "test_helper.py").write_text("def test_x():\n    pass\n", encoding="utf-8")

    all_ok, touched = _touched_test_files(repo)

    assert all_ok is False
    assert "tests/benchmark/test_helper.py" in touched


def test_guard_rejects_src_edit(tmp_path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "src" / "sneaky_fix.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests" / "test_repro_issue_1.py").write_text("def test_x():\n    assert False\n", encoding="utf-8")

    all_ok, touched = _touched_test_files(repo)

    assert all_ok is False
    assert "src/sneaky_fix.py" in touched


def test_guard_ignores_sparkleforge_patch_scratch_file(tmp_path) -> None:
    repo = _init_repo(tmp_path)
    (repo / "tests" / "test_repro_issue_1.py").write_text("def test_x():\n    assert False\n", encoding="utf-8")
    (repo / "sparkleforge.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")

    all_ok, touched = _touched_test_files(repo)

    assert all_ok is True
    assert touched == ["tests/test_repro_issue_1.py"]


def test_docs_issues_are_skipped_as_non_reproducible() -> None:
    eligible, reason = is_reproducible_bug_eligible("# docs(mcp): update docs/hosted_mcp.md\n\nBody")
    assert eligible is False
    assert "documentation/planning" in reason


def test_collect_relevant_file_excerpts_includes_mentioned_file(tmp_path) -> None:
    repo = _init_repo(tmp_path)
    excerpts = _collect_relevant_file_excerpts("Bug in `src/calc.py` add function.", repo)
    assert "### src/calc.py" in excerpts
    assert "def add(a, b):" in excerpts


@pytest.mark.asyncio
async def test_write_reproduction_test_retries_after_collection_error_and_recovers(
    tmp_path, monkeypatch
) -> None:
    repo = _init_repo(tmp_path)

    bad_diff = (
        "diff --git a/tests/test_repro_calc.py b/tests/test_repro_calc.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_repro_calc.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from src.calc import nonexistent_symbol\n"
        "+\n"
        "+def test_add():\n"
        "+    assert nonexistent_symbol(2, 3) == 5\n"
    )
    good_red_diff = (
        "diff --git a/tests/test_repro_calc.py b/tests/test_repro_calc.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/tests/test_repro_calc.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+from src.calc import add\n"
        "+\n"
        "+def test_add():\n"
        "+    assert add(2, 3) == 5\n"
    )

    prompts_seen: list[str] = []
    responses = [bad_diff, good_red_diff]

    class _FakeAgent:
        async def execute_query(self, prompt: str, **kwargs):
            prompts_seen.append(prompt)
            text = responses.pop(0)
            return {"success": True, "response": f"```diff\n{text}```"}

    monkeypatch.setattr("src.core.nightwelding.gate.SparkleLLMAgent", _FakeAgent)

    res = await write_reproduction_test("# fix: broken add in `src/calc.py`", repo_root=repo)
    assert res.success is True
    assert res.test_files == ["tests/test_repro_calc.py"]
    assert len(prompts_seen) == 2
    assert "def add(a, b):" in prompts_seen[0]
    assert "nonexistent_symbol" in prompts_seen[1]
