"""Reproduce-first gate: write a failing test before any fix is attempted.

Nightwelding's core safety property: an implementation attempt only begins once
a test exists that demonstrably fails against the current repository, and a
PR only opens once that same test demonstrably passes. This module owns the
"must fail first" half; src/core/nightwelding/implement.py owns the "must pass
after" half.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from src.core import patch_ops
from src.core.cli_agents.sparkle_llm_agent import SparkleLLMAgent

REPRO_TEST_PATTERN = re.compile(r"^tests/(?:[^/]+/)*test_[^/]+\.py$")

# Cheap pre-qualification before spending a full reproduce cycle.
# Planning/design/docs issues are not failing-pytest bugs and must skip
# Python reproduction-test generation.
NON_REPRODUCIBLE_TITLE_PREFIXES = (
    "planning:",
    "design:",
    "rfc:",
    "spike:",
    "docs:",
    "docs(",
    "chore(docs",
)

_IGNORED_RUNTIME_FILES = {"sparkleforge.patch"}

_MAX_WRITE_ATTEMPTS = 3
_COLLECT_TIMEOUT_SECONDS = 120
_PYTEST_TIMEOUT_SECONDS = 300
_MAX_CONTEXT_FILES = 5
_MAX_CHARS_PER_CONTEXT_FILE = 3_500


@dataclass
class ReproResult:
    success: bool
    test_files: List[str] = field(default_factory=list)
    red_output: str = ""
    reason: str = ""


def _collect_relevant_file_excerpts(issue_context: str, repo_root: Path) -> str:
    """Read bounded excerpts of repository files mentioned in `issue_context` so
    the LLM sees real module paths, class names, and function signatures when
    writing imports for a reproduction test.
    """
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    tracked = [p.strip() for p in proc.stdout.splitlines() if p.strip()]
    if not tracked:
        return ""

    matched: list[str] = []
    for rel in tracked:
        name = Path(rel).name
        if rel in issue_context or (len(name) >= 6 and name in issue_context):
            matched.append(rel)
            if len(matched) >= _MAX_CONTEXT_FILES:
                break

    excerpts: list[str] = []
    for rel in matched:
        fpath = repo_root / rel
        if not fpath.is_file():
            continue
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        snippet = content[:_MAX_CHARS_PER_CONTEXT_FILE]
        if len(content) > _MAX_CHARS_PER_CONTEXT_FILE:
            snippet += "\n... (truncated)"
        excerpts.append(f"### {rel}\n```\n{snippet}\n```")
    return "\n\n".join(excerpts)


def _reset_worktree(repo_root: Path) -> None:
    """Revert uncommitted edits and remove untracked files in the worktree before retrying."""
    subprocess.run(
        ["git", "reset", "--hard", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    subprocess.run(
        ["git", "clean", "-fd"],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )


def _repro_prompt(
    issue_context: str,
    snapshot: str,
    status: str,
    file_excerpts: str = "",
    extra_context: str = "",
) -> str:
    excerpts_block = (
        f"\n\nRelevant repository file excerpts (use exact module/symbol names from here):\n{file_excerpts}"
        if file_excerpts
        else ""
    )
    return f"""
You are an autonomous coding agent writing a minimal pytest reproduction test.

Your ONLY task is to prove the bug described below is real by writing a focused test that fails today.

Rules:
- Add or modify ONLY test file(s) matching the path pattern `tests/test_*.py`
  (under tests/, including subdirectories like tests/unit/ or tests/integration/).
- Do NOT create, modify, or touch `tests/conftest.py`, anything under
  `tests/benchmark/`, anything under `tests/baselines/`, or any file outside
  `tests/`.
- Verify every `import` statement against the repository snapshot and file excerpts below so `pytest --collect-only` succeeds cleanly without ImportError or SyntaxError.
- The test must FAIL on assertion against the current unpatched code, and PASS once the bug is fixed.
- Do NOT implement the fix itself.
- Output ONLY a unified diff. No prose.
- CRITICAL: Always emit diffs in `git diff` format with `a/`/`b/` prefixes:
    diff --git a/path/to/file b/path/to/file
    --- a/path/to/file
    +++ b/path/to/file

Repository snapshot:
{snapshot}{excerpts_block}

Current git status:
{status}

Issue context:
{issue_context}

Additional context from a previous failed attempt:
{extra_context or "None"}
""".strip()


def _touched_test_files(repo_root: Path) -> tuple[bool, List[str]]:
    """Return (all_paths_are_isolated_repro_tests, touched_paths)."""
    proc = subprocess.run(
        ["git", "status", "--porcelain", "-z", "--untracked-files=all"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    touched: List[str] = []
    all_ok = True
    for entry in proc.stdout.split("\0"):
        if not entry:
            continue
        path = entry[3:] if len(entry) > 3 else ""
        if not path or path in _IGNORED_RUNTIME_FILES:
            continue
        if (
            path.endswith((".orig", ".rej", ".pyc"))
            or "/__pycache__/" in f"/{path}"
            or path.startswith(".pytest_cache/")
        ):
            continue
        touched.append(path)
        if not REPRO_TEST_PATTERN.match(path) or path.startswith(
            ("tests/benchmark/", "tests/baselines/")
        ):
            all_ok = False
    return all_ok, touched


def _validate_repro_diff_schema(diff: str) -> tuple[bool, str]:
    """Validate the synthetic schema of a reproduction-test diff."""
    if not diff or not diff.strip():
        return False, "Reproduction diff is empty."
    if "diff --git" not in diff:
        return False, "Reproduction diff is missing the 'diff --git' header."
    if "--- " not in diff or "+++ " not in diff:
        return False, "Reproduction diff is missing '--- '/'+++ ' file headers."
    if "a/" not in diff or "b/" not in diff:
        return False, "Reproduction diff must use 'a/'/'b/' path prefixes."
    return True, ""


def is_reproducible_bug_eligible(issue_context: str) -> tuple[bool, str]:
    """Cheap pre-qualification check before spending an LLM + pytest cycle."""
    title = ""
    for line in issue_context.splitlines():
        stripped = line.strip()
        if stripped:
            if stripped.startswith("# "):
                stripped = stripped[2:].strip()
            title = stripped
            break

    if title:
        lowered = title.lower()
        for prefix in NON_REPRODUCIBLE_TITLE_PREFIXES:
            if lowered.startswith(prefix):
                return (
                    False,
                    f"Issue title {title!r} looks like documentation/planning work, not a reproducible pytest bug. Skipping the reproduction step.",
                )

    lowered_body = issue_context.lower()
    if "this is a design" in lowered_body or "this is a planning" in lowered_body:
        return (
            False,
            "Issue is framed as design/planning work, not a failing-test bug. Skipping the reproduction step and routing to a human.",
        )

    return True, ""


async def write_reproduction_test(
    issue_context: str,
    repo_root: Path | None = None,
) -> ReproResult:
    repo_root = repo_root or Path.cwd()
    snapshot = patch_ops.repo_snapshot(cwd=repo_root)
    status = patch_ops.run(["git", "status", "--short"], cwd=repo_root).stdout
    file_excerpts = _collect_relevant_file_excerpts(issue_context, repo_root)

    agent = SparkleLLMAgent()
    extra_context = ""
    last_reason = ""
    last_output = ""
    last_touched: List[str] = []

    for _attempt in range(_MAX_WRITE_ATTEMPTS):
        prompt = _repro_prompt(
            issue_context,
            snapshot,
            status,
            file_excerpts=file_excerpts,
            extra_context=extra_context,
        )
        result = await agent.execute_query(
            prompt,
            system_message=(
                "You are a careful coding agent working against a real repository. "
                "Output ONLY a git-apply compatible unified diff that adds or modifies "
                "tests/test_*.py files (including subdirectories under tests/). No prose, no other files."
            ),
        )
        if not result.get("success"):
            last_reason = ""
            extra_context = (
                result.get("response") or result.get("error") or "SparkleForge LLM call failed"
            )
            continue

        diff = patch_ops.extract_diff(result.get("response", ""))
        if not diff.strip():
            last_reason = ""
            extra_context = (
                "Previous response did not contain an applicable diff. Regenerate a minimal "
                "diff that only adds/modifies tests/test_*.py files."
            )
            continue

        schema_ok, schema_reason = _validate_repro_diff_schema(diff)
        if not schema_ok:
            last_reason = ""
            extra_context = (
                f"Previous diff failed schema validation: {schema_reason}\n\n"
                "Regenerate a minimal diff that only adds/modifies tests/test_*.py files."
            )
            continue

        patch_path = repo_root / "sparkleforge.patch"
        patch_path.write_text(diff, encoding="utf-8")
        applied, err = patch_ops._apply_patch(patch_path, cwd=repo_root)
        if not applied:
            last_reason = ""
            _reset_worktree(repo_root)
            extra_context = (
                f"Previous diff failed to apply:\n{err}\n\n"
                "Regenerate a minimal diff that only adds/modifies tests/test_*.py files."
            )
            continue

        all_ok, touched = _touched_test_files(repo_root)
        last_touched = touched
        if not touched:
            last_reason = "Reproduction diff touched no files."
            _reset_worktree(repo_root)
            extra_context = "Previous diff touched no test files. Add a new `tests/test_*.py` file."
            continue
        if not all_ok:
            last_reason = f"Reproduction diff touched files outside the tests/test_*.py pattern: {touched}"
            _reset_worktree(repo_root)
            extra_context = (
                f"{last_reason}\nOnly touch files matching `tests/test_*.py`."
            )
            continue

        collect = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", *touched, "-q"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_COLLECT_TIMEOUT_SECONDS,
            check=False,
        )
        if collect.returncode != 0:
            last_reason = "Reproduction test broke test collection for the whole suite."
            last_output = (collect.stdout + collect.stderr)[-4000:]
            _reset_worktree(repo_root)
            extra_context = (
                "Previous reproduction test failed `pytest --collect-only` with an import "
                "or syntax error:\n"
                f"{last_output[-2500:]}\n\n"
                "Fix the imports/syntax using exact symbols from the repository excerpts "
                "and output a clean unified diff."
            )
            continue

        red = subprocess.run(
            [sys.executable, "-m", "pytest", *touched, "-q"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_PYTEST_TIMEOUT_SECONDS,
            check=False,
        )
        if red.returncode == 0:
            last_reason = (
                "Reproduction test passed against the current repository — the issue could not be reproduced."
            )
            last_output = (red.stdout + red.stderr)[-4000:]
            _reset_worktree(repo_root)
            extra_context = (
                "Previous reproduction test PASSED against the unpatched repository instead "
                "of failing red:\n"
                f"{last_output[-2000:]}\n\n"
                "Write a test whose assertion fails against the current buggy behavior and "
                "will pass once fixed."
            )
            continue

        return ReproResult(
            success=True,
            test_files=touched,
            red_output=(red.stdout + red.stderr)[-4000:],
        )

    return ReproResult(
        success=False,
        test_files=last_touched,
        reason=last_reason
        or f"SparkleForge could not produce an applicable reproduction-test diff after {_MAX_WRITE_ATTEMPTS} attempts.",
        red_output=last_output,
    )
