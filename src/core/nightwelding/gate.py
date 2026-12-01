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
from typing import List, Optional

from src.core import patch_ops
from src.core.cli_agents.sparkle_llm_agent import SparkleLLMAgent

REPRO_TEST_PATTERN = re.compile(r"^tests/(?:[^/]+/)*test_[^/]+\.py$")

# Runtime scratch files this module (or patch_ops) writes to the working tree,

# Issue #579: cheap pre-qualification before spending a full reproduce cycle.
# Issue titles starting with these prefixes are design/planning work, not
# reproducible bugs, so nightwelding should skip them and route to a human.
NON_REPRODUCIBLE_TITLE_PREFIXES = ("planning:", "design:", "rfc:", "spike:", "docs:", "docs(")

# excluded when scanning `git status` for what the LLM's diff actually touched.
_IGNORED_RUNTIME_FILES = {"sparkleforge.patch"}

_MAX_WRITE_ATTEMPTS = 3
_COLLECT_TIMEOUT_SECONDS = 120
_PYTEST_TIMEOUT_SECONDS = 300


@dataclass
class ReproResult:
    success: bool
    test_files: List[str] = field(default_factory=list)
    red_output: str = ""
    reason: str = ""


def _repro_prompt(issue_context: str, snapshot: str, status: str, extra_context: str = "", relevant_snippets: str = "") -> str:
    return f"""
You are an autonomous coding agent editing the SparkleForge repository.

Your ONLY task is to prove the bug/missing-feature described below is real, by
writing a test that fails today.

Rules:
- Add or modify ONLY test file(s) matching the path pattern `tests/test_*.py`
  (under tests/, including subdirectories like tests/unit/ or tests/integration/).
- Do NOT create, modify, or touch `tests/conftest.py`, anything under
  `tests/benchmark/`, anything under `tests/baselines/`, or any file outside
  `tests/`.
- The test must currently FAIL against this repository as-is, and should PASS
  once the issue below is properly fixed.
- Do NOT implement the fix itself — only prove the problem exists.
- Output ONLY a unified diff. No prose.
- CRITICAL: Always emit diffs in `git diff` format with `a/`/`b/` prefixes:
    diff --git a/path/to/file b/path/to/file
    --- a/path/to/file
    +++ b/path/to/file

Repository snapshot:
{snapshot}

Current git status:
{status}

Issue context:
{issue_context}

Relevant file snippets inferred from issue context:
{relevant_snippets or "None"}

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
        if path.endswith((".orig", ".rej")):
            continue
        touched.append(path)
        if not REPRO_TEST_PATTERN.match(path):
            all_ok = False
    return all_ok, touched


def _validate_repro_diff_schema(diff: str) -> tuple[bool, str]:
    """Validate the synthetic schema of a reproduction-test diff (issue #917).

    Nightwelding's auto-fix pipeline was aborting on malformed LLM output that
    looked like a diff but was missing the `a/`/`b/` prefixes or the
    `--- `/`+++ ` headers. Reject those early with a clear reason instead of
    letting `git apply` produce an opaque failure deep in patch_ops.
    """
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
    """Cheap pre-qualification check (issue #579).

    Returns (eligible, reason). When not eligible, the caller should skip the
    expensive reproduction-test step and fail fast with `reason`.

    This is intentionally a conservative, low-cost classifier: it catches the
    obvious cases (planning/design titles, explicit non-bug labels) that would
    otherwise waste a full LLM + pytest cycle before being rejected.
    """
    # The issue_context is the issue markdown; the first non-empty line is the
    # "# <title>" header written by github_adapter.fetch_issue_context.
    title = ""
    for line in issue_context.splitlines():
        stripped = line.strip()
        if stripped:
            # Strip a leading "# " heading marker if present.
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
                    f"Issue title {title!r} looks like design/planning work, not a reproducible bug. Skipping the reproduction step and routing to a human.",
                )

    # Heuristic: issues whose body explicitly frames them as design/planning
    # proposals rather than failing-test bugs. Keep this narrow to avoid false
    # positives on ordinary bug reports that mention "design" in passing.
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

    relevant_snippets = ""
    try:
        all_paths = patch_ops.run(["git", "ls-files"], cwd=repo_root).stdout.splitlines()
        mentioned_files = []
        for line in issue_context.splitlines():
            words = line.replace("`", " ").replace("'", " ").replace('"', " ").split()
            for word in words:
                clean_word = word.strip(".,:;()[]{}")
                if clean_word in all_paths and clean_word not in mentioned_files:
                    mentioned_files.append(clean_word)
                elif any(clean_word.endswith(ext) for ext in (".py", ".md", ".yaml", ".yml", ".json", ".sh")) and clean_word not in mentioned_files:
                    matching = [p for p in all_paths if clean_word in p]
                    for m in matching:
                        if m not in mentioned_files:
                            mentioned_files.append(m)
        
        snippet_blocks = []
        for fpath in mentioned_files[:6]:
            full_path = repo_root / fpath
            if full_path.is_file():
                content = full_path.read_text(encoding="utf-8", errors="ignore")
                lines = content.splitlines()
                truncated = "\n".join(lines[:120])
                snippet_blocks.append(f"--- File: {fpath} ---\n{truncated}\n")
        if snippet_blocks:
            relevant_snippets = "\n".join(snippet_blocks)
    except Exception:
        pass

    agent = SparkleLLMAgent()
    extra_context = ""
    for attempt in range(_MAX_WRITE_ATTEMPTS):
        prompt = _repro_prompt(issue_context, snapshot, status, extra_context, relevant_snippets)
        result = await agent.execute_query(
            prompt,
            system_message=(
                "You are a careful coding agent working against a real repository. "
                "Output ONLY a git-apply compatible unified diff that adds or modifies "
                "tests/test_*.py files (including subdirectories under tests/). No prose, no other files."
            ),
        )
        if not result.get("success"):
            extra_context = result.get("response") or result.get("error") or "SparkleForge LLM call failed"
            continue

        diff = patch_ops.extract_diff(result.get("response", ""))
        if not diff.strip():
            extra_context = "Previous response did not contain an applicable diff. Regenerate a minimal diff that only adds/modifies tests/test_*.py files."
            continue

        schema_ok, schema_reason = _validate_repro_diff_schema(diff)
        if not schema_ok:
            extra_context = f"Previous diff failed schema validation: {schema_reason}\n\nRegenerate a minimal diff that only adds/modifies tests/test_*.py files."
            continue

        patch_path = repo_root / "sparkleforge.patch"
        patch_path.write_text(diff, encoding="utf-8")
        applied, err = patch_ops._apply_patch(patch_path, cwd=repo_root)
        if not applied:
            extra_context = f"Previous diff failed to apply:\n{err}\n\nRegenerate a minimal diff that only adds/modifies tests/test_*.py files."
            continue

        all_ok, touched = _touched_test_files(repo_root)
        if not touched:
            patch_ops.run(["git", "checkout", "."], cwd=repo_root)
            extra_context = "Previous reproduction diff touched no files. Regenerate a test file under tests/."
            continue
        if not all_ok:
            patch_ops.run(["git", "checkout", "."], cwd=repo_root)
            extra_context = f"Previous reproduction diff touched files outside the tests/test_*.py pattern: {touched}. Only touch tests/test_*.py files."
            continue

        collect = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "tests/", "-q"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=_COLLECT_TIMEOUT_SECONDS,
            check=False,
        )
        if collect.returncode != 0:
            coll_out = (collect.stdout + collect.stderr)[-4000:]
            patch_ops.run(["git", "checkout", "."], cwd=repo_root)
            extra_context = f"Previous reproduction test broke test collection with output:\n{coll_out}\n\nFix syntax or import errors in the test."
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
            red_out = (red.stdout + red.stderr)[-4000:]
            patch_ops.run(["git", "checkout", "."], cwd=repo_root)
            extra_context = f"Previous reproduction test passed against the current repository (it needs to fail red first):\n{red_out}\n\nWrite a test that actively fails against the unpatched code."
            continue

        return ReproResult(
            success=True,
            test_files=touched,
            red_output=(red.stdout + red.stderr)[-4000:],
        )
    else:
        return ReproResult(success=False, reason=f"SparkleForge could not produce a valid failing reproduction test after {_MAX_WRITE_ATTEMPTS} attempts.")
