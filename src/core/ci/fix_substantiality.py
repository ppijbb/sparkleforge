"""Whether an auto-fix diff substantially implements the issue it targets.

Consolidates two signals sparkleforge-auto-fix.yml previously computed
independently -- a bash heuristic, and a standalone script this replaces
(scripts/check_issue_scope_overlap.py):

1. Checklist/file-type/line-count heuristic (issue #511): unresolved
   acceptance-criteria checkboxes plus a diff that only touches trivial
   files (or is tiny) means "probably not done yet".
2. Issue-symbol/diff-overlap check (issue #521): catches diffs that touch
   real .py files with a handful of lines but implement none of the
   concrete symbols the issue names in backticks -- exactly how #509's
   first auto-fix attempt slipped past signal 1 alone.

Signal 2 can only push a "substantial" verdict from signal 1 down to
not-substantial (a confirmed scope mismatch overrides an optimistic
checklist reading); it never overrides a not-substantial verdict back up --
this mirrors the original bash's one-directional combination exactly.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from dataclasses import dataclass

BACKTICK_SPAN_RE = re.compile(r"`([^`]+)`")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./]{3,}")
_TRIVIAL_FILE_PATTERNS = (".github/workflows/*", "*.md", "docs/*")


def _looks_like_identifier(token: str) -> bool:
    """Filter out plain English words (e.g. 'role', 'task') that a backticked
    signature incidentally contains, keeping snake_case/dotted/CamelCase
    tokens and paths that are actually specific to the codebase.
    """
    if any(ch in token for ch in ("_", ".", "/")):
        return True
    if any(ch.isupper() for ch in token):
        return True
    return len(token) >= 8


def extract_mentioned_symbols(issue_text: str) -> set[str]:
    """Pull concrete identifier/path tokens out of an issue body's backticked spans."""
    found = set()
    for span_match in BACKTICK_SPAN_RE.finditer(issue_text):
        for tok_match in TOKEN_RE.finditer(span_match.group(1)):
            found.add(tok_match.group(0))
    return {s for s in found if _looks_like_identifier(s)}


def added_lines(diff_text: str) -> str:
    """Concatenate only the added-line content of a unified diff."""
    lines = []
    for line in diff_text.splitlines():
        if line.startswith("+++"):
            continue
        if line.startswith("+"):
            lines.append(line[1:])
    return "\n".join(lines)


def compute_scope_overlap(issue_text: str, diff_text: str) -> dict:
    """Return overlap stats between issue-mentioned symbols and the diff.

    `substantial` is None (no opinion) when the issue names no concrete
    symbols to check against -- callers should fall back to their other
    heuristics (file type, line count) in that case.
    """
    mentioned = extract_mentioned_symbols(issue_text)
    if not mentioned:
        return {"mentioned": [], "matched": [], "substantial": None}

    haystack = added_lines(diff_text)
    matched = {s for s in mentioned if s in haystack}

    # For multi-symbol issues (>=5 concrete identifiers/paths), matching only a single
    # incidental token (e.g. an env var name in a 3-line stub) is not substantial.
    min_matches = 2 if len(mentioned) >= 5 else 1
    return {
        "mentioned": sorted(mentioned),
        "matched": sorted(matched),
        "substantial": len(matched) >= min_matches,
    }


def count_unchecked(issue_text: str) -> int:
    return len(re.findall(r"^- \[ \]", issue_text, flags=re.MULTILINE))


def _is_trivial_file(path: str) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in _TRIVIAL_FILE_PATTERNS)


def compute_checklist_heuristic(unchecked: int, changed_files: list[str], changed_lines: int) -> bool:
    """Signal 1: unresolved checklist items + a diff that's only trivial
    files (or <=3 changed lines) means not substantial.
    """
    non_trivial_file = any(not _is_trivial_file(f) for f in changed_files if f)
    if unchecked > 0 and (not non_trivial_file or changed_lines <= 3):
        return False
    return True


@dataclass
class SubstantialityVerdict:
    substantial: bool
    reason: str
    unchecked: int


def _issue_targets_changed_trivial_files(
    issue_text: str, changed_files: list[str], changed_lines: int
) -> bool:
    """Return True when a meaningful (>3 line) diff directly modifies docs or
    workflow files that the issue explicitly targets.
    """
    if changed_lines <= 3 or not changed_files:
        return False
    lowered = issue_text.lstrip().lower()
    if lowered.startswith(("# docs", "# ci", "docs(", "docs:", "ci(", "ci:")):
        return True
    backticked = {m.group(1).strip() for m in BACKTICK_SPAN_RE.finditer(issue_text)}
    for path in changed_files:
        basename = path.rsplit("/", 1)[-1]
        if path in backticked or basename in backticked:
            return True
    return False


def _is_comment_line_for_path(path: str, line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    lower_path = path.lower()
    if lower_path.endswith((".md", ".markdown", ".html", ".htm")):
        return stripped.startswith("<!--") and stripped.endswith("-->")
    if lower_path.endswith((".py", ".sh", ".yml", ".yaml", ".toml")) and not stripped.startswith("#!"):
        return stripped.startswith("#")
    if lower_path.endswith((".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".cpp", ".h")):
        return stripped.startswith("//") or (
            stripped.startswith("/*") and stripped.endswith("*/")
        )
    return False


def _is_comment_only_diff(diff_text: str) -> bool:
    """Return True when the diff removes zero non-blank lines and only adds comments."""
    current_path = ""
    saw_added_non_blank = False
    in_html_block = False
    in_c_block = False

    for raw_line in diff_text.splitlines():
        if raw_line.startswith("+++ "):
            header = raw_line[4:].strip()
            current_path = header[2:] if header.startswith("b/") else header
            in_html_block = False
            in_c_block = False
            continue
        if raw_line.startswith("--- ") or raw_line.startswith("diff --git ") or raw_line.startswith("@@"):
            continue
        if raw_line.startswith("-"):
            if raw_line[1:].strip():
                return False
        elif raw_line.startswith("+"):
            content = raw_line[1:]
            stripped = content.strip()
            if not stripped:
                continue
            saw_added_non_blank = True
            lower_path = current_path.lower()

            if lower_path.endswith((".md", ".markdown", ".html", ".htm")):
                if in_html_block:
                    if "-->" in stripped:
                        in_html_block = False
                    continue
                if stripped.startswith("<!--"):
                    if "-->" not in stripped:
                        in_html_block = True
                    continue
            elif lower_path.endswith((".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".c", ".cpp", ".h")):
                if in_c_block:
                    if "*/" in stripped:
                        in_c_block = False
                    continue
                if stripped.startswith("/*"):
                    if "*/" not in stripped:
                        in_c_block = True
                    continue

            if not _is_comment_line_for_path(current_path, content):
                return False
    return saw_added_non_blank


def assess_fix_substantiality(
    *, issue_text: str, diff_text: str, changed_files: list[str], changed_lines: int
) -> SubstantialityVerdict:
    unchecked = count_unchecked(issue_text)
    if _is_comment_only_diff(diff_text):
        return SubstantialityVerdict(
            substantial=False,
            reason=" (the diff only adds comments without substantive changes)",
            unchecked=unchecked,
        )

    substantial = compute_checklist_heuristic(unchecked, changed_files, changed_lines)
    if not substantial and _issue_targets_changed_trivial_files(
        issue_text, changed_files, changed_lines
    ):
        substantial = True

    overlap = compute_scope_overlap(issue_text, diff_text)
    reason = ""
    if overlap["substantial"] is False:
        # If every changed file was explicitly named in backticks (e.g. a docs rewrite
        # deleting obsolete identifiers mentioned in the issue description), do not
        # downgrade solely because deleted tokens are absent from added lines --
        # but never let a tiny (<=3 line) tweak on a manifest/config file close a
        # multi-symbol issue.
        backticked = {m.group(1).strip() for m in BACKTICK_SPAN_RE.finditer(issue_text)}
        explicitly_targeted_files = (
            bool(changed_files)
            and changed_lines > 3
            and all((f in backticked or f.rsplit("/", 1)[-1] in backticked) for f in changed_files)
        )
        if not explicitly_targeted_files:
            substantial = False
            if overlap["matched"]:
                reason = (
                    f" (the diff only matched {len(overlap['matched'])} of "
                    f"{len(overlap['mentioned'])} mentioned symbols/paths)"
                )
            else:
                reason = " (the diff never touches any of the symbols/paths the issue names)"

    if substantial and changed_lines <= 3 and len(overlap["mentioned"]) >= 4:
        substantial = False
        reason = (
            f" (a {changed_lines}-line diff is too small for an issue naming "
            f"{len(overlap['mentioned'])} concrete symbols/paths)"
        )

    return SubstantialityVerdict(substantial=substantial, reason=reason, unchecked=unchecked)


def _run_git_diff(range_spec: str, *extra_args: str) -> str:
    return subprocess.run(
        ["git", "diff", *extra_args, range_spec],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout


def gather_diff_stats(range_spec: str) -> tuple[str, list[str], int]:
    """Returns (diff_text, changed_files, changed_lines) for a git diff range."""
    diff_text = _run_git_diff(range_spec)
    changed_files = [f for f in _run_git_diff(range_spec, "--name-only").splitlines() if f]
    shortstat = _run_git_diff(range_spec, "--shortstat")
    changed_lines = sum(int(n) for n in re.findall(r"(\d+) (?:insertion|deletion)", shortstat))
    return diff_text, changed_files, changed_lines
