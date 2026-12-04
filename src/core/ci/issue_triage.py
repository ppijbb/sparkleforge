"""Decide whether a code-review finding warrants a single atomic GitHub issue."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from src.core.ci.config import ensure_config_loaded
from src.core.ci.response_parsing import _parse_triage_response, _strip_fenced_response

_MULTI_ITEM_PAREN_RE = re.compile(r"\s*\((?:[^(),]+,\s*){2,}[^()]+\)\s*$")


def _normalize_atomic_triage_payload(data: dict) -> dict:
    """Normalize triage output so umbrella 'Parent Issue' headers or laundry-list
    parenthetical titles cannot slip through into multi-bug mega-issues.
    """
    if not data.get("should_create_issue"):
        return data
    title = str(data.get("title") or "").strip()
    body = str(data.get("body") or "")

    stripped_title = _MULTI_ITEM_PAREN_RE.sub("", title).strip()
    if stripped_title and ":" in stripped_title:
        title = stripped_title

    body = re.sub(
        r"(>\s*\*\*Issue Type\*\*:\s*)Parent Issue[^\n]*",
        r"\1Atomic Bug Fix (Single Root Cause)",
        body,
        flags=re.IGNORECASE,
    )
    return {
        "should_create_issue": True,
        "title": title,
        "body": body,
    }


def _build_triage_prompt(
    combined_review: str, open_issues_section: str, current_date: str
) -> str:
    return f"""You are an architectural and correctness triage engineer for SparkleForge. Based on the review, generate a JSON object with 'should_create_issue', 'title', and 'body' keys.
CRITICAL INSTRUCTION:
1. DO NOT create an issue for stylistic changes, minor nitpicks, documentation wording, or uncertain/UNVERIFIED claims. Set should_create_issue to true ONLY if the review demonstrates a concrete correctness bug, security vulnerability, or broken workflow.
2. STRICT ATOMICITY (ONE BUG PER ISSUE): NEVER create a "Parent Issue", epic, multi-phase roadmap, or umbrella issue bundling multiple bugs. If the review mentions several problems, pick ONLY THE SINGLE highest-impact, self-contained bug (one root cause targeting 1 to 3 concrete repository files named in backticks) that an automated coding agent can reproduce with one unit test and fix in one small pull request.
3. DEDUPLICATION: The following issues are currently OPEN in this repository:
{open_issues_section}
If the single bug you would report is already covered by one of the open issues above, set should_create_issue to false.
4. If should_create_issue is true, 'title' MUST be a concise lowercase Conventional Commit summary naming the single defect (e.g. 'fix(mcp): normalize relative path in filesystem executor'), under 90 characters, with NO comma-separated list of multiple bugs.
5. The 'body' MUST start with this exact header:
> **Date**: {current_date}
> **Issue Type**: Atomic Bug Fix (Single Root Cause)
> **Target Files**: [1-3 concrete repository file paths in backticks]
> **Metrics & Justification**: [Concrete evidence of this single defect]

Below the header, describe ONLY that single root cause, the exact file(s) to modify, and 2-3 checkable acceptance criteria.
If should_create_issue is false, title and body must be empty strings.

Review Content:
{combined_review}"""


async def issue_triage(
    review_path: Path,
    cerebras_path: Path | None = None,
    open_issues_path: Path | None = None,
) -> int:
    if not review_path.exists():
        print(f"Error: Review file {review_path} not found.", file=sys.stderr)
        return 1
    openrouter_review = review_path.read_text(encoding="utf-8")
    cerebras_review = ""
    if cerebras_path and cerebras_path.exists():
        cerebras_review = cerebras_path.read_text(encoding="utf-8")

    combined_review = (
        f"OpenRouter Review:\n{openrouter_review}\n\nCerebras Review:\n{cerebras_review}"
    )

    open_issues_section = "None known."
    if open_issues_path and open_issues_path.exists():
        try:
            open_issues = json.loads(open_issues_path.read_text(encoding="utf-8"))
            if open_issues:
                open_issues_section = "\n".join(
                    f"- #{item['number']}: {item['title']}" for item in open_issues
                )
        except Exception:
            pass

    import datetime

    from src.core.llm_manager import MultiModelOrchestrator, TaskType

    ensure_config_loaded()
    orchestrator = MultiModelOrchestrator()
    current_date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    prompt = _build_triage_prompt(combined_review, open_issues_section, current_date)
    system_message = "You are a precision bug triage agent. Return only a JSON object."

    result = await orchestrator.execute_with_model(
        prompt=prompt,
        task_type=TaskType.ANALYSIS,
        system_message=system_message,
        use_cascade=False,
    )

    try:
        data = _parse_triage_response(result.content)
        raw_clean = _strip_fenced_response(result.content)
        if (
            data == {"should_create_issue": False, "title": "", "body": ""}
            and raw_clean
            and not raw_clean.startswith("{")
        ):
            print("Triage response was not actionable JSON; defaulting to no issue.")
        data = _normalize_atomic_triage_payload(data)
        Path("triage_result.json").write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8",
        )
        print("Triage completed and saved to triage_result.json")
        return 0
    except Exception as e:
        print(f"Error: Unexpected error during triage: {e}", file=sys.stderr)
        return 1
