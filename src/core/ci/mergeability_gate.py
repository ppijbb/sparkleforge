"""Mechanical mergeability gate shared by sparkleforge-assistant.yml's
merge-decision and auto-merge-ready-fix-prs jobs.

Before this, both jobs independently computed "is this PR actually ready to
merge right now" (draft / mergeable / checks-settled) with slightly
different bash, and had drifted: merge-decision never checked the raw
`mergeable` field (only mergeStateStatus), auto-merge-ready-fix-prs did.
This consolidates both to the stricter check (mergeable field required),
a deliberate tightening, not silent.
"""

from __future__ import annotations

from dataclasses import dataclass

_NOT_CLEAN_STATES = ("DIRTY", "BLOCKED", "DRAFT")
_NON_BLOCKING_CHECKS = frozenset(
    {
        "Acceptance scenario scoring",
        "Record scenario history",
        "Supabase Preview",
    }
)


@dataclass
class MergeabilityVerdict:
    ready: bool
    reason: str


def _check_name(check: dict) -> str:
    return str(check.get("name") or check.get("context") or "")


def _not_ready_check_count(status_check_rollup: list[dict]) -> int:
    count = 0
    for check in status_check_rollup or []:
        if _check_name(check) in _NON_BLOCKING_CHECKS:
            continue
        status = check.get("status")
        conclusion = check.get("conclusion")
        if status != "COMPLETED" or (conclusion is not None and conclusion not in ("SUCCESS", "SKIPPED")):
            count += 1
    return count


def _blocking_checks_present(status_check_rollup: list[dict]) -> bool:
    return any(_check_name(c) not in _NON_BLOCKING_CHECKS for c in (status_check_rollup or []))


def evaluate_blocking_checks(status_check_rollup: list[dict]) -> tuple[str, list[str]]:
    """Classify blocking PR checks into ('empty' | 'pending' | 'failed' | 'passed', details).

    Non-blocking benchmark/preview checks (_NON_BLOCKING_CHECKS) are ignored so
    optional variance (such as Acceptance scenario scoring) never triggers PR
    closure in sparkleforge-auto-fix.yml.
    """
    blocking = [
        c for c in (status_check_rollup or []) if _check_name(c) not in _NON_BLOCKING_CHECKS
    ]
    if not blocking:
        return "empty", []

    failed = []
    pending = []
    for check in blocking:
        name = _check_name(check) or "unnamed-check"
        status = check.get("status")
        conclusion = check.get("conclusion")
        if status != "COMPLETED":
            pending.append(f"{name}: {status}")
        elif conclusion is not None and conclusion not in ("SUCCESS", "SKIPPED", "NEUTRAL"):
            failed.append(f"{name}: {conclusion}")

    if failed:
        return "failed", failed
    if pending:
        return "pending", pending
    return "passed", [f"{_check_name(c)}: {c.get('conclusion')}" for c in blocking]


def check_mechanical_mergeability(pr: dict) -> MergeabilityVerdict:
    """pr: a `gh pr view`/`gh pr list` JSON object with isDraft (or draft),
    mergeable, mergeStateStatus, and statusCheckRollup fields.
    """
    is_draft = pr.get("isDraft", pr.get("draft", False))
    if is_draft:
        return MergeabilityVerdict(False, "draft PR")

    mergeable = pr.get("mergeable")
    if mergeable is not None and mergeable != "MERGEABLE":
        return MergeabilityVerdict(False, f"not mergeable: mergeable={mergeable}")

    merge_state = pr.get("mergeStateStatus", "UNKNOWN")
    if merge_state in _NOT_CLEAN_STATES:
        return MergeabilityVerdict(False, f"PR is not currently mergeable: {merge_state}")

    rollup = pr.get("statusCheckRollup") or []
    not_ready = _not_ready_check_count(rollup)
    # GitHub sets mergeStateStatus="UNSTABLE" whenever any optional/non-required
    # check (such as Acceptance scenario scoring) fails, whereas a failed required
    # branch-protection check sets "BLOCKED". Allow "UNSTABLE" only when blocking
    # checks are present and every blocking check succeeded/skipped.
    unstable_due_only_to_optional = (
        merge_state == "UNSTABLE" and not_ready == 0 and _blocking_checks_present(rollup)
    )
    if not_ready != 0 or (merge_state != "CLEAN" and not unstable_due_only_to_optional):
        return MergeabilityVerdict(
            False, f"checks are still settling or merge state is {merge_state}"
        )

    return MergeabilityVerdict(True, "")
