"""Measured inputs for the daily momentum report.

Two sources, both independent of the (ephemeral on CI) local Nightwelding queue:

* **GitHub** via the ``gh`` CLI: backlog size/age, PR throughput, auto-fix outcomes.
* **Engine bench** (``scripts/bench_engine.py``) with a mocked LLM: RSS, CPU and
  event-loop latency for N concurrent agents, i.e. agent responsiveness.

Every collector returns ``None`` when it cannot measure, so the report can say
"unmeasured" instead of inventing a perfect score.
"""

from __future__ import annotations

import json
import logging
import statistics
import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ENGINE_BENCH_FILE = "engine_bench.json"

# Label groups produced by the auto-fix / Nightwelding workflows.
# NOTE: Open issues carrying ``auto-fix-merged`` indicate incomplete patches requiring 
# human reopening, representing a negative momentum signal rather than a successful fix.
_SUCCESS_LABELS = ("auto-fix-pr-opened", "nightwelding-draft-opened")
_FAILURE_LABELS = ("auto-fix-failed", "nightwelding-failed")
_HOLLOW_FIX_LABELS = ("auto-fix-merged", "needs-follow-up")

# Targets for the headline claim: 50 sub-agents within a 500 MB kernel budget.
TARGET_AGENTS = 50
TARGET_RSS_DELTA_MB = 500.0
TARGET_LAG_P99_MS = 100.0


def _gh_json(args: list[str], timeout: int = 90) -> Any | None:
    try:
        proc = subprocess.run(
            ["gh", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("gh unavailable: %s", exc)
        return None
    if proc.returncode != 0:
        logger.warning("gh %s failed: %s", " ".join(args[:2]), proc.stderr.strip()[:200])
        return None
    try:
        return json.loads(proc.stdout or "null")
    except json.JSONDecodeError:
        return None


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def summarize_github(
    issues: list[dict[str, Any]],
    open_prs: list[dict[str, Any]],
    merged_prs: list[dict[str, Any]],
    now: datetime | None = None,
) -> dict[str, Any]:
    """Pure aggregation of ``gh`` JSON payloads (unit-testable without network)."""
    now = now or datetime.now(UTC)

    def age_days(item: dict[str, Any]) -> float:
        created = _parse_ts(item.get("createdAt"))
        return (now - created).total_seconds() / 86400 if created else 0.0

    issue_ages = [age_days(i) for i in issues]
    pr_ages = [age_days(p) for p in open_prs]

    label_counts: dict[str, int] = {}
    for issue in issues:
        for label in issue.get("labels", []) or []:
            name = label.get("name") if isinstance(label, dict) else str(label)
            label_counts[name] = label_counts.get(name, 0) + 1

    day, week = now - timedelta(days=1), now - timedelta(days=7)
    merged_24h = merged_7d = 0
    merge_hours: list[float] = []
    for pr in merged_prs:
        merged_at, created = _parse_ts(pr.get("mergedAt")), _parse_ts(pr.get("createdAt"))
        if not merged_at:
            continue
        if merged_at >= day:
            merged_24h += 1
        if merged_at >= week:
            merged_7d += 1
            if created:
                merge_hours.append((merged_at - created).total_seconds() / 3600)

    success = sum(label_counts.get(label, 0) for label in _SUCCESS_LABELS)
    failure = sum(label_counts.get(label, 0) for label in _FAILURE_LABELS)
    hollow_fixes = sum(label_counts.get(label, 0) for label in _HOLLOW_FIX_LABELS)
    attempts = success + failure + hollow_fixes
    # Hollow/reopened auto-fix merges actively hurt momentum (2x negative weight).
    net_momentum_delta = success - failure - (2 * hollow_fixes)

    return {
        "open_issues": len(issues),
        "stale_issues_30d": sum(1 for a in issue_ages if a >= 30),
        "stale_issues_90d": sum(1 for a in issue_ages if a >= 90),
        "oldest_issue_days": round(max(issue_ages, default=0.0), 1),
        "open_prs": len(open_prs),
        "stale_prs_14d": sum(1 for a in pr_ages if a >= 14),
        "oldest_pr_days": round(max(pr_ages, default=0.0), 1),
        "conflicting_prs": sum(
            1 for p in open_prs if p.get("mergeStateStatus") in ("DIRTY", "BEHIND", "BLOCKED")
        ),
        "merged_prs_24h": merged_24h,
        "merged_prs_7d": merged_7d,
        "median_hours_to_merge_7d": round(statistics.median(merge_hours), 1) if merge_hours else None,
        "autofix_attempts": attempts,
        "autofix_success": success,
        "autofix_failed": failure,
        "hollow_fixes": hollow_fixes,
        "net_autofix_momentum": net_momentum_delta,
        "autofix_success_rate": round(success / attempts * 100.0, 1) if attempts else None,
    }


def collect_github_metrics(repo: str | None = None) -> dict[str, Any] | None:
    """Collect backlog/throughput metrics from GitHub. ``None`` if ``gh`` fails."""
    repo_args = ["-R", repo] if repo else []
    issues = _gh_json(
        ["issue", "list", "--state", "open", "--limit", "1000", "--json", "number,createdAt,labels", *repo_args]
    )
    open_prs = _gh_json(
        ["pr", "list", "--state", "open", "--limit", "300", "--json", "number,createdAt,mergeStateStatus", *repo_args]
    )
    merged = _gh_json(
        ["pr", "list", "--state", "merged", "--limit", "200", "--json", "number,createdAt,mergedAt", *repo_args]
    )
    if issues is None or open_prs is None or merged is None:
        return None
    return summarize_github(issues, open_prs, merged)


def load_engine_bench(reports_dir: Path) -> dict[str, Any] | None:
    """Load the largest-N row of the latest ``engine_bench.json`` (or ``None``)."""
    path = reports_dir / ENGINE_BENCH_FILE
    if not path.exists():
        return None
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(rows, list) or not rows:
        return None
    rows = [r for r in rows if isinstance(r, dict) and "agents" in r]
    if not rows:
        return None
    best = max(rows, key=lambda r: r["agents"])
    return {**best, "rows": rows}


def engine_health(bench: dict[str, Any] | None) -> dict[str, Any] | None:
    """Pass/fail of the headline targets for a bench row, or ``None`` if unmeasured."""
    if not bench:
        return None
    checks = {
        "errors_zero": bench.get("errors", 1) == 0,
        "rss_budget": bench.get("rss_delta_mb", float("inf")) <= TARGET_RSS_DELTA_MB
        if bench.get("agents", 0) >= TARGET_AGENTS
        else None,
        "loop_lag_p99": bench.get("loop_lag_p99_ms", float("inf")) <= TARGET_LAG_P99_MS,
    }
    applicable = [v for v in checks.values() if v is not None]
    return {"checks": checks, "passed": all(applicable), "applicable": len(applicable)}


def _fmt(value: Any, suffix: str = "") -> str:
    return "측정 불가" if value is None else f"{value}{suffix}"


def render_github_section(gh: dict[str, Any] | None) -> str:
    if gh is None:
        return "## 🗂️ 백로그/처리량 (GitHub)\n\n> `gh` 조회 실패: 이번 실행에서는 측정되지 않았습니다.\n"
    rows = [
        ("열린 이슈", _fmt(gh["open_issues"], " 건"), f"30일+ {gh['stale_issues_30d']} / 90일+ {gh['stale_issues_90d']} / 최장 {gh['oldest_issue_days']}일"),
        ("열린 PR", _fmt(gh["open_prs"], " 건"), f"14일+ {gh['stale_prs_14d']} / 최장 {gh['oldest_pr_days']}일 / 충돌·BEHIND {gh['conflicting_prs']}"),
        ("머지된 PR", f"{gh['merged_prs_24h']} (24h) / {gh['merged_prs_7d']} (7d)", f"머지까지 중앙값 {_fmt(gh['median_hours_to_merge_7d'], ' h')}"),
        ("auto-fix 성공률", _fmt(gh["autofix_success_rate"], "%"), f"성공 {gh['autofix_success']} / 실패 {gh['autofix_failed']} / 가짜·재오픈 {gh.get('hollow_fixes', 0)} (순 모멘텀 {gh.get('net_autofix_momentum', 0):+d})"),
    ]
    lines = ["## 🗂️ 백로그/처리량 (GitHub)", "", "| 지표 | 수치 | 비고 |", "| :--- | :--- | :--- |"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join(lines) + "\n"


def render_engine_section(bench: dict[str, Any] | None) -> str:
    if bench is None:
        return (
            "## ⚡ 엔진 응답성 (mock LLM, 토큰 비용 0)\n\n"
            "> `engine_bench.json` 없음: 이번 실행에서는 측정되지 않았습니다.\n"
        )
    health = engine_health(bench) or {}
    verdict = "✅ 목표 충족" if health.get("passed") else "❌ 목표 미달"
    lines = [
        "## ⚡ 엔진 응답성 (mock LLM, 토큰 비용 0)",
        "",
        f"{verdict} (50 에이전트 기준 RSS ≤ {TARGET_RSS_DELTA_MB:.0f} MB, loop lag p99 ≤ {TARGET_LAG_P99_MS:.0f} ms, 오류 0)",
        "",
        "| 동시 에이전트 | LLM 호출 | wall(s) | CPU(s) | RSS 증가(MB) | MB/agent | loop lag p50/p99/max (ms) | lag 표본 | 오류 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in bench["rows"]:
        lines.append(
            f"| {r['agents']} | {r.get('llm_calls', '-')} | {r.get('wall_s', '-')} | {r.get('cpu_s', '-')} "
            f"| {r.get('rss_delta_mb', '-')} | {r.get('rss_per_agent_mb', '-')} "
            f"| {r.get('loop_lag_p50_ms', '-')} / {r.get('loop_lag_p99_ms', '-')} / {r.get('loop_lag_max_ms', '-')} "
            f"| {r.get('loop_lag_samples', '-')} | {r.get('errors', '-')} |"
        )
    return "\n".join(lines) + "\n"
