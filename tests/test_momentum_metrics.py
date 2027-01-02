"""Tests for measured momentum inputs and the unmeasured-score rule."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.monitoring import momentum_metrics as mm
from src.core.monitoring.report_generator import (
    aggregate_release_metrics,
    generate_daily_report,
)

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)


def _iso(days_ago: float) -> str:
    return (NOW - timedelta(days=days_ago)).isoformat().replace("+00:00", "Z")


def test_summarize_github_backlog_and_throughput():
    issues = [
        {"createdAt": _iso(100), "labels": [{"name": "auto-fix-failed"}]},
        {"createdAt": _iso(40), "labels": [{"name": "auto-fix-pr-opened"}, {"name": "bug"}]},
        {"createdAt": _iso(2), "labels": []},
    ]
    prs = [
        {"createdAt": _iso(20), "mergeStateStatus": "DIRTY"},
        {"createdAt": _iso(1), "mergeStateStatus": "CLEAN"},
    ]
    merged = [
        {"createdAt": _iso(1.5), "mergedAt": _iso(0.5)},  # 24h bucket, 24h to merge
        {"createdAt": _iso(10), "mergedAt": _iso(5)},  # 7d bucket only
        {"createdAt": _iso(40), "mergedAt": _iso(30)},  # outside window
    ]
    out = mm.summarize_github(issues, prs, merged, now=NOW)
    assert out["open_issues"] == 3
    assert out["stale_issues_30d"] == 2 and out["stale_issues_90d"] == 1
    assert out["oldest_issue_days"] == 100.0
    assert out["open_prs"] == 2 and out["stale_prs_14d"] == 1
    assert out["conflicting_prs"] == 1
    assert out["merged_prs_24h"] == 1 and out["merged_prs_7d"] == 2
    assert out["autofix_success"] == 1 and out["autofix_failed"] == 1
    assert out["hollow_fixes"] == 0
    assert out["autofix_success_rate"] == 50.0


def test_open_autofix_merged_issue_counts_as_negative_momentum():
    issues = [
        {"createdAt": _iso(5), "labels": [{"name": "auto-fix-merged"}]},
        {"createdAt": _iso(2), "labels": [{"name": "needs-follow-up"}]},
    ]
    out = mm.summarize_github(issues, [], [], now=NOW)
    assert out["autofix_success"] == 0
    assert out["hollow_fixes"] == 2
    assert out["net_autofix_momentum"] == -4
    assert out["autofix_success_rate"] == 0.0
    rendered = mm.render_github_section(out)
    assert "가짜·재오픈 2" in rendered and "-4" in rendered


def test_summarize_github_empty_has_no_fake_rate():
    out = mm.summarize_github([], [], [], now=NOW)
    assert out["autofix_success_rate"] is None
    assert out["median_hours_to_merge_7d"] is None


def test_collect_github_metrics_none_when_gh_fails():
    with patch.object(mm, "_gh_json", return_value=None):
        assert mm.collect_github_metrics() is None
    assert "측정되지 않았습니다" in mm.render_github_section(None)


def test_load_engine_bench_and_health(tmp_path: Path):
    assert mm.load_engine_bench(tmp_path) is None
    rows = [
        {"agents": 1, "errors": 0, "rss_delta_mb": 60, "loop_lag_p99_ms": 20},
        {"agents": 50, "errors": 0, "rss_delta_mb": 120, "loop_lag_p99_ms": 40, "loop_lag_samples": 640, "llm_calls": 500},
    ]
    (tmp_path / mm.ENGINE_BENCH_FILE).write_text(json.dumps(rows))
    bench = mm.load_engine_bench(tmp_path)
    assert bench["agents"] == 50 and len(bench["rows"]) == 2
    assert mm.engine_health(bench)["passed"] is True
    section = mm.render_engine_section(bench)
    assert "목표 충족" in section and "| 50 |" in section and "| 640 |" in section

    bad = {**bench, "loop_lag_p99_ms": 900}
    assert mm.engine_health(bad)["passed"] is False
    assert mm.engine_health(None) is None
    assert "측정되지 않았습니다" in mm.render_engine_section(None)


def test_aggregate_ignores_none_strict_score():
    history = [
        {"date": "2026-12-07", "strict_score": None, "total_attempts": 0, "success_rate": 0.0, "total_marks": 0},
        {"date": "2026-12-08", "strict_score": 80.0, "total_attempts": 5, "success_rate": 60.0, "total_marks": 1},
    ]
    out = aggregate_release_metrics(history)
    assert out["average_strict_score"] == 80.0


@pytest.mark.asyncio
@patch("src.core.monitoring.report_generator.collect_github_metrics", return_value=None)
@patch("src.core.monitoring.report_generator.NightweldingQueue")
@patch("src.core.monitoring.report_generator.MakerMarkLedger")
@patch("src.core.monitoring.report_generator.execute_llm_task")
@patch("src.core.monitoring.report_generator.get_recent_changes", return_value="changes")
async def test_report_unmeasured_is_not_perfect_score(
    _changes, mock_llm, mock_ledger_cls, mock_queue_cls, _gh, tmp_path
):
    mock_llm.return_value = MagicMock(content="critique")
    mock_queue_cls.return_value.list.return_value = []
    mock_ledger_cls.return_value.list.return_value = []

    res = await generate_daily_report(tmp_path)

    assert res["strict_score"] is None
    assert res["strict_score_measured"] is False
    reports = tmp_path / "results" / "agent_reports"
    report = next(reports.glob("report_*.md")).read_text(encoding="utf-8")
    assert "N/A (측정 데이터 없음)" in report
    assert "100.0 / 100" not in report
    history = json.loads((reports / "history.json").read_text())
    assert history[-1]["strict_score"] is None


@pytest.mark.asyncio
@patch("src.core.monitoring.report_generator.collect_github_metrics")
@patch("src.core.monitoring.report_generator.NightweldingQueue")
@patch("src.core.monitoring.report_generator.MakerMarkLedger")
@patch("src.core.monitoring.report_generator.execute_llm_task")
@patch("src.core.monitoring.report_generator.get_recent_changes", return_value="changes")
async def test_report_includes_github_and_engine_sections(
    _changes, mock_llm, mock_ledger_cls, mock_queue_cls, mock_gh, tmp_path
):
    mock_llm.return_value = MagicMock(content="critique")
    mock_queue_cls.return_value.list.return_value = []
    mock_ledger_cls.return_value.list.return_value = []
    mock_gh.return_value = mm.summarize_github(
        [{"createdAt": _iso(5), "labels": []}], [], [], now=datetime.now(timezone.utc)
    )
    reports = tmp_path / "results" / "agent_reports"
    reports.mkdir(parents=True)
    (reports / mm.ENGINE_BENCH_FILE).write_text(
        json.dumps([{"agents": 50, "errors": 0, "rss_delta_mb": 10, "loop_lag_p99_ms": 30, "llm_calls": 500}])
    )

    res = await generate_daily_report(tmp_path)

    report = next(reports.glob("report_*.md")).read_text(encoding="utf-8")
    assert "백로그/처리량" in report and "열린 이슈" in report
    assert "엔진 응답성" in report and "| 50 |" in report
    assert res["github"]["open_issues"] == 1
    assert res["engine"]["health"]["passed"] is True
