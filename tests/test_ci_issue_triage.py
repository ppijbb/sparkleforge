import pytest

from src.core.ci.issue_triage import (
    _build_triage_prompt,
    _normalize_atomic_triage_payload,
)
from src.core.ci.response_parsing import _parse_triage_response


def test_parse_triage_response_accepts_fenced_json() -> None:
    parsed = _parse_triage_response(
        """```json
{"should_create_issue": true, "title": "fix: bug", "body": "details"}
```"""
    )

    assert parsed["should_create_issue"] is True
    assert parsed["title"] == "fix: bug"


def test_parse_triage_response_defaults_to_no_issue_for_prose() -> None:
    parsed = _parse_triage_response(
        "We need to decide if any listed issue qualifies, but this is not JSON."
    )

    assert parsed == {"should_create_issue": False, "title": "", "body": ""}


def test_parse_triage_response_rejects_json_missing_required_fields() -> None:
    with pytest.raises(ValueError, match="missing required"):
        _parse_triage_response('{"title": "fix: bug", "body": "details"}')


def test_parse_triage_response_rejects_malformed_json_shape() -> None:
    with pytest.raises(ValueError, match="looked like JSON"):
        _parse_triage_response('{"should_create_issue": true, "title": "fix: bug"')


def test_build_triage_prompt_enforces_single_atomic_bug() -> None:
    prompt = _build_triage_prompt("Review finding", "- #1: existing", "2026-12-01 00:00:00")
    assert "STRICT ATOMICITY (ONE BUG PER ISSUE)" in prompt
    assert 'NEVER create a "Parent Issue"' in prompt
    assert "Atomic Bug Fix (Single Root Cause)" in prompt


def test_normalize_atomic_triage_payload_strips_umbrella_markers() -> None:
    raw = {
        "should_create_issue": True,
        "title": "fix: agent runtime regressions (filesystem failures, stuck loops, judge bug, 5x duration)",
        "body": "> **Date**: 2026-12-01\n> **Issue Type**: Parent Issue (Anvil Phase A)\n\nDetails",
    }
    normalized = _normalize_atomic_triage_payload(raw)
    assert normalized["title"] == "fix: agent runtime regressions"
    assert "Parent Issue" not in normalized["body"]
    assert "Atomic Bug Fix (Single Root Cause)" in normalized["body"]
