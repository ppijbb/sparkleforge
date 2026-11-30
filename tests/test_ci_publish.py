import subprocess
"""Tests for src/core/ci/publish.py"""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.ci.publish import commit_push_and_open_pr, PublishResult


@patch("src.core.ci.publish._run")
@patch("src.core.ci.publish.find_open_pr")
def test_commit_push_and_open_pr_creates_pr_without_invalid_flags(
    mock_find_open_pr: MagicMock, mock_run: MagicMock, tmp_path: Path
) -> None:
    """Ensure gh pr create is called without --force, --json, --jq flags."""
    mock_find_open_pr.return_value = None
    mock_run.return_value = subprocess.CompletedProcess(
        args=[], returncode=0, stdout="https://github.com/owner/repo/pull/123", stderr=""
    )

    result = commit_push_and_open_pr(
        repo="owner/repo",
        repo_root=tmp_path,
        branch="test-branch",
        base_branch="main",
        commit_title="Test commit",
        paths=["file.txt"],
        pr_title="Test PR",
        pr_body="Test body",
    )

    assert result.committed is True
    assert result.pushed is True
    assert result.pr_url == "https://github.com/owner/repo/pull/123"

    # Verify gh pr create was called
    pr_create_calls = [
        call for call in mock_run.call_args_list
        if call[0][0][:3] == ["gh", "pr", "create"]
    ]
    assert len(pr_create_calls) == 1

    cmd = pr_create_calls[0][0][0]
    # Assert invalid flags are NOT present
    assert "--force" not in cmd
    assert "--json" not in cmd
    assert "--jq" not in cmd
    # Assert valid flags ARE present
    assert "--repo" in cmd
    assert "--base" in cmd
    assert "--head" in cmd
    assert "--title" in cmd
    assert "--body" in cmd


@patch("src.core.ci.publish._run")
@patch("src.core.ci.publish.find_open_pr")
def test_commit_push_and_open_pr_reuses_existing_pr(
    mock_find_open_pr: MagicMock, mock_run: MagicMock, tmp_path: Path
) -> None:
    """Ensure existing PR is reused and gh pr create is not called."""
    mock_find_open_pr.return_value = "https://github.com/owner/repo/pull/456"

    result = commit_push_and_open_pr(
        repo="owner/repo",
        repo_root=tmp_path,
        branch="test-branch",
        base_branch="main",
        commit_title="Test commit",
        paths=["file.txt"],
        pr_title="Test PR",
        pr_body="Test body",
    )

    assert result.committed is True
    assert result.pushed is True
    assert result.pr_url == "https://github.com/owner/repo/pull/456"

    # gh pr create should NOT be called when PR already exists
    pr_create_calls = [
        call for call in mock_run.call_args_list
        if call[0][0][:3] == ["gh", "pr", "create"]
    ]
    assert len(pr_create_calls) == 0


@patch("src.core.ci.publish._run")
@patch("src.core.ci.publish.find_open_pr")
def test_commit_push_and_open_pr_skips_when_no_changes(
    mock_find_open_pr: MagicMock, mock_run: MagicMock, tmp_path: Path
) -> None:
    """Ensure nothing happens when there are no changes to commit."""
    # git diff --cached --quiet returns 0 (no changes)
    def run_side_effect(cmd, cwd, check=True):
        if cmd == ["git", "diff", "--cached", "--quiet"]:
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    mock_run.side_effect = run_side_effect

    result = commit_push_and_open_pr(
        repo="owner/repo",
        repo_root=tmp_path,
        branch="test-branch",
        base_branch="main",
        commit_title="Test commit",
        paths=["file.txt"],
        pr_title="Test PR",
        pr_body="Test body",
    )

    assert result.committed is False
    assert result.pushed is False
    assert result.pr_url is None
    assert result.skipped_reason == "nothing to commit"

    # gh pr create should NOT be called
    pr_create_calls = [
        call for call in mock_run.call_args_list
        if call[0][0][:3] == ["gh", "pr", "create"]
    ]
    assert len(pr_create_calls) == 0


@patch("src.core.ci.publish._run")
@patch("src.core.ci.publish.find_open_pr")
def test_commit_push_and_open_pr_includes_labels(
    mock_find_open_pr: MagicMock, mock_run: MagicMock, tmp_path: Path
) -> None:
    """Ensure labels are passed correctly to gh pr create."""
    mock_find_open_pr.return_value = None
    mock_run.return_value = subprocess.CompletedProcess(
        args=[], returncode=0, stdout="https://github.com/owner/repo/pull/789", stderr=""
    )

    result = commit_push_and_open_pr(
        repo="owner/repo",
        repo_root=tmp_path,
        branch="test-branch",
        base_branch="main",
        commit_title="Test commit",
        paths=["file.txt"],
        pr_title="Test PR",
        pr_body="Test body",
        labels=["label1", "label2"],
    )

    assert result.pr_url == "https://github.com/owner/repo/pull/789"

    pr_create_calls = [
        call for call in mock_run.call_args_list
        if call[0][0][:3] == ["gh", "pr", "create"]
    ]
    assert len(pr_create_calls) == 1

    cmd = pr_create_calls[0][0][0]
    assert "--label" in cmd
    # Labels should be comma-joined
    label_idx = cmd.index("--label")
    assert cmd[label_idx + 1] == "label1,label2"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

import pytest

from src.core.ci.publish import PublishResult, commit_push_and_open_pr


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    _git("init", "-q", "-b", "main", cwd=repo_root)
    _git("config", "user.email", "test@test.com", cwd=repo_root)
    _git("config", "user.name", "test", cwd=repo_root)
    (repo_root / "README.md").write_text("hello\n")
    _git("add", "README.md", cwd=repo_root)
    _git("commit", "-q", "-m", "fix: initial commit", cwd=repo_root)
    return repo_root


def test_no_op_diff_skips_commit_push_and_pr(repo, monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("push/gh must not run when there is nothing to commit")

    monkeypatch.setattr("src.core.ci.publish.find_open_pr", fail_if_called)

    result = commit_push_and_open_pr(
        repo="acme/widgets",
        repo_root=repo,
        branch="chore/no-op",
        base_branch="main",
        commit_title="chore: nothing changed",
        paths=["README.md"],
        pr_title="chore: nothing changed",
        pr_body="body",
    )

    assert result == PublishResult(committed=False, pushed=False, pr_url=None, skipped_reason="nothing to commit")


def test_commit_pushes_and_opens_new_pr(repo, monkeypatch):
    (repo / "README.md").write_text("hello world\n")
    gh_calls = []

    def fake_run(cmd, cwd, check=True):
        if cmd[:2] == ["git", "push"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "gh":
            gh_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "https://github.com/acme/widgets/pull/1", "")
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check)

    monkeypatch.setattr("src.core.ci.publish._run", fake_run)
    monkeypatch.setattr("src.core.ci.publish.find_open_pr", lambda repo, branch, base_branch: None)

    result = commit_push_and_open_pr(
        repo="acme/widgets",
        repo_root=repo,
        branch="chore/publish-test",
        base_branch="main",
        commit_title="chore: update readme",
        paths=["README.md"],
        pr_title="chore: update readme",
        pr_body="body",
        labels=["automated"],
    )

    assert result.committed is True
    assert result.pushed is True
    assert result.pr_url == "https://github.com/acme/widgets/pull/1"
    assert gh_calls, "expected gh pr create to run"
    assert "--label" in gh_calls[0] and "automated" in gh_calls[0]


def test_reuses_already_open_pr_instead_of_creating_duplicate(repo, monkeypatch):
    (repo / "README.md").write_text("hello world\n")

    def fake_run(cmd, cwd, check=True):
        if cmd[:2] == ["git", "push"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "gh":
            raise AssertionError("gh pr create must not run when a PR is already open")
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check)

    monkeypatch.setattr("src.core.ci.publish._run", fake_run)
    monkeypatch.setattr(
        "src.core.ci.publish.find_open_pr",
        lambda repo, branch, base_branch: "https://github.com/acme/widgets/pull/42",
    )

    result = commit_push_and_open_pr(
        repo="acme/widgets",
        repo_root=repo,
        branch="chore/publish-test",
        base_branch="main",
        commit_title="chore: update readme",
        paths=["README.md"],
        pr_title="chore: update readme",
        pr_body="body",
    )

    assert result.pr_url == "https://github.com/acme/widgets/pull/42"
