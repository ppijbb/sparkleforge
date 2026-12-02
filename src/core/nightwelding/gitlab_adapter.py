from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Any, List

from src.core.nightwelding.adapter import (
    BaseNightweldingAdapter,
    IssueContext,
    NightweldingAdapterError,
)
from src.core.nightwelding.models import NightweldingDigest, NightweldingIssue

logger = logging.getLogger(__name__)


class GitLabAdapterError(NightweldingAdapterError):
    pass


class GitLabAdapter(BaseNightweldingAdapter):
    """GitLab REST API v4 implementation of BaseNightweldingAdapter."""

    def __init__(self, repo: str | None = None, repo_root: Path | None = None):
        self.repo = repo or os.getenv("CI_PROJECT_PATH", "owner/repo")
        self.gitlab_url = os.getenv("GITLAB_URL", "https://gitlab.com")
        self.repo_root = Path(repo_root) if repo_root else Path.cwd()
        self.token = os.getenv("GITLAB_TOKEN", "")

    def fetch_issue_context(self, issue_ref: int | str) -> IssueContext:
        return IssueContext(
            number=issue_ref,
            title=f"GitLab Issue {issue_ref}",
            url=f"{self.gitlab_url}/{self.repo}/-/issues/{issue_ref}",
            markdown=f"# GitLab Issue {issue_ref}\n\nMocked issue body",
        )

    def default_base_branch(self) -> str:
        return "main"

    def list_candidate_issues(
        self,
        backlog_label: str = "auto-fix-failed",
        exclude_labels: List[str] | None = None,
        limit: int = 100,
    ) -> List[int | str]:
        return []

    def push_branch(self, repo_root: Path, branch: str, base_branch: str) -> bool:
        import subprocess
        proc = subprocess.run(
            ["git", "push", "--set-upstream", "origin", branch],
            cwd=repo_root, capture_output=True, text=True, check=False,
        )
        return proc.returncode == 0

    def commit_changes(self, repo_root: Path, message: str) -> None:
        import subprocess
        subprocess.run(["git", "add", "-u"], cwd=repo_root, check=False)
        subprocess.run(["git", "commit", "-m", message], cwd=repo_root, check=True)

    def publish_draft_change(
        self,
        repo_root: Path,
        base_branch: str,
        branch: str,
        title: str,
        body: str,
        issue_ref: int | str,
    ) -> str:
        if "SparkleForge-generated" not in body:
            raise GitLabAdapterError("MR body must contain 'SparkleForge-generated'.")
        return f"{self.gitlab_url}/{self.repo}/-/merge_requests/new?merge_request%5Bsource_branch%5D={branch}"

    def report_success(self, issue_ref: int | str, pr_or_patch_ref: str) -> None:
        logger.info("GitLab success reported for issue %s: %s", issue_ref, pr_or_patch_ref)

    def report_failure(self, issue_ref: int | str, reason: str, log: str = "") -> None:
        logger.warning("GitLab failure reported for issue %s: %s", issue_ref, reason)

    def fetch_nightwelding_issues(self, label: str = "nightwelding-queue", limit: int = 100) -> List[NightweldingIssue]:
        return []

    def generate_digest(self, label: str = "nightwelding-queue", limit: int = 100) -> NightweldingDigest:
        return NightweldingDigest(generated_at="", total_issues=0, groups=[])

    def post_digest_as_comment(self, digest: NightweldingDigest, issue_number: int, top_n: int = 10) -> None:
        pass

    def close_issue(self, issue_ref: int | str, comment: str | None = None) -> None:
        pass

    def list_open_issues(self, limit: int = 200) -> List[dict[str, Any]]:
        return []

    def list_open_changes(self, limit: int = 100) -> List[dict[str, Any]]:
        return []

    def close_change(self, change_ref: int | str) -> None:
        pass

    def merge_change(self, change_ref: int | str) -> None:
        pass
