from __future__ import annotations

import os
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

from src.core.nightwelding.models import NightweldingDigest, NightweldingIssue


@dataclass
class IssueContext:
    number: int | str
    title: str
    url: str
    markdown: str


class NightweldingAdapterError(Exception):
    pass


class BaseNightweldingAdapter(ABC):
    """Abstract base class for VCS and issue tracker operations in Nightwelding / CI."""

    @abstractmethod
    def fetch_issue_context(self, issue_ref: int | str) -> IssueContext:
        pass

    @abstractmethod
    def default_base_branch(self) -> str:
        pass

    @abstractmethod
    def list_candidate_issues(
        self,
        backlog_label: str = "auto-fix-failed",
        exclude_labels: List[str] | None = None,
        limit: int = 100,
    ) -> List[int | str]:
        pass

    @abstractmethod
    def push_branch(self, repo_root: Path, branch: str, base_branch: str) -> bool:
        pass

    @abstractmethod
    def commit_changes(self, repo_root: Path, message: str) -> None:
        pass

    @abstractmethod
    def publish_draft_change(
        self,
        repo_root: Path,
        base_branch: str,
        branch: str,
        title: str,
        body: str,
        issue_ref: int | str,
    ) -> str:
        pass

    @abstractmethod
    def report_success(self, issue_ref: int | str, pr_or_patch_ref: str) -> None:
        pass

    @abstractmethod
    def report_failure(self, issue_ref: int | str, reason: str, log: str = "") -> None:
        pass

    @abstractmethod
    def fetch_nightwelding_issues(self, label: str = "nightwelding-queue", limit: int = 100) -> List[NightweldingIssue]:
        pass

    @abstractmethod
    def generate_digest(self, label: str = "nightwelding-queue", limit: int = 100) -> NightweldingDigest:
        pass

    @abstractmethod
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


def get_vcs_adapter(repo_root: Path | None = None) -> BaseNightweldingAdapter:
    provider = os.getenv("SPARKLEFORGE_VCS_PROVIDER", "").lower()
    if provider == "gitlab":
        from src.core.nightwelding.gitlab_adapter import GitLabAdapter
        return GitLabAdapter(repo_root=repo_root)
    elif provider == "bitbucket":
        from src.core.nightwelding.bitbucket_adapter import BitbucketAdapter
        return BitbucketAdapter(repo_root=repo_root)
    elif provider == "github":
        from src.core.nightwelding.github_adapter import GitHubAdapter
        return GitHubAdapter(repo_root=repo_root)

    from src.core.nightwelding.github_adapter import GitHubAdapter
    return GitHubAdapter(repo_root=repo_root)
