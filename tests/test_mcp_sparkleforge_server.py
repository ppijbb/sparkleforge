from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from src.core.mcp_servers.sparkleforge_server import _discover_all_skills


def test_discover_all_skills_handles_marketplace_exception(caplog, monkeypatch, tmp_path):
    monkeypatch.setattr("src.core.mcp_servers.sparkleforge_server._REPO_ROOT", tmp_path)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    with caplog.at_level(logging.WARNING), patch(
        "src.core.mcp_servers.sparkleforge_server._skill_share_backend"
    ) as mock_backend_fn:
        mock_backend = MagicMock()
        mock_backend.search.side_effect = PermissionError("Access denied to skill share")
        mock_backend_fn.return_value = mock_backend

        skills = _discover_all_skills()

        assert isinstance(skills, list)
        assert len(skills) == 0
        assert any("Failed to discover skills from marketplace backend" in record.message for record in caplog.records)
        assert any("Access denied to skill share" in record.message for record in caplog.records)
