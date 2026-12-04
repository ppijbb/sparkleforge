"""Shared pytest fixtures for all test modules."""

import os
import shutil
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def project_root():
    """Return the project root directory path."""
    return Path(__file__).parent.parent


@pytest.fixture(autouse=True)
def isolate_storage_env(monkeypatch):
    """Isolate storage env so pytest never pollutes ~/.sparkleforge or shared memory."""
    temp_dir = tempfile.mkdtemp()
    monkeypatch.setenv("MEMORI_STORAGE_PATH", os.path.join(temp_dir, "memori"))
    monkeypatch.setenv("SPARKLEFORGE_HISTORY_DB", os.path.join(temp_dir, "history.db"))
    monkeypatch.setenv("SESSION_STORAGE_PATH", os.path.join(temp_dir, "sessions"))
    monkeypatch.setenv("SPARKLEFORGE_BOARD_UI_STATE", os.path.join(temp_dir, "board_ui_state.json"))
    import src.core.session_storage
    import src.core.shared_memory
    src.core.shared_memory._shared_memory = None
    src.core.session_storage._session_storage = None
    yield temp_dir
    src.core.shared_memory._shared_memory = None
    src.core.session_storage._session_storage = None
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def runner(project_root):
    """Create a BenchmarkRunner instance for benchmark tests."""
    import sys
    sys.path.insert(0, str(project_root / "tests" / "benchmark"))
    from benchmark_runner import BenchmarkRunner
    config_path = project_root / "tests" / "benchmark" / "benchmark_config.yaml"
    thresholds_path = project_root / "tests" / "benchmark" / "benchmark_thresholds.yaml"
    return BenchmarkRunner(
        str(project_root), str(config_path), str(thresholds_path)
    )
