"""Regression test for issue #1992: the harness and SparkleForge need separate interpreters."""

import importlib.util
import os
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_swebench_lite.py"


def test_generate_patch_runs_sparkleforge_with_agent_python(tmp_path):
    spec = importlib.util.spec_from_file_location("run_swebench_lite", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    agent_python = tmp_path / "agent-python"
    agent_python.write_text('#!/bin/sh\necho "$@" > sparkleforge.patch\n', encoding="utf-8")
    os.chmod(agent_python, 0o755)

    patch = module._generate_patch(tmp_path, "problem", timeout=10, agent_python=str(agent_python))

    assert "main.py ci fix-issue --issue-context" in patch
