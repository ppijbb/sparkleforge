import pytest
from src.core.verification.redteam_verifier import IsolatedRedTeamVerifier
from src.core.autofix.runner import AutoFixRunner

def test_isolated_redteam_verifier_instantiation():
    verifier = IsolatedRedTeamVerifier()
    result = verifier.verify_patch("Fix a boundary bug in parsing", "diff --git a/foo.py b/foo.py\n...")
    assert "verified" in result

def test_autofix_runner_redteam_integration():
    runner = AutoFixRunner()
    res = runner.run_adversarial_redteam_verification("Issue spec test", "diff --git a/bar.py b/bar.py\n...")
    assert res["status"] in ["passed", "failed", "error"]
