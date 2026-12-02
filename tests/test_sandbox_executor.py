import os
import pytest
from src.core.guard.sandbox_executor import SandboxExecutor, SandboxResult

def test_sandbox_strict_mode_fail_closed(monkeypatch):
    # Force all container backends to be unavailable
    monkeypatch.setattr("src.core.guard.sandbox_executor._is_gvisor_available", lambda: False)
    monkeypatch.setattr("src.core.guard.sandbox_executor._is_firejail_available", lambda: False)
    monkeypatch.setattr("src.core.guard.sandbox_executor._DOCKER_AVAILABLE", False)
    monkeypatch.setenv("SPARKLEFORGE_SANDBOX_STRATEGY", "subprocess")

    audit_events = []
    def audit_cb(event_type, details):
        audit_events.append((event_type, details))

    executor = SandboxExecutor(strict_mode=True, audit_callback=audit_cb)
    
    # When strict_mode=True and no container backend is available, it should raise RuntimeError
    with pytest.raises(RuntimeError):
        executor.execute("echo 'hello'")

def test_sandbox_degraded_mode_audit(monkeypatch):
    monkeypatch.setattr("src.core.guard.sandbox_executor._is_gvisor_available", lambda: False)
    monkeypatch.setattr("src.core.guard.sandbox_executor._is_firejail_available", lambda: False)
    monkeypatch.setattr("src.core.guard.sandbox_executor._DOCKER_AVAILABLE", False)
    monkeypatch.setenv("SPARKLEFORGE_SANDBOX_STRATEGY", "subprocess")

    audit_events = []
    def audit_cb(event_type, details):
        audit_events.append((event_type, details))

    executor = SandboxExecutor(strict_mode=False, audit_callback=audit_cb)
    res = executor.execute("echo 'degraded ok'")
    assert res.returncode == 0
    assert "degraded ok" in res.stdout
    assert len(audit_events) == 1
    assert audit_events[0][0] == "sandbox_degraded_fallback"

def test_rlimits_preexec():
    executor = SandboxExecutor()
    assert callable(executor._get_preexec_fn())
