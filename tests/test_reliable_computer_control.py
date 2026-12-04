import time
import pytest
from src.core.actuate.reliable_computer_control import (
    ComputerControlOrchestrator,
    SafetyGatePolicy,
    SimulatedBackend
)

def test_computer_control_basic_actions():
    backend = SimulatedBackend()
    policy = SafetyGatePolicy(allow_list=["*"], deny_list=["rm"], rate_limit_hz=50.0)
    orchestrator = ComputerControlOrchestrator(backend=backend, policy=policy, virtual_desktop=True)

    assert orchestrator.launch_app("text_editor") is True
    assert orchestrator.type_text("Hello SparkleForge") is True
    assert orchestrator.click(100, 200) is True

    assert len(orchestrator.audit_history) == 3
    assert orchestrator.audit_history[0]["virtual_desktop"] is True
    assert "before_screenshot" in orchestrator.audit_history[0]
    assert "after_screenshot" in orchestrator.audit_history[0]

def test_kill_switch_response():
    policy = SafetyGatePolicy()
    orchestrator = ComputerControlOrchestrator(policy=policy)

    start = time.time()
    policy.trigger_kill_switch()
    elapsed_ms = (time.time() - start) * 1000

    assert policy.kill_switch_active is True
    assert elapsed_ms < 200  # Kill switch must activate within 200ms

    res = orchestrator.click(50, 50)
    assert res is False

def test_safety_gate_deny_list():
    policy = SafetyGatePolicy(deny_list=["rm -rf"])
    orchestrator = ComputerControlOrchestrator(policy=policy)

    res = orchestrator.execute_action("terminal", "shell", lambda: True, None, "Run rm -rf /")
    assert res is False

def test_undo_stack():
    orchestrator = ComputerControlOrchestrator()
    undo_called = {"called": False}
    orchestrator.execute_action("app", "action", lambda: True, lambda: undo_called.update({"called": True}), "do something")
    
    assert orchestrator.undo_last() is True
    assert undo_called["called"] is True
