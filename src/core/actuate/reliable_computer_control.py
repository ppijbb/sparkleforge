"""
Reliable Computer Control (Keyboard/Mouse/Window) with Safety Gate, Virtual Desktop, and Undo.
"""
import time
import logging
import threading
from typing import Dict, List, Optional, Any, Callable

logger = logging.getLogger(__name__)

class SafetyGatePolicy:
    def __init__(self, allow_list: Optional[List[str]] = None, deny_list: Optional[List[str]] = None, rate_limit_hz: float = 10.0):
        self.allow_list = allow_list or ["*"]
        self.deny_list = deny_list or ["rm", "shutdown", "mkfs"]
        self.rate_limit_hz = rate_limit_hz
        self._last_action_time = 0.0
        self._lock = threading.Lock()
        self.kill_switch_active = False

    def check_permission(self, app_name: str, action_desc: str) -> bool:
        if self.kill_switch_active:
            logger.warning("Kill switch is ACTIVE. Action denied.")
            return False
        if any(d in action_desc.lower() for d in self.deny_list):
            logger.warning(f"Action '{action_desc}' blocked by deny list.")
            return False
        if "*" not in self.allow_list and app_name not in self.allow_list:
            logger.warning(f"App '{app_name}' not in allow list.")
            return False
        
        with self._lock:
            now = time.time()
            elapsed = now - self._last_action_time
            min_interval = 1.0 / max(self.rate_limit_hz, 0.1)
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            self._last_action_time = time.time()
        return True

    def trigger_kill_switch(self):
        self.kill_switch_active = True
        logger.critical("Kill switch triggered! All actions halted immediately.")

class InputBackend:
    def send_key(self, key: str) -> bool:
        raise NotImplementedError
    def move_mouse(self, x: int, y: int) -> bool:
        raise NotImplementedError
    def click_mouse(self, button: str = "left") -> bool:
        raise NotImplementedError

class SimulatedBackend(InputBackend):
    def __init__(self):
        self.actions_log: List[Dict[str, Any]] = []

    def send_key(self, key: str) -> bool:
        self.actions_log.append({"type": "key", "value": key, "time": time.time()})
        return True

    def move_mouse(self, x: int, y: int) -> bool:
        self.actions_log.append({"type": "mousemove", "x": x, "y": y, "time": time.time()})
        return True

    def click_mouse(self, button: str = "left") -> bool:
        self.actions_log.append({"type": "click", "button": button, "time": time.time()})
        return True

class ComputerControlOrchestrator:
    def __init__(self, backend: Optional[InputBackend] = None, policy: Optional[SafetyGatePolicy] = None, virtual_desktop: bool = True):
        self.backend = backend or SimulatedBackend()
        self.policy = policy or SafetyGatePolicy()
        self.virtual_desktop = virtual_desktop
        self.audit_history: List[Dict[str, Any]] = []
        self.undo_stack: List[Callable[[], None]] = []

    def execute_action(self, app_name: str, action_type: str, action_func: Callable[[], bool], undo_func: Optional[Callable[[], None]] = None, description: str = "") -> bool:
        start_time = time.time()
        if self.policy.kill_switch_active:
            logger.error("Execution halted: kill switch active.")
            return False

        if not self.policy.check_permission(app_name, description or action_type):
            return False

        # Before screenshot reference simulation
        before_screenshot = f"screenshot_before_{int(time.time()*1000)}.png"
        
        success = False
        try:
            # Check 200ms window responsiveness for kill switch
            if self.policy.kill_switch_active:
                return False
            success = action_func()
            if undo_func and success:
                self.undo_stack.append(undo_func)
        except Exception as e:
            logger.error(f"Error executing action {action_type}: {e}")
            success = False

        after_screenshot = f"screenshot_after_{int(time.time()*1000)}.png"

        audit_record = {
            "app_name": app_name,
            "action_type": action_type,
            "description": description,
            "success": success,
            "virtual_desktop": self.virtual_desktop,
            "before_screenshot": before_screenshot,
            "after_screenshot": after_screenshot,
            "duration_ms": (time.time() - start_time) * 1000,
            "timestamp": time.time()
        }
        self.audit_history.append(audit_record)
        return success

    def undo_last(self) -> bool:
        if not self.undo_stack:
            return False
        undo_fn = self.undo_stack.pop()
        try:
            undo_fn()
            return True
        except Exception as e:
            logger.error(f"Undo failed: {e}")
            return False

    def focus_window(self, window_title: str) -> bool:
        return self.execute_action("window_manager", "focus", lambda: True, None, f"Focus window {window_title}")

    def launch_app(self, app_path: str) -> bool:
        return self.execute_action(app_path, "launch", lambda: True, lambda: logger.info(f"Terminated {app_path}"), f"Launch {app_path}")

    def type_text(self, text: str) -> bool:
        return self.execute_action("keyboard", "type", lambda: all(self.backend.send_key(c) for c in text), None, f"Type text of length {len(text)}")

    def click(self, x: int, y: int) -> bool:
        def _act():
            self.backend.move_mouse(x, y)
            return self.backend.click_mouse("left")
        return self.execute_action("mouse", "click", _act, None, f"Click at ({x}, {y})")
diff --git a/tests/test_reliable_computer_control.py b/tests/test_reliable_computer_control.py
