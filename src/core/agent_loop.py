import asyncio
import json
import re
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.core.llm_manager import ModelResult, MultiModelOrchestrator, TaskType
from src.core.mcp_integration import UniversalMCPHub, get_mcp_hub
from src.core.mcp_integration.hub_mixins.execution import _infer_required_capability
from src.core.guard.guard_plane import GuardPlane

logger = logging.getLogger(__name__)


HEAT_SOFT_DEADLINE_RATIO = 0.85

# Repetition/stuck-state guard (issue #807): max consecutive tool calls with
# identical (tool_name, arguments) before the loop terminates with a
# stuck_loop reason instead of burning the full iteration budget.
from src.core.swarm.mailbox import get_global_mailbox
MAX_STUCK_TOOL_REPEATS = 3

# Maximum number of recent iterations whose tool-call signatures are retained
# for the stagnation/repetition check. Signatures older than this window are
# evicted, so the tracking structure stays O(window_size) instead of growing
# monotonically with iteration count (issue #1309: unbounded
# all_seen_tool_signatures set caused OOM in long-running agent loops).
SIGNATURE_WINDOW_SIZE = 16
# Cap serialized tool arguments stored in signatures to bound per-entry memory.
SIGNATURE_ARGS_MAX_LEN = 2048


def _summarize_tool_result(tool_result: Dict[str, Any]) -> str:
    """Best-effort one-line description of a successful tool_results entry for the Heat report."""
    for key in ("summary", "message", "output", "content"):
        value = tool_result.get(key)
        if isinstance(value, str) and value:
            return value[:200]
    data = tool_result.get("data")
    if data is not None:
        return str(data)[:200]
    return "completed"


@dataclass
class IterationBudget:
    """Hermes-style iteration budget tracker.

    heat_seconds is an optional wall-clock time budget ("Heat", issue #585)
    layered on top of the iteration count. At HEAT_SOFT_DEADLINE_RATIO of the
    budget, the loop stops starting new tool-calling iterations and returns a
    wrap-up report instead of either an abrupt iteration-budget cutoff or
    risking overshooting heat_seconds mid-iteration.
    """

    max_iterations: int = 90
    current_iteration: int = 0
    start_time: float = field(default_factory=time.time)
    heat_seconds: float | None = None

    def consume(self):
        self.current_iteration += 1
        if self.current_iteration > self.max_iterations:
            raise RuntimeError(
                f"Iteration budget exceeded: {self.current_iteration}/{self.max_iterations}"
            )

    @property
    def remaining(self):
        return self.max_iterations - self.current_iteration

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def heat_soft_expired(self) -> bool:
        return self.heat_seconds is not None and self.elapsed >= self.heat_seconds * HEAT_SOFT_DEADLINE_RATIO

    @property
    def heat_hard_expired(self) -> bool:
        return self.heat_seconds is not None and self.elapsed >= self.heat_seconds


class AgentLoop:
    """SparkleForge Autonomous Agent Loop (Phase 1).

    This class implements the 'Tool Calling Until Completion' pattern from Hermes.
    """

    # Class-level defaults so instances built via AgentLoop.__new__() (as some
    # lightweight unit tests do, to skip the heavy real __init__) still have
    # these attributes — accessed as "may be None" throughout, same as
    # intent_guardrail already was before this class existed.
    mode_controller = None
    method_resolver = None
    intent_guardrail = None
    overseer = None

    AUTONOMOUS_PROBLEM_SOLVING_CONTRACT = """
Autonomous problem-solving contract:
- Operate as a self-directed execution agent, not a conversational assistant.
- Do not ask the user for clarification while tools or reasonable assumptions can move the task forward.
- If inputs are ambiguous, choose the most conservative useful interpretation and proceed.
- Use tools iteratively until the task is solved, a validated partial result is available, or a hard blocker is reached.
- If a tool fails, record the failure, try a different viable tool or approach, and continue.
- Final output must be the best available answer/result, with assumptions and hard blockers stated briefly.
"""

    def __init__(
        self,
        orchestrator: MultiModelOrchestrator | None = None,
        plan_first: bool = False,
    ):
        from collections import deque
        from dataclasses import dataclass, field
        from src.core.llm_manager import MultiModelOrchestrator
        from src.core.guard.guard_plane import GuardPlane

        self.orchestrator = orchestrator or MultiModelOrchestrator()
        self.mailbox = get_global_mailbox()
        self.agent_id = getattr(orchestrator, "agent_id", "default_agent")
        self.context_id = getattr(orchestrator, "context_id", "default_context")
        self._paused = False
        self._cancelled = False
        self.edge_turn_counts: Dict[str, int] = {}
        # PLAN_FIRST (#1340): a coworker session dropped into an unfamiliar
        # repo starts investigating tools before writing anything. Callers
        # opt in per entry point (e.g. the coworker/work path) rather than
        # this defaulting True everywhere, since research/single-agent runs
        # that never write files have nothing to gate.
        self._plan_first = plan_first
        self.mcp_hub: UniversalMCPHub = get_mcp_hub()

        self.guard_plane = GuardPlane()

        # Phase 3: Context Compression
        from src.core.context_compressor import ContextCompressor

        self.compressor = ContextCompressor(self.orchestrator)

        # Phase 6: Persistent Memory
        from src.core.memory.persistent import PersistentMemory

        from src.core.anvil.method_resolver import MethodResolver
        from src.core.anvil.mode_controller import ModeController

        self.memory = PersistentMemory()
        self.mode_controller = ModeController(plan_first=self._plan_first)
        self.method_resolver = MethodResolver(
            handler_registry=self._build_method_resolver_registry()
        )
        self.intent_guardrail = None

        # FailureMemory & Backtracking Engine (issue #1740)
        self.failure_memory = deque(maxlen=20)
        self.consecutive_tool_failures = {}
        self.consecutive_no_progress_iterations = 0
        self.working_tree_snapshots = []

        # Register diagnostic meta-tools or ensure hub can list available tools
        try:
            registry_tools = getattr(getattr(self.mcp_hub, "registry", None), "tools", {}) or {}
            self.available_tools_list = list(registry_tools.keys())
        except Exception:
            self.available_tools_list = []

        self._save_working_tree_snapshot("initial")

        # GreedyOverseerAgent wiring (issue #1038): monitor token budgets and
        # step limits. The single attribute is named ``overseer`` (matching the
        # LLM/shared-memory config that may be unavailable in lightweight test
        # harnesses; a None overseer is treated as a no-op throughout the loop.
        try:
            from src.agents.greedy_overseer_agent import GreedyOverseerAgent

            self.overseer = GreedyOverseerAgent(max_iterations=15)
        except Exception as e:
            logger.warning("[AgentLoop] GreedyOverseerAgent unavailable: %s", e)
            self.overseer = None

    async def run_conversation(
        self,
        messages: List[Dict[str, Any]],
        task_type: TaskType = TaskType.RESEARCH,
        max_iterations: int = 20,
        system_message: str | None = None,
        heat_seconds: float | None = None,
        session_id: str | None = None,
    ) -> Dict[str, Any]:
        """Runs the autonomous loop.

        session_id: when given, each model call's real $ cost (Anvil Phase A-1)
        is recorded against that session's SessionControl quota.

        heat_seconds: optional wall-clock time budget ("Heat", issue #585).
        When set, the loop stops starting new iterations once
        HEAT_SOFT_DEADLINE_RATIO of the budget has elapsed and returns a
        wrap-up report summarizing what was completed/failed/remaining,
        instead of running until max_iterations or being cut off mid-task.
        """
        from src.core.error_classifier import ErrorCategory, ErrorClassifier

        budget = IterationBudget(max_iterations=max_iterations, heat_seconds=heat_seconds)
        tool_results: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = []
        tool_calls_count = 0
        last_tool_call_signature: tuple[str, str] | None = None
        recent_tool_signatures: deque[set[tuple[str, str]]] = deque(maxlen=SIGNATURE_WINDOW_SIZE)
        stuck_repeat_count = 0
        # Momentum guard (Anvil Phase Mu, #1216): MAX_STUCK_TOOL_REPEATS only
        # catches the *same* call repeated back-to-back. It misses the pattern
        # observed live against lfdb -- re-reading the same handful of files
        # every iteration with slightly different ordering/args, forever,
        # because context compression erases the memory of having already
        # read them. Track distinct (tool, args) signatures against the same
        # bounded recent_tool_signatures window used for stuck-loop detection
        # (issue #1309: an unbounded all-time set caused OOM in long-running
        # loops) -- an iteration that contributes zero signatures outside the
        # recent window is zero-momentum regardless of whether any single
        # call repeats.
        # ponytail: window-bounded "seen recently" instead of true "ever seen
        # this run" -- a signature could resurface after scrolling out of the
        # window and register as "new" again. Acceptable: the goal is
        # detecting sustained stagnation, not exact novelty tracking. Widen
        # SIGNATURE_WINDOW_SIZE if false negatives show up in practice.
        stagnant_iterations = 0
        MOMENTUM_STAGNATION_THRESHOLD = 2

        # Circuit breaker for repetitive non-productive loops
        consecutive_stagnant_cycles = 0

        # Ensure MCP is initialized
        try:
            await self.mcp_hub.initialize_mcp()
        except Exception as e:
            logger.warning("[AgentLoop] MCP initialization failed: %s", e)
            errors.append({"type": "mcp_initialization_failed", "message": str(e)})

        # Get tool schemas in OpenAI format
        tools = self._get_openai_tools()

        system_message = self._build_autonomous_system_message(system_message)
        
        # Inject diagnostic/reflection capabilities instruction
        system_message = self._enhance_system_message_with_failure_guidance(system_message)

        # Phase 6: Load persistent memory
        mem_context = self.memory.get_context_block()
        if mem_context:
            system_message = (system_message or "") + "\n\n" + mem_context

        # Prepare history
        history = list(messages)
        retry_count = 0
        max_retries = 3
        tool_capable_waits = 0

        while budget.remaining > 0 and not budget.heat_hard_expired:
            if budget.heat_soft_expired:
                logger.info(
                    "[AgentLoop] Heat soft deadline reached (%.0fs elapsed of %.0fs budget); "
                    "wrapping up instead of starting a new iteration",
                    budget.elapsed,
                    budget.heat_seconds,
                )
                return self._build_result(
                    success=True,
                    content=self._build_heat_wrap_up_content(tool_results, errors),
                    iterations=budget.current_iteration,
                    history=history,
                    metadata={
                        "heat_expired": True,
                        "heat_report": self._build_heat_report(budget, tool_results, errors),
                    },
                    tool_calls_count=tool_calls_count,
                    tool_results=tool_results,
                    errors=errors,
                )

            budget.consume()
            logger.info(f"[AgentLoop] Iteration {budget.current_iteration}/{max_iterations}")

            # Drain mailbox for directives (steer, pause, resume, cancel)
            directives = self.mailbox.drain(self.agent_id)
            for d in directives:
                dtype = d.get("type")
                payload = d.get("payload")
                if dtype == "pause":
                    self._paused = True
                    logger.info(f"Agent {self.agent_id} paused via mailbox.")
                elif dtype == "resume":
                    self._paused = False
                    logger.info(f"Agent {self.agent_id} resumed via mailbox.")
                elif dtype == "cancel":
                    self._cancelled = True
                    logger.info(f"Agent {self.agent_id} cancelled via mailbox.")
                elif dtype == "steer":
                    if isinstance(payload, str):
                        history.append({"role": "system", "content": f"[Steering Directive]: {payload}"})
                    elif isinstance(payload, dict):
                        history.append(payload)
                    logger.info(f"Agent {self.agent_id} injected steering directive: {payload}")

            if self._cancelled:
                logger.warning(f"Agent {self.agent_id} terminating due to cancel directive.")
                try:
                    from src.core.swarm.blackboard import get_global_blackboard
                    bb = get_global_blackboard(self.context_id)
                    bb.release_leases_by_owner(self.agent_id)
                except Exception:
                    pass
                return self._build_result(
                    success=False,
                    content="Agent terminated due to cancel directive via mailbox.",
                    iterations=budget.current_iteration,
                    history=history,
                    metadata={"cancelled": True},
                    errors=errors,
                    error="cancelled",
                )

            while self._paused:
                await asyncio.sleep(0.1)
                directives = self.mailbox.drain(self.agent_id)
                for d in directives:
                    dtype = d.get("type")
                    if dtype == "resume":
                        self._paused = False
                        logger.info(f"Agent {self.agent_id} resumed via mailbox while paused.")
                    elif dtype == "cancel":
                        self._cancelled = True
                        self._paused = False
                        logger.info(f"Agent {self.agent_id} cancelled via mailbox while paused.")
                if self._cancelled:
                    break

            self._apply_mode_to_messages(history)
            await self._guard_intent(history)
            ask_user_result = await self._oversee_iteration(
                budget, history, tool_results, errors, tool_calls_count, task_type
            )
            if ask_user_result is not None:
                return ask_user_result

            hitl_pause_result = self._pause_for_hitl_collaborative_if_needed(
                budget, history, tool_results, tool_calls_count, errors
            )
            if hitl_pause_result is not None:
                return hitl_pause_result

            # Phase 3: Compress context if needed (background -- #1335: a
            # blocking summarization call was eating up to 12% of a
            # session's heat budget doing nothing but waiting on it)
            history = await self.compressor.compress_if_needed_background(history)

            # Step 1: Call LLM with Resilience (Phase 4)
            try:
                last_msg = history[-1]["content"] if history else ""
                prev_msgs = history[:-1] if len(history) > 1 else []

                result: ModelResult = await self.orchestrator.execute_with_model(
                    prompt=last_msg,
                    task_type=task_type,
                    model_name=self._select_tool_capable_model(task_type) if tools else None,
                    system_message=system_message,
                    history_messages=prev_msgs,
                    tools=tools if tools else None,
                    tool_choice="auto" if tools else None,
                )

                # Success - reset retry count
                retry_count = 0

                if session_id:
                    try:
                        from src.core.session_control import get_session_control

                        get_session_control().record_usage(session_id, cost=result.cost)
                    except Exception:
                        logger.warning("[AgentLoop] usage recording failed", exc_info=True)

            except Exception as e:
                category = ErrorClassifier.classify(e)
                logger.warning(f"[AgentLoop] Error detected: {category.value} - {e}")

                if category == ErrorCategory.RETRYABLE and retry_count < max_retries:
                    retry_count += 1
                    wait_time = 2**retry_count
                    logger.info(f"Retrying in {wait_time}s... ({retry_count}/{max_retries})")
                    await asyncio.sleep(wait_time)
                    budget.current_iteration -= 1  # Don't count retry as iteration
                    continue
                elif category == ErrorCategory.CONTEXT_LIMIT:
                    # Force compression and retry. Discard any in-flight
                    # background compaction first (#1335) -- it snapshotted
                    # an offset into the history list we're about to replace
                    # outright, so splicing its result in later would
                    # misalign against the new list.
                    logger.info("Context limit hit. Forcing EXTREME compression.")
                    self.compressor.discard_pending_background_compaction()
                    history = await self.compressor.compress_by_summarization(history)
                    continue
                else:
                    # Fatal or max retries
                    errors.append(
                        {
                            "type": "model_execution_failed",
                            "category": category.value,
                            "message": str(e),
                        }
                    )
                    return self._build_result(
                        success=False,
                        content=f"Execution failed due to {category.value}: {str(e)}",
                        iterations=budget.current_iteration,
                        history=history,
                        metadata={"error_category": category.value},
                        tool_calls_count=tool_calls_count,
                        tool_results=tool_results,
                        errors=errors,
                        error=str(e),
                    )

            content = result.content
            metadata = result.metadata or {}
            tool_calls = self._normalize_tool_calls(metadata.get("tool_calls", []))
            tool_calls_count += len(tool_calls)

            # Add Assistant response to history
            # (잘린/불량 JSON 인자를 그대로 넣으면 이후 모든 API 호출이 400으로 오염됨)
            assistant_msg = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = self._sanitize_tool_calls_for_history(tool_calls)
            history.append(assistant_msg)
            logger.debug(
                "[AgentLoop] Assistant content: %s | tool_calls requested: %d",
                (content[:300] if content else "(empty)"),
                len(tool_calls),
            )

            if not tool_calls:
                # Tool 불가 provider로 폴백된 응답은 '완료'로 인정하지 않는다.
                # (예: NIM 429 → Gemini 폴백 시 파일 수정 없이 완료 보고하는 환각 방지)
                if tools and not self._is_tool_capable_result(result):
                    # Waiting only helps if a tool-capable provider can come back
                    # from its rate limit; with none registered it never will (#2131).
                    if (
                        tool_capable_waits < 3
                        and budget.remaining > 0
                        and self._has_tool_capable_provider()
                    ):
                        tool_capable_waits += 1
                        history.pop()  # 폴백 응답은 히스토리에서 제거
                        logger.warning(
                            "[AgentLoop] Non-tool-capable model %s answered without tool calls; "
                            "waiting 35s for tool-capable provider (%d/3)",
                            result.model_used,
                            tool_capable_waits,
                        )
                        await asyncio.sleep(35)
                        continue
                    errors.append(
                        {
                            "type": "tool_capable_model_unavailable",
                            "message": f"Final answer produced by non-tool-capable model {result.model_used}",
                        }
                    )
                    metadata["tool_capable_model_unavailable"] = True
                # No tool calls, we are done
                if tools:
                    metadata.setdefault("tool_calling_disabled_reason", "model_returned_no_tool_calls")
                return self._build_result(
                    success=True,
                    content=content,
                    iterations=budget.current_iteration,
                    history=history,
                    metadata=metadata,
                    tool_calls_count=tool_calls_count,
                    tool_results=tool_results,
                    errors=errors,
                )

            # Step 3: Execute tools
            new_signature_this_iteration = False
            for tool_call in tool_calls:
                model_tool_name = tool_call.get("function", {}).get("name")
                tool_name = self._tool_alias_map().get(model_tool_name, model_tool_name)
                arguments_str = tool_call.get("function", {}).get("arguments", "{}")
                arguments: Dict[str, Any]
                try:
                    arguments = (
                        json.loads(arguments_str)
                        if isinstance(arguments_str, str)
                        else arguments_str
                    )
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must decode to a JSON object")
                except json.JSONDecodeError:
                    tool_exec_result = {
                        "success": False,
                        "error": f"Invalid JSON tool arguments: {arguments_str}",
                        "tool_name": tool_name,
                    }
                    errors.append(
                        {
                            "type": "invalid_tool_arguments",
                            "tool_name": tool_name,
                            "message": tool_exec_result["error"],
                        }
                    )
                    self._append_tool_result(
                        history, tool_call, tool_name, tool_exec_result, tool_results
                    )
                    continue
                except ValueError as e:
                    tool_exec_result = {
                        "success": False,
                        "error": str(e),
                        "tool_name": tool_name,
                    }
                    errors.append(
                        {
                            "type": "invalid_tool_arguments",
                            "tool_name": tool_name,
                            "message": str(e),
                        }
                    )
                    self._append_tool_result(
                        history, tool_call, tool_name, tool_exec_result, tool_results
                    )
                    continue

                if not tool_name:
                    tool_exec_result = {
                        "success": False,
                        "error": "Tool call missing function.name",
                        "tool_name": None,
                    }
                    errors.append(
                        {"type": "missing_tool_name", "message": tool_exec_result["error"]}
                    )
                    self._append_tool_result(
                        history, tool_call, tool_name, tool_exec_result, tool_results
                    )
                    continue

                normalized_args = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
                if len(normalized_args) > SIGNATURE_ARGS_MAX_LEN:
                    normalized_args = normalized_args[:SIGNATURE_ARGS_MAX_LEN]
                call_signature = (tool_name, normalized_args)
                current_window = recent_tool_signatures[-1] if recent_tool_signatures else set()
                if call_signature == last_tool_call_signature or call_signature in current_window:
                    stuck_repeat_count += 1
                else:
                    stuck_repeat_count = 0
                if not any(call_signature in w for w in recent_tool_signatures):
                    new_signature_this_iteration = True
                last_tool_call_signature = call_signature
                if not recent_tool_signatures:
                    recent_tool_signatures.append(set())
                recent_tool_signatures[-1].add(call_signature)

                if stuck_repeat_count >= MAX_STUCK_TOOL_REPEATS:
                    logger.warning(
                        "[AgentLoop] Stuck loop detected: %s called %d times consecutively "
                        "with identical arguments: %s",
                        tool_name,
                        stuck_repeat_count + 1,
                        normalized_args[:500],
                    )
                    errors.append(
                        {
                            "type": "stuck_loop",
                            "tool_name": tool_name,
                            "message": (
                                f"Agent repeated {tool_name} {stuck_repeat_count + 1} times "
                                "consecutively with identical arguments and no progress."
                            ),
                        }
                    )
                    return self._build_result(
                        success=False,
                        content=(
                            f"Stuck loop detected: {tool_name} repeated "
                            f"{stuck_repeat_count + 1} times consecutively without progress."
                        ),
                        iterations=budget.current_iteration,
                        history=history,
                        metadata={"error_category": "stuck_loop", "stuck_tool": tool_name},
                        tool_calls_count=tool_calls_count,
                        tool_results=tool_results,
                        errors=errors,
                        error="stuck_loop",
                    )

                if stuck_repeat_count > 0:
                    history.append(
                        {
                            "role": "system",
                            "content": (
                                f"You have already called `{tool_name}` with the same "
                                f"arguments {stuck_repeat_count} time(s) in a row and received "
                                "the same result. Try a different approach or tool instead of "
                                "repeating this call."
                            ),
                        }
                    )

                if (
                    self.mode_controller is not None
                    and self.mode_controller.is_write_blocked()
                    and _infer_required_capability(tool_name) in ("write_file", "execute_shell")
                ):
                    # PLAN_FIRST (#1340): block the first write/shell action
                    # until at least one investigative (non-write) tool call
                    # has actually run -- not a hardcoded file, just "look
                    # before you leap". Doesn't count against record_failure
                    # or capability resolution; it's a policy gate, not a
                    # real tool failure.
                    logger.info(
                        "[AgentLoop] PLAN_FIRST: blocking %s until an investigative "
                        "tool call has run",
                        tool_name,
                    )
                    tool_exec_result = {
                        "success": False,
                        "error": (
                            f"Blocked: still in the planning phase. Investigate this "
                            f"project first (read whatever files, docs, or project "
                            f"structure you judge relevant to understand it) before "
                            f"calling {tool_name} or any other write/shell action -- "
                            "your next tool call after that investigation will be "
                            "allowed."
                        ),
                    }
                    self._append_tool_result(
                        history, tool_call, tool_name, tool_exec_result, tool_results
                    )
                    continue

                logger.info(f"[AgentLoop] Executing tool: {tool_name}")
                logger.debug("[AgentLoop] Tool args for %s: %s", tool_name, arguments)
                try:
                    # Anvil Phase Η-1: Connect AnomalyDetector via GuardPlane.check_and_execute
                    # for single-node path execution anomaly/guard tracking.
                    guard_res = await self.guard_plane.check_and_execute(
                        agent_id=self.agent_id,
                        capability_name=tool_name,
                        command=str(arguments),
                        description=f"Single-node execution of {tool_name}",
                    )
                    if guard_res and guard_res.get("blocked"):
                        raise RuntimeError(f"Blocked by GuardPlane AnomalyDetector: {guard_res.get('reason', 'anomaly detected')}")
                    tool_exec_result = await self.mcp_hub.execute_tool(tool_name, arguments)
                    tool_succeeded = (
                        tool_exec_result.get("success", True)
                        if isinstance(tool_exec_result, dict)
                        else True
                    )
                    # Handle tool errors returned as dict {"success": False, ...}
                    if isinstance(tool_exec_result, dict) and tool_exec_result.get("success") is False:
                        tool_succeeded = False
                    
                    tool_succeeded = (
                        tool_exec_result.get("success", True)
                        if isinstance(tool_exec_result, dict)
                        else True
                    )
                    if self.mode_controller:
                        if tool_succeeded:
                            self.mode_controller.record_success()
                        else:
                            self.mode_controller.record_failure()
                        
                        # PLAN_FIRST: Only explicit submit_plan() call approves the plan.
                        # No implicit approval on investigative tool success.
                        if self.mode_controller.is_plan_first() and tool_name == "submit_plan":
                            # submit_plan() logic is handled by the tool executor;
                            # here we just ensure we don't auto-approve.
                            pass
                    await self._record_resolved_capability(tool_name, success=tool_succeeded)
                except Exception as e:
                    logger.error(f"Tool execution failed: {tool_name} - {e}")
                    tool_exec_result = {"success": False, "error": str(e)}
                    errors.append(
                        {
                            "type": "tool_execution_failed",
                            "tool_name": tool_name,
                            "message": str(e),
                        }
                    )
                    if self.mode_controller:
                        self.mode_controller.record_failure()
                    if self.mode_controller is not None and self.mode_controller.is_plan_first():
                        self.mode_controller.submit_plan(False, feedback="tool execution failed")

                self._append_tool_result(history, tool_call, tool_name, tool_exec_result, tool_results)

                # --- FailureMemory & Backtracking Engine (issue #1740) ---
                is_failure = not tool_succeeded or "error" in tool_exec_result or not tool_exec_result.get("success", True)
                if is_failure:
                    err_msg = tool_exec_result.get("error") or tool_exec_result.get("message") or "Unknown tool error"
                    self.failure_memory.append({"tool": tool_name, "args": arguments, "error": err_msg})
                    self.consecutive_tool_failures[tool_name] = self.consecutive_tool_failures.get(tool_name, 0) + 1
                    
                    # After 2 consecutive identical or related tool failures -> reflection mode injection
                    if self.consecutive_tool_failures[tool_name] >= 2:
                        logger.warning(f"[AgentLoop] 2 consecutive failures for tool {tool_name}. Entering reflection mode.")
                        history.append({
                            "role": "system",
                            "content": (
                                f"REFLECTION MODE DIAGNOSIS: Tool `{tool_name}` has failed {self.consecutive_tool_failures[tool_name]} times consecutively. "
                                f"Last error: {err_msg}. "
                                f"Available tools/alternative strategies should be reviewed. "
                                f"Use diagnostic tools (`inspect_path`, `list_directory`, `env_vars`, or `list_available_tools`) to diagnose root cause and try a different approach."
                            )
                        })
                else:
                    self.consecutive_tool_failures[tool_name] = 0

            if new_signature_this_iteration:
                stagnant_iterations = 0
                consecutive_stagnant_cycles = 0
                self.consecutive_no_progress_iterations = 0
            else:
                stagnant_iterations += 1
                consecutive_stagnant_cycles += 1
                self.consecutive_no_progress_iterations += 1
                logger.warning(
                    "[AgentLoop] No progress iteration count: %d",
                    self.consecutive_no_progress_iterations,
                )
                
                # After 3 consecutive no-progress iterations -> perform working tree rollback and try different approach
                if self.consecutive_no_progress_iterations >= 3:
                    logger.warning("[AgentLoop] 3 consecutive no-progress iterations reached! Performing working tree rollback.")
                    rollback_success = self._rollback_working_tree()
                    self.consecutive_no_progress_iterations = 0
                    history.append({
                        "role": "system",
                        "content": (
                            f"BACKTRACKING ENGINE TRIGGERED: 3 consecutive no-progress iterations detected. "
                            f"Working tree rollback was {'successful' if rollback_success else 'attempted'}. "
                            "You must now try a completely different approach or strategy to solve the user's task."
                        )
                    })

                logger.warning(
                    "[AgentLoop] Zero-momentum iteration %d/%d: every tool call this "
                    "turn repeats a signature already seen earlier in the run",
                    stagnant_iterations,
                    MOMENTUM_STAGNATION_THRESHOLD,
                )
                if consecutive_stagnant_cycles >= 4:
                    logger.error("[AgentLoop] Circuit breaker triggered: excessive stagnation. Resetting context.")
                    history = await self.compressor.compress_by_summarization(history)
                    history.append({
                        "role": "system",
                        "content": "Circuit breaker triggered: loop was stuck in a non-productive cycle. Context has been reset to force a new approach."
                    })
                    consecutive_stagnant_cycles = 0

                if stagnant_iterations >= MOMENTUM_STAGNATION_THRESHOLD:
                    stagnant_iterations = 0
                    history.append(
                        {
                            "role": "system",
                            "content": (
                                "Momentum check: your last "
                                f"{MOMENTUM_STAGNATION_THRESHOLD} turns only repeated tool "
                                "calls (same tool+arguments) you already made earlier in "
                                "this run. No new information was gathered. Do not "
                                "re-read or re-list anything you have already seen. "
                                "Immediately take the next concrete forward action "
                                "(e.g. edit_file/write_file/git_commit/git_push, or an "
                                "equivalent action tool) or, if you already have enough "
                                "to answer, stop calling tools and give your final answer "
                                "now."
                            ),
                        }
                    )

        if budget.heat_hard_expired:
            # Safety net: a single iteration ran long enough to cross the hard
            # heat deadline before the soft-deadline check could catch it. This
            # also fires when the iteration budget ran out on the very same
            # tick -- time was still the binding constraint on an incomplete
            # run either way, so it's reported as a heat cutoff, not a success.
            logger.warning(
                "[AgentLoop] Heat hard deadline reached (%.0fs elapsed of %.0fs budget)",
                budget.elapsed,
                budget.heat_seconds,
            )
            errors.append(
                {"type": "heat_hard_deadline_exceeded", "message": "Heat hard deadline reached"}
            )
            return self._build_result(
                success=False,
                content=self._build_heat_wrap_up_content(tool_results, errors),
                iterations=budget.current_iteration,
                history=history,
                metadata={
                    "heat_expired": True,
                    "heat_hard_cutoff": True,
                    "iterations_exhausted": budget.remaining <= 0,
                    "error_category": "heat_hard_deadline_exceeded",
                    "heat_report": self._build_heat_report(budget, tool_results, errors),
                },
                tool_calls_count=tool_calls_count,
                tool_results=tool_results,
                errors=errors,
            )

        # Loop exited purely because iterations ran out, with the hard heat
        # deadline (if any) still not crossed.
        if budget.heat_soft_expired:
            errors.append(
                {
                    "type": "iteration_budget_exceeded",
                    "message": "Max iterations reached after crossing the heat soft deadline",
                }
            )
        else:
            errors.append({"type": "iteration_budget_exceeded", "message": "Max iterations reached"})
        return self._build_result(
            success=False,
            content="Iteration budget exceeded.",
            iterations=budget.current_iteration,
            history=history,
            metadata={
                "error_category": "iteration_budget_exceeded",
                "iteration_exhausted": True,
            },
            tool_calls_count=tool_calls_count,
            tool_results=tool_results,
            errors=errors,
            error="Max iterations reached",
        )

    def _build_heat_report(
        self,
        budget: "IterationBudget",
        tool_results: List[Dict[str, Any]],
        errors: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Summarize what was completed/failed/remaining when a Heat time budget expires.

        Built from tool_results/errors -- the loop's own real, live-tracked
        execution record -- rather than any of the separate (and currently
        unpopulated) session/task-dashboard tracking systems elsewhere in the
        codebase.
        """
        completed = [
            {"tool": r.get("tool_name"), "summary": _summarize_tool_result(r)}
            for r in tool_results
            if r.get("success", True)
        ]
        failed = [
            {"tool": r.get("tool_name"), "error": r.get("error", "unknown error")}
            for r in tool_results
            if not r.get("success", True)
        ]

        if failed:
            next_action = (
                f"Investigate {len(failed)} failed tool call(s) before continuing "
                f"(most recent: {failed[-1]['tool']} -- {failed[-1]['error']})."
            )
        elif completed:
            next_action = (
                "Resume this goal with additional Heat time to continue past the "
                f"{len(completed)} step(s) already completed."
            )
        else:
            next_action = "No tool calls completed in this Heat window; resume with more time or a narrower goal."

        return {
            "elapsed_seconds": round(budget.elapsed, 1),
            "heat_budget_seconds": budget.heat_seconds,
            "iterations_used": budget.current_iteration,
            "completed": completed,
            "failed": failed,
            "errors": errors,
            "next_recommended_action": next_action,
        }

    def _build_heat_wrap_up_content(
        self, tool_results: List[Dict[str, Any]], errors: List[Dict[str, Any]]
    ) -> str:
        """Human-readable summary line used as the result's `content` when Heat expires."""
        completed_count = sum(1 for r in tool_results if r.get("success", True))
        failed_count = len(tool_results) - completed_count
        return (
            f"Heat time budget reached. Completed {completed_count} tool call(s)"
            + (f", {failed_count} failed" if failed_count else "")
            + ". See metadata.heat_report for a full breakdown."
        )

    def _append_tool_result(
        self,
        history: List[Dict[str, Any]],
        tool_call: Dict[str, Any],
        tool_name: str | None,
        tool_exec_result: Dict[str, Any],
        tool_results: List[Dict[str, Any]],
    ) -> None:
        """Record a tool execution in both model history and structured output."""
        if not isinstance(tool_exec_result, dict):
            tool_exec_result = {"success": True, "data": tool_exec_result}

        tool_exec_result.setdefault("tool_name", tool_name)
        tool_results.append(tool_exec_result)

        tool_result_str = json.dumps(tool_exec_result, ensure_ascii=False)
        pruned_result = self.compressor.prune_tool_output(tool_result_str)
        logger.debug("[AgentLoop] Tool result for %s: %s", tool_name, pruned_result[:500])

        history.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.get("id"),
                "name": tool_name,
                "content": pruned_result,
            }
        )

    def _build_result(
        self,
        *,
        success: bool,
        content: str,
        iterations: int,
        history: List[Dict[str, Any]],
        metadata: Dict[str, Any] | None = None,
        tool_calls_count: int = 0,
        tool_results: List[Dict[str, Any]] | None = None,
        errors: List[Dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> Dict[str, Any]:
        """Return the stable public result shape used by harness/orchestrator nodes."""
        result = {
            "success": success,
            "content": content,
            "metadata": metadata or {},
            "iterations": iterations,
            "history": history,
            "tool_calls_count": tool_calls_count,
            "tool_results": tool_results or [],
            "errors": errors or [],
        }
        if error:
            result["error"] = error
        return result

    @staticmethod
    def _sanitize_tool_calls_for_history(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """히스토리에 저장할 tool_calls의 arguments가 유효한 JSON 문자열임을 보장."""
        sanitized = []
        for tc in tool_calls:
            tc_copy = json.loads(json.dumps(tc))
            fn = tc_copy.get("function", {})
            args = fn.get("arguments", "{}")
            if isinstance(args, str):
                try:
                    json.loads(args)
                except (json.JSONDecodeError, ValueError):
                    fn["arguments"] = "{}"
            else:
                try:
                    fn["arguments"] = json.dumps(args)
                except (TypeError, ValueError):
                    fn["arguments"] = "{}"
            sanitized.append(tc_copy)
        return sanitized

    def _normalize_tool_calls(self, tool_calls: Any) -> List[Dict[str, Any]]:
        """Convert provider-specific tool call objects into OpenAI-like dictionaries."""
        if not tool_calls:
            return []
        normalized = []
        for call in tool_calls:
            if isinstance(call, dict):
                normalized.append(call)
                continue

            function = getattr(call, "function", None)
            if function is not None:
                normalized.append(
                    {
                        "id": getattr(call, "id", None),
                        "type": getattr(call, "type", "function"),
                        "function": {
                            "name": getattr(function, "name", None),
                            "arguments": getattr(function, "arguments", "{}"),
                        },
                    }
                )
                continue

            name = getattr(call, "name", None)
            if name:
                normalized.append(
                    {
                        "id": getattr(call, "id", None),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": getattr(call, "arguments", "{}"),
                        },
                    }
                )
        return normalized


    TOOL_CAPABLE_PROVIDERS = ("nvidia", "openrouter", "groq", "openai", "google")

    def _is_tool_capable_result(self, result: Any) -> bool:
        """응답을 생성한 모델이 tool_calls를 반환할 수 있는 provider인지 확인."""
        models = getattr(self.orchestrator, "models", {}) or {}
        config = models.get(getattr(result, "model_used", None))
        provider = getattr(config, "provider", None)
        if provider is None:
            provider = ((getattr(result, "metadata", None) or {}).get("provider"))
        return provider in self.TOOL_CAPABLE_PROVIDERS

    def _has_tool_capable_provider(self) -> bool:
        """Whether any registered model belongs to a tool-capable provider, rate-limited or not."""
        models = getattr(self.orchestrator, "models", {}) or {}
        return any(getattr(c, "provider", None) in self.TOOL_CAPABLE_PROVIDERS for c in models.values())

    def _select_tool_capable_model(self, task_type: TaskType) -> str | None:
        """Prefer providers that can return OpenAI-compatible tool_calls (rate-limited 제외)."""
        models = getattr(self.orchestrator, "models", {}) or {}
        limited = getattr(self.orchestrator, "_is_provider_rate_limited", lambda _p: False)
        for provider in self.TOOL_CAPABLE_PROVIDERS:
            if limited(provider):
                continue
            for name, config in models.items():
                if getattr(config, "provider", None) != provider:
                    continue
                capabilities = getattr(config, "capabilities", []) or []
                if task_type in capabilities:
                    return name
        return None

    def _build_autonomous_system_message(self, system_message: str | None) -> str:
        if system_message:
            return f"{system_message.strip()}\n\n{self.AUTONOMOUS_PROBLEM_SOLVING_CONTRACT.strip()}"
        return self.AUTONOMOUS_PROBLEM_SOLVING_CONTRACT.strip()

    def _enhance_system_message_with_failure_guidance(self, system_message: str | None) -> str:
        failure_guidance = """
Diagnostic & Self-Reflection Capabilities (Anti-Stuck Loop):
- You have access to diagnostic tools (`inspect_path`, `list_directory`, `env_vars`, `list_available_tools`).
- If a tool execution fails (e.g., FileExistsError, permission denied, unknown tool), do NOT repeat the same failing action.
- After 2 consecutive tool failures, enter reflection mode, diagnose the root cause, check available tools, and pick an alternative strategy.
- After 3 consecutive no-progress iterations, a working tree rollback is automatically triggered and you must adopt a completely different approach.
"""
        if system_message:
            return f"{system_message.strip()}\n\n{failure_guidance.strip()}"
        return failure_guidance.strip()

    def _save_working_tree_snapshot(self, tag: str = "checkpoint") -> None:
        """Save filesystem snapshot / git stash checkpoint for backtracking."""
        try:
            import subprocess
            # Check if git repo
            res = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                subprocess.run(["git", "add", "-A"], capture_output=True, timeout=5)
                commit_res = subprocess.run(
                    ["git", "commit", "-m", f"sparkleforge-snapshot-{tag}-{time.time()}", "--allow-empty"],
                    capture_output=True, text=True, timeout=5
                )
                if commit_res.returncode == 0:
                    # get last commit hash
                    h_res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=3)
                    if h_res.returncode == 0:
                        self.working_tree_snapshots.append(h_res.stdout.strip())
        except Exception as e:
            logger.debug("[AgentLoop] Failed to save working tree snapshot: %s", e)

    def _rollback_working_tree(self) -> bool:
        """Rollback working tree to a previous stable snapshot."""
        try:
            import subprocess
            if len(self.working_tree_snapshots) > 0:
                target_commit = self.working_tree_snapshots[-1]
                res = subprocess.run(["git", "reset", "--hard", target_commit], capture_output=True, text=True, timeout=5)
                if res.returncode == 0:
                    logger.info("[AgentLoop] Successfully rolled back working tree to snapshot %s", target_commit)
                    return True
            else:
                # Fallback: git reset HEAD hard or clean
                res = subprocess.run(["git", "reset", "--hard", "HEAD"], capture_output=True, text=True, timeout=5)
                return res.returncode == 0
        except Exception as e:
            logger.warning("[AgentLoop] Working tree rollback failed: %s", e)
        return False

    def list_available_tools(self) -> List[str]:
        """Meta-tool for tool availability introspection."""
        try:
            registry_tools = getattr(getattr(self.mcp_hub, "registry", None), "tools", {}) or {}
            return list(registry_tools.keys())
        except Exception:
            return getattr(self, "available_tools_list", [])

    def inspect_path(self, path: str) -> Dict[str, Any]:
        """Diagnostic tool to inspect a file or directory path."""
        import os
        try:
            exists = os.path.exists(path)
            if not exists:
                return {"success": False, "error": f"Path does not exist: {path}"}
            is_dir = os.path.isdir(path)
            is_file = os.path.isfile(path)
            size = os.path.getsize(path) if is_file else None
            contents = os.listdir(path) if is_dir else None
            return {
                "success": True,
                "path": path,
                "exists": True,
                "is_directory": is_dir,
                "is_file": is_file,
                "size": size,
                "directory_contents": contents,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    # Docker 샌드박스가 필요한 도구 (샌드박스 불가 시 노출 제외)
    SANDBOX_TOOLS = ("python_coder", "code_interpreter")

    def _sandbox_available(self) -> bool:
        """Docker 샌드박스 실행 가능 여부 (결과 캐시)."""
        if not hasattr(self, "_sandbox_ok"):
            try:
                from src.core.sandbox.docker_sandbox import get_sandbox

                sandbox = get_sandbox()
                runtime = getattr(sandbox.config, "runtime", None)
                allow_fallback = getattr(sandbox.config, "allow_default_runtime_fallback", False)
                import docker as _docker

                client = _docker.from_env()
                client.ping()
                runtimes = (client.info().get("Runtimes") or {}).keys()
                self._sandbox_ok = (not runtime) or (runtime in runtimes) or allow_fallback
            except Exception:
                self._sandbox_ok = False
            if not self._sandbox_ok:
                logger.warning(
                    "[AgentLoop] Docker sandbox unavailable; hiding sandbox tools %s",
                    self.SANDBOX_TOOLS,
                )
        return self._sandbox_ok

    def _get_openai_tools(self) -> List[Dict[str, Any]]:
        """Converts MCP tools to OpenAI tool format."""
        openai_tools = []
        alias_map: Dict[str, str] = {}
        used_aliases = set()
        registry_tools = getattr(getattr(self.mcp_hub, "registry", None), "tools", {}) or {}
        sandbox_ok = self._sandbox_available()

        for name, info in registry_tools.items():
            if not sandbox_ok and name in self.SANDBOX_TOOLS:
                continue
            alias = self._openai_tool_name(name)
            if alias in used_aliases:
                suffix = 2
                base = alias[:58]
                while f"{base}_{suffix}" in used_aliases:
                    suffix += 1
                alias = f"{base}_{suffix}"
            used_aliases.add(alias)
            alias_map[alias] = name

            parameters = getattr(info, "parameters", None) or {"type": "object", "properties": {}}
            if not isinstance(parameters, dict):
                parameters = {"type": "object", "properties": {}}
            else:
                if "properties" not in parameters and parameters:
                    required_fields = [k for k, v in parameters.items() if isinstance(v, dict) and v.get("required")]
                    properties = {}
                    for k, v in parameters.items():
                        if isinstance(v, dict):
                            v_copy = dict(v)
                            v_copy.pop("required", None)
                            properties[k] = v_copy
                        else:
                            properties[k] = v
                    parameters = {
                        "type": "object",
                        "properties": properties,
                    }
                    if required_fields:
                        parameters["required"] = required_fields

            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": alias,
                        "description": getattr(info, "description", ""),
                        "parameters": parameters,
                    },
                }
            )

        self._openai_tool_alias_map = alias_map
        return openai_tools

    def _tool_alias_map(self) -> Dict[str, str]:
        return getattr(self, "_openai_tool_alias_map", {})

    def _openai_tool_name(self, name: str) -> str:
        alias = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64].strip("_")
        return alias or "tool"

    # --- Anvil core wiring helpers ---

    def _apply_mode_to_messages(self, history: List[Dict[str, Any]]) -> None:
        """ModeController의 쓰기 차단 상태를 루프 컨텍스트에 반영."""
        if self.mode_controller is None or not self.mode_controller.is_write_blocked():
            return
        for msg in history:
            if isinstance(msg, dict) and msg.get("role") == "system":
                msg["content"] = (msg.get("content", "") or "") + (
                    "\n\n[ModeController] PLAN_FIRST 모드 - 계획 승인 전까지 쓰기/셸 액션 차단됨. "
                    "이 작업을 이해하는 데 필요하다고 판단되는 파일/문서/구조를 먼저 조사하세요 "
                    "(무엇을 볼지는 스스로 판단). 조사 도구 호출이 한 번 성공하면 자동으로 "
                    "계획이 승인되어 이후 쓰기 액션이 허용됩니다."
                )
                break

    async def _guard_intent(self, history: List[Dict[str, Any]]) -> None:
        """IntentGuardrail로 최근 작업 요약의 의도 정렬을 주기적 진단."""
        if self.intent_guardrail is None:
            return
        if self.mode_controller is None:
            return
        step_index = len([m for m in history if m.get("role") == "tool"])
        if not self.intent_guardrail.should_check(step_index):
            return
        summary = " ".join(
            str(m.get("content", "")) for m in history[-3:] if isinstance(m, dict)
        )
        try:
            assessment = self.intent_guardrail.evaluate(summary)
        except Exception as e:
            logger.warning("[AgentLoop] IntentGuardrail evaluation failed: %s", e)
            return
        if self.intent_guardrail.needs_human_review() and self.mode_controller:
            self.mode_controller.on_intent_review_needed()

    async def _oversee_iteration(
        self,
        budget: "IterationBudget",
        history: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        errors: List[Dict[str, Any]],
        tool_calls_count: int,
        task_type: TaskType,
    ) -> Dict[str, Any] | None:
        """GreedyOverseerAgent hook (issue #1038).

        Monitors token budgets and step limits each iteration. The overseer is
        optional: if it was never constructed (or its config is unavailable),
        this is a no-op. Failures are logged and swallowed so the agent loop
        never depends on the overseer for correctness.

        Returns a result dict to end the run early when the overseer decides
        it needs the human (issue #1300: `ask_user` used to be logged and
        then ignored, so the loop just kept iterating). Returns None to keep
        looping.
        """
        overseer = getattr(self, "overseer", None)
        if overseer is None:
            return None
        # Skip overseer for non-research tasks (e.g., coworker code tasks) --
        # its academic-sourcing requirements cause those tasks to retry forever.
        if task_type not in (TaskType.RESEARCH, TaskType.ANALYSIS):
            return None

        try:
            # Approximate token usage from the pruned history so the overseer
            # has a concrete budget signal without coupling to a tokenizer.
            approx_tokens = sum(
                len(str(m.get("content", ""))) // 4
                for m in history
                if isinstance(m, dict)
            )
            state = {
                "user_request": "",
                "planned_tasks": [],
                "execution_results": tool_results,
                "verified_results": tool_results,
                "quality_assessments": {},
                "overseer_requirements": [],
                "overseer_iterations": budget.current_iteration,
                "completeness_scores": {},
                "approx_token_usage": approx_tokens,
                "iteration_budget": budget.max_iterations,
            }
            updated = await overseer.evaluate_execution_results(state)
            decision = updated.get("overseer_decision")
            if decision and decision != "proceed":
                evaluations = updated.get("overseer_evaluations") or []
                reasoning = evaluations[-1].get("reasoning") if evaluations else decision
                errors.append(
                    {
                        "type": "greedy_overseer_signal",
                        "decision": decision,
                        "iteration": budget.current_iteration,
                        "message": f"GreedyOverseerAgent decision: {decision}",
                    }
                )
                if decision == "ask_user":
                    return self._build_result(
                        success=True,
                        content=f"Need human input before continuing: {reasoning}",
                        iterations=budget.current_iteration,
                        history=history,
                        metadata={"overseer_decision": "ask_user", "waiting_for_user": True},
                        tool_calls_count=tool_calls_count,
                        tool_results=tool_results,
                        errors=errors,
                    )
        except Exception as e:
            logger.warning("[AgentLoop] GreedyOverseerAgent evaluation failed: %s", e)
        return None

    def _pause_for_hitl_collaborative_if_needed(
        self,
        budget: "IterationBudget",
        history: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        tool_calls_count: int,
        errors: List[Dict[str, Any]],
    ) -> Dict[str, Any] | None:
        """Stop the loop once ModeController has switched to HITL_COLLABORATIVE.

        ModeController.on_unresolved_capability()/on_intent_review_needed()/
        record_failure() switched the mode and logged it, but nothing ever
        checked `mode_controller.mode` -- the loop just kept iterating
        autonomously past the switch, making "hitl_collaborative" a label
        with no actual effect (#1337). PLAN_FIRST already gets a real gate
        via is_write_blocked(); this gives HITL_COLLABORATIVE the same
        standing, same shape as the ask_user early-return above.
        """
        if self.mode_controller is None or not self.mode_controller.is_hitl_collaborative():
            return None

        transitions = self.mode_controller.transitions
        reason = transitions[-1].reason if transitions else "execution mode requires human input"
        return self._build_result(
            success=True,
            content=f"Waiting for human input: {reason}",
            iterations=budget.current_iteration,
            history=history,
            metadata={
                "execution_mode": "hitl_collaborative",
                "waiting_for_user": True,
                "mode_switch_reason": reason,
            },
            tool_calls_count=tool_calls_count,
            tool_results=tool_results,
            errors=errors,
        )

    def _build_method_resolver_registry(self) -> Dict[str, Any]:
        """MethodResolver의 handler_registry를 실제 도구 레지스트리로 채운다.

        issue #1259: MethodResolver()를 인자 없이 생성하면 handler_registry가
        빈 dict가 되어, mcp_hub에 정상 등록된 도구도 항상 '미해결'로 오탐지된다.
        여기서 mcp_hub.registry에 등록된 도구 이름을 capability 키로 매핑해
        resolve()가 REGISTERED_HANDLER 단계에서 성공하도록 만든다.
        """
        registry: Dict[str, Any] = {}
        try:
            registry_tools = getattr(getattr(self.mcp_hub, "registry", None), "tools", {}) or {}
            for name in registry_tools:
                registry[name] = lambda *args, _n=name, **kwargs: self.mcp_hub.execute_tool(_n, kwargs)
        except Exception as e:
            logger.warning("[AgentLoop] Failed to build method resolver registry: %s", e)
        return registry

    async def _record_resolved_capability(self, capability: str, success: bool = True) -> None:
        """MethodResolver를 통해 도구 capability 해결 시도를 기록.

        issue #1259/#1260: handler_registry가 실제 도구로 채워진 뒤에는
        resolver 체인 자체가 등록된 도구를 정확히 resolved로 판단하므로
        결과를 덮어쓸 필요가 없다. success=False(예: 존재하지 않는 도구가
        예외 없이 {"success": false}를 반환한 경우)에는 resolver가 찾지
        못한 capability를 억지로 resolved 처리하지 않고 그대로
        on_unresolved_capability 신호를 보존해 HITL 전환이 계속 동작하게 한다.
        """
        if self.method_resolver is None:
            return
        resolved = await self.method_resolver.resolve(capability)
        if not (resolved.resolved and success) and self.mode_controller:
            self.mode_controller.on_unresolved_capability(capability)
