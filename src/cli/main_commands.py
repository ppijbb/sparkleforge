"""CLI subcommand handlers for main.py's argparse dispatch.

Extracted from main.py (Anvil Phase Sigma, issue #507 -- main.py was
3,331 lines with these ~20 handle_*_command functions inlined, one of
the two files #507's Sigma-1 checklist item claimed to have already
split).

`handle_run_command` takes `config` as an explicit parameter rather than
reading a module global: main.py reassigns its module-level `config` via
`global config` after BootstrapGraph runs, and a bare `from main import
config` here would only ever see the pre-bootstrap value. Threading it
through as a parameter (main.py passes its current `config` at the call
site) keeps the exact runtime value main() has calculated, without a
package import depending on main.py's module state.
"""
import asyncio
import json
import logging
import os
import re
import sys
from datetime import datetime
from typing import Any, Dict, List

from src.cli.commands.config import CONFIG_MUTATION_LOCK, _parse_bool
from src.core.autonomous_research_system import (
    WebAppManager,
    project_root,
)
from src.monitoring.system_monitor import HealthMonitor

logger = logging.getLogger(__name__)


async def _resolve_run_session(args) -> tuple[str, str | None]:
    """`--session`/`--continue`를 처리해 세션 ID를 결정하고, 이어가는 경우 이전 컨텍스트를 query에 반영.

    Returns:
        (session_id, error_message). error_message가 있으면 caller가 즉시 중단해야 함.
    """
    resume_id = getattr(args, "session_id", None)
    should_continue = getattr(args, "continue_session", False)

    from src.core.session_control import get_session_control

    if not resume_id and not should_continue:
        new_session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        try:
            get_session_control().register_active_session(new_session_id, getattr(args, "query", ""))
        except RuntimeError as e:
            return "", f"{e}"
        return new_session_id, None

    session_control = get_session_control()

    target_id = resume_id
    if not target_id:
        recent = await session_control.search_sessions(limit=1)
        if not recent:
            return "", "No previous session found to continue (--continue)."
        target_id = recent[0].session_id

    restored_state = await session_control.restore_session(target_id)
    if restored_state is None:
        return "", f"Session not found: {target_id}"

    prior_query = restored_state.get("user_query")
    if prior_query:
        args.query = (
            f"[Continuing session {target_id}]\nPrevious request: {prior_query}\n\n"
            f"New request: {args.query}"
        )
    logger.info(f"Resumed session: {target_id}")
    return target_id, None


async def handle_run_command(args, config):
    """실행 커맨드 처리.

    research/work 여부는 CLI 플래그가 아니라 AgentHarness의 classify/
    TaskRouter(LLM) 노드가 요청마다 직접 판단한다 (`--mode` 플래그 자체를
    제거함). 세션 동시성 쿼터 등록/해제(issue #685)와 실패 시 슬롯 반드시
    해제(issue #763)는 그대로 유지한다.
    """

    def _apply_runtime_overrides() -> None:
        model_override = getattr(args, "model", None)
        if model_override:
            os.environ["SPARKLE_LLM_MODEL_PATH"] = model_override
            if config.llm.provider == "sparkle_llm":
                config.llm.sparkle_llm_model_path = model_override
            else:
                os.environ["LLM_MODEL"] = model_override
                for key in (
                    "PLANNING_MODEL",
                    "REASONING_MODEL",
                    "VERIFICATION_MODEL",
                    "GENERATION_MODEL",
                    "COMPRESSION_MODEL",
                ):
                    os.environ[key] = model_override
                config.llm.primary_model = model_override
                config.llm.planning_model = model_override
                config.llm.reasoning_model = model_override
                config.llm.verification_model = model_override
                config.llm.generation_model = model_override
                config.llm.compression_model = model_override

        max_tokens = getattr(args, "max_tokens", None)
        if max_tokens is not None:
            os.environ["LLM_MAX_TOKENS"] = str(max_tokens)
            config.llm.max_tokens = max_tokens

        depth_override = getattr(args, "depth", None)
        if depth_override:
            os.environ["RESEARCH_DEPTH_PRESET"] = depth_override
            if hasattr(config, "research") and hasattr(config.research, "research_depth"):
                config.research.research_depth.default_preset = depth_override

        autopilot_override = getattr(args, "autopilot", None)
        if autopilot_override is not None:
            if isinstance(autopilot_override, bool):
                b_val = autopilot_override
            else:
                b_val = _parse_bool(str(autopilot_override))
                if b_val is None:
                    logger.warning(
                        "Invalid --autopilot value '%s' (expected true/false/yes/no/1/0/on/off); "
                        "ignoring override.",
                        autopilot_override,
                    )
                    b_val = None
            if b_val is not None:
                os.environ["SPARKLEFORGE_AUTOPILOT_MODE"] = "true" if b_val else "false"
                if hasattr(config, "autopilot_mode"):
                    config.autopilot_mode = b_val

    def _sanitize_embedded_cli_flags(query: str) -> tuple[str, bool]:
        """Query 문자열에 잘못 포함된 CLI 플래그를 제거.

        예: "질문 ... --max-tokens 500 --model foo"
        """
        if not query:
            return query, False
        # Matches "--flag value" and "--flag=value" alike, and end-of-string
        # (a flag isn't guaranteed to be followed by a trailing space).
        flag_re = re.compile(r"(?:^|\s)--(?:max-tokens|model|depth|autopilot)(?:[ =]|$)")
        match = flag_re.search(query)
        if not match:
            return query, False
        cut_at = match.start()
        cleaned = query[:cut_at].strip()
        # CLI 플래그가 제거된 결과가 빈 문자열이더라도, "플래그 제거가 감지됨"은 맞으므로 True 유지.
        # 대신 caller에서 빈 쿼리를 실행하지 않도록 처리한다.
        return cleaned, True

    original_query = getattr(args, "query", "")
    sanitized_query, was_sanitized = _sanitize_embedded_cli_flags(original_query)
    if was_sanitized:
        if not sanitized_query.strip():
            logger.warning(
                "Detected embedded CLI flags inside query text, but removing them left an empty query. "
                "Aborting run to avoid executing a misleading/empty request."
            )
            return 1
        logger.warning("Detected embedded CLI flags inside query text; sanitized query.")
        args.query = sanitized_query

    task_label = getattr(args, "task", None)
    if task_label:
        args.query = f"[{task_label}] {args.query}"

    session_id, session_error = await _resolve_run_session(args)
    if session_error:
        logger.error(session_error)
        return 1

    from src.core.observe.system_collector import (
        check_disk_space_safety,
        check_network_connectivity,
    )
    from src.core.session_control import get_session_control

    # Everything from here on must go through the finally below so the
    # session slot is always released -- including the disk check and
    # _apply_runtime_overrides(), either of which can raise or return early
    # before the old try block (which used to start after both) ever ran.
    try:
        disk_ok, disk_message = check_disk_space_safety()
        if not disk_ok:
            logger.error(disk_message)
            return 1

        network_ok, network_message = check_network_connectivity()
        if not network_ok:
            logger.warning(network_message)

        # Shares config.py's lock with `config set` -- both mutate the same
        # os.environ keys and config-object attributes, and only one of the
        # two paths being guarded still leaves a race between them.
        async with CONFIG_MUTATION_LOCK:
            _apply_runtime_overrides()

        from src.cli.commands.run import run_command as _run_command

        return await _run_command(args, config)

    except Exception as e:
        logger.error(f"Run failed: {e}")
        return 1
    finally:
        get_session_control().release_active_session(session_id)


def parse_heat_duration(duration: str) -> float:
    """Parse a Heat time-budget string ('30m', '1h', '90s', or a bare number of seconds) to seconds.

    Raises ValueError with a clear message on an unparseable input.
    """
    text = duration.strip().lower()
    units = {"s": 1.0, "m": 60.0, "h": 3600.0}
    if text and text[-1] in units:
        value_part, unit = text[:-1], text[-1]
    else:
        value_part, unit = text, "s"
    try:
        value = float(value_part)
    except ValueError:
        raise ValueError(
            f"Invalid --heat duration '{duration}': expected a number optionally "
            "suffixed with s/m/h, e.g. '30m', '1h', '90s'."
        )
    if value <= 0:
        raise ValueError(f"Invalid --heat duration '{duration}': must be greater than 0.")
    return value * units[unit]


def _write_cli_output_file(
    result: Dict[str, Any],
    content: str,
    output_path: str,
    output_format: str | None = None,
) -> None:
    """Persist CLI `run` / `query` results to `--output` in the requested `--format`."""
    from pathlib import Path

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fmt = (output_format or "").strip().lower()
    if not fmt:
        suffix_map = {
            ".json": "json",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".md": "markdown",
            ".markdown": "markdown",
            ".txt": "txt",
        }
        fmt = suffix_map.get(dest.suffix.lower(), "markdown")

    if fmt == "json":
        payload = json.dumps(result, indent=2, ensure_ascii=False, default=str)
        dest.write_text(payload, encoding="utf-8")
        return

    if fmt == "yaml":
        try:
            import yaml
        except ImportError:
            logger.error("PyYAML is not installed. Please install pyyaml or use --format json/markdown.")
            raise RuntimeError("PyYAML is required for YAML output but is not installed.")

        payload = yaml.dump(result, default_flow_style=False, allow_unicode=True)
        dest.write_text(payload, encoding="utf-8")
        return

    if content.strip():
        dest.write_text(
            content if content.endswith("\n") else f"{content}\n",
            encoding="utf-8",
        )


async def _execute_coworker_goal(
    goal: str,
    heat_seconds: float | None = None,
    force_coworker: bool = True,
    output_path: str | None = None,
    output_format: str | None = None,
) -> int:
    """목표를 실행하는 공통 경로.

    force_coworker=True(기본, `work` 커맨드): identity를 "coder"로 고정해
    곧장 autonomous Hermes 루프로 보낸다.
    force_coworker=False(`run` 커맨드): identity/mode를 강제하지 않고
    AgentHarness의 classify/TaskRouter(LLM) 노드가 이 목표가 research인지
    실제 작업인지 요청마다 직접 판단하게 한다. `run`에는 이를 우회하는
    CLI 플래그가 없다 -- 판단은 항상 agent가 한다.
    """
    from src.core.observe.system_collector import (
        check_disk_space_safety,
        check_network_connectivity,
    )

    disk_ok, disk_message = check_disk_space_safety()
    if not disk_ok:
        logger.error(disk_message)
        return 1

    network_ok, network_message = check_network_connectivity()
    if not network_ok:
        logger.warning(network_message)

    if force_coworker:
        logger.info(f"Starting coworker session for: {goal}")
    else:
        logger.info(f"Letting the agent classify and route: {goal}")
    from rich import get_console

    from src.cli.ui.spinner import stage_status
    from src.core.agent_orchestrator import get_orchestrator
    from src.core.session_supervisor import (
        DEFAULT_MAX_RESTARTS,
        file_crash_exhausted_issue,
        run_with_crash_supervision,
    )

    custom_state = {"current_goal": goal}
    if force_coworker:
        custom_state["mode"] = "coworker"

    # issue #1508: without an explicit session_id, AgentOrchestrator.execute()
    # defaults every `work` invocation to the literal "default_session", so
    # concurrent runs collide on the same session state. Generate a unique id
    # per invocation, mirroring _resolve_run_session's pattern for `run`.
    session_id = f"work_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    with stage_status(get_console(), "Working...", ("src.core.agent_harness", "src.core.agent_loop")):
        orchestrator = get_orchestrator()
        # Anvil Phase O: an unhandled crash (not the harness's own
        # success=False reporting, an actual escaped exception) restarts the
        # same session_id up to a few times with backoff, instead of just
        # ending the process.
        result = await run_with_crash_supervision(
            lambda: orchestrator.execute(
                goal,
                session_id=session_id,
                custom_state=custom_state,
                heat_seconds=heat_seconds,
            ),
            session_id=session_id,
            on_exhausted=lambda sid, exc: file_crash_exhausted_issue(
                sid, exc, max_restarts=DEFAULT_MAX_RESTARTS
            ),
        )

    # issue #1506: the harness catches its own failures internally and
    # returns {"success": False, "error": ...} instead of raising, so this
    # was falling through to `return 0` unconditionally -- a rate-limited or
    # otherwise failed run exited clean with no visible error at all.
    from src.cli.cli_result import extract_cli_result_content

    if not result.get("success", True):
        error_message = result.get("error") or "coworker session failed for an unknown reason"
        logger.error(f"Coworker session failed: {error_message}")
        print(f"[FAIL] Coworker session failed: {error_message}")
        return 1

    content = extract_cli_result_content(result)
    print(content)

    if output_path:
        _write_cli_output_file(result, content, output_path, output_format)

    heat_report = result.get("metadata", {}).get("heat_report")
    if heat_report:
        print("\n--- Heat wrap-up report ---")
        print(f"Elapsed: {heat_report['elapsed_seconds']:.0f}s / {heat_report['heat_budget_seconds']:.0f}s budget")
        print(f"Completed: {len(heat_report['completed'])} step(s)")
        for item in heat_report["completed"]:
            print(f"  [OK] {item['tool']}: {item['summary']}")
        if heat_report["failed"]:
            print(f"Failed: {len(heat_report['failed'])} step(s)")
            for item in heat_report["failed"]:
                print(f"  [FAIL] {item['tool']}: {item['error']}")
        print(f"Next recommended action: {heat_report['next_recommended_action']}")

    return 0


async def handle_work_command(args):
    """협업 세션 실행 커맨드 처리"""
    heat_seconds = None
    heat_arg = getattr(args, "heat", None)
    if heat_arg:
        try:
            heat_seconds = parse_heat_duration(heat_arg)
        except ValueError as e:
            logger.error(str(e))
            print(f"[FAIL] {e}")
            return 1
    
    # Generate a unique session ID for this work invocation
    session_id = f"work_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    return await _execute_coworker_goal(" ".join(args.goal), heat_seconds=heat_seconds)


async def handle_work_command_from_query(args):
    """`run --mode work`에서 진입하는 coworker 실행 경로 (query를 goal로 사용)."""
    return await _execute_coworker_goal(getattr(args, "query", "") or "")


async def handle_session_command(args):
    """REPL 밖에서 세션을 조회/관리하는 커맨드 처리 (session list / show / stats / quota)."""
    from rich.console import Console

    from src.cli.commands.session import (
        session_cost_command,
        session_list_command,
        session_quota_command,
        session_show_command,
        session_stats_command,
    )
    from src.core.session_control import SessionControl

    class _SessionCliShim:
        def __init__(self):
            self.session_control = SessionControl()
            self.console = Console(force_terminal=sys.stdout.isatty())

    shim = _SessionCliShim()
    sub = getattr(args, "session_command", None)
    if sub == "show":
        await session_show_command(shim, [args.session_id])
    elif sub == "stats":
        await session_stats_command(shim, [])
    elif sub == "quota":
        quota_args = [args.session_id]
        if args.max_tokens is not None:
            quota_args += ["--max-tokens", str(args.max_tokens)]
        if args.budget is not None:
            quota_args += ["--budget", str(args.budget)]
        if args.timeout is not None:
            quota_args += ["--timeout", str(args.timeout)]
        await session_quota_command(shim, quota_args)
    elif sub == "cost":
        await session_cost_command(shim, [])
    else:
        await session_list_command(shim, [str(getattr(args, "limit", 20))])
    return 0


async def _resolve_actions_session(args) -> tuple[str | None, bool]:
    """--session이 없으면 가장 최근 활성 세션으로 대체 (handle_run_command의 --continue와 동일한 패턴).

    Returns (session_id, was_inferred). KNOWN LIMITATION: AgentOrchestrator.execute()
    only persists session state via SessionManager.save_session when
    identity=="coder" (explicit `work`/coworker path) -- a `run` invocation
    that the agent's own classify node routed to a research-shaped answer
    is never saved there. So when session_id isn't given explicitly, "most
    recently active session" may resolve to an unrelated session that
    happens to be the newest thing in that store, not the coworker session
    that actually produced the pending actions. `was_inferred` lets callers
    surface that assumption instead of silently acting on it.
    """
    session_id = getattr(args, "session_id", None)
    if session_id:
        return session_id, False

    from src.core.session_control import get_session_control

    recent = await get_session_control().search_sessions(limit=1)
    return (recent[0].session_id if recent else None), True


class _ActionsCliShim:
    """actions/approve/deny 커맨드용 REPL 호환 shim.

    src.cli.commands.work의 actions_command/approve_command/deny_command는
    REPL(`cli.console`, `cli.session_control.current_session_id`)을 기대하므로,
    REPL 밖(main.py의 서브커맨드)에서도 동일한 함수를 그대로 재사용하기 위한
    최소 어댑터. handle_session_command/handle_report_command가 이미 쓰는
    패턴과 동일.
    """

    def __init__(self, session_id: str | None):
        from rich.console import Console

        from src.core.session_control import SessionControl

        self.session_control = SessionControl()
        self.session_control.current_session_id = session_id
        self.console = Console(force_terminal=sys.stdout.isatty())


def _warn_if_inferred_session(shim, session_id: str, was_inferred: bool) -> None:
    if was_inferred:
        shim.console.print(
            f"[dim]Using most recently active session ({session_id}) -- "
            f"pass --session to target a specific one.[/dim]"
        )


async def handle_actions_command(args):
    from src.cli.commands.work import actions_command

    session_id, was_inferred = await _resolve_actions_session(args)
    shim = _ActionsCliShim(session_id)
    if not session_id:
        shim.console.print("[yellow]No active or recent session found.[/yellow]")
        return 0
    _warn_if_inferred_session(shim, session_id, was_inferred)
    await actions_command(shim, [])
    return 0


async def handle_approve_command(args):
    from src.cli.commands.work import approve_command

    session_id, was_inferred = await _resolve_actions_session(args)
    shim = _ActionsCliShim(session_id)
    if not session_id:
        shim.console.print("[yellow]No active or recent session found.[/yellow]")
        return 0
    _warn_if_inferred_session(shim, session_id, was_inferred)
    await approve_command(shim, [args.action_id])
    return 0


async def handle_deny_command(args):
    from src.cli.commands.work import deny_command

    session_id, was_inferred = await _resolve_actions_session(args)
    shim = _ActionsCliShim(session_id)
    if not session_id:
        shim.console.print("[yellow]No active or recent session found.[/yellow]")
        return 0
    _warn_if_inferred_session(shim, session_id, was_inferred)
    await deny_command(shim, [args.action_id] + list(getattr(args, "reason", None) or []))
    return 0

async def handle_web_command(args):
    """웹 대시보드 시작 커맨드 처리"""
    logger.info("Starting web dashboard...")

    web_manager = WebAppManager()
    os.environ["STREAMLIT_PORT"] = args.port
    os.environ["STREAMLIT_ADDRESS"] = args.host

    try:
        web_manager.start_web_app()
    except KeyboardInterrupt:
        logger.info("Web dashboard stopped")
    except Exception as e:
        logger.error(f"Failed to start web dashboard: {e}")
        return 1
    return 0


async def handle_mcp_command(args):
    """MCP 관리 커맨드 처리"""
    if args.mcp_command == "status":
        logger.info("Checking MCP server status...")
        mcp_hub = None

        try:
            # MCP Hub 초기화 및 상태 확인
            from src.core.mcp_integration import get_mcp_hub

            mcp_hub = get_mcp_hub()

            if args.verbose:
                await mcp_hub.initialize_mcp()

            server_status = await mcp_hub.check_mcp_servers()
            mcp_hub.print_server_status(server_status, verbose=args.verbose)

        except Exception as e:
            logger.error(f"MCP status check failed: {e}")
            return 1
        finally:
            if mcp_hub is not None:
                await mcp_hub.cleanup()

    elif args.mcp_command == "server":
        logger.info("Starting MCP server...")

        try:
            from src.core.mcp_integration import get_mcp_hub

            mcp_hub = get_mcp_hub()
            await mcp_hub.initialize_mcp()
            logger.info("[OK] MCP Hub running. Press Ctrl+C to stop.")
            while True:
                await asyncio.sleep(3600)
        except KeyboardInterrupt:
            logger.info("MCP server stopped")
        except Exception as e:
            logger.error(f"Failed to start MCP server: {e}")
            return 1

    return 0


async def handle_health_command(args):
    """시스템 헬스체크 커맨드 처리"""
    if sys.stdout.isatty():
        print("Running system health check...")
    else:
        logger.info("Running system health check...")

    try:
        health_monitor = HealthMonitor()

        # 능동 검증: Docker 응답성, 샌드박스 실제 실행, OpenRouter API 연결성
        active_checks = await health_monitor.run_active_subsystem_checks()
        for name, check in active_checks.items():
            if check["ok"] is True:
                print(f"✔ {name}: ok")
            elif check["ok"] is None:
                print(f"- {name}: {check['detail']}")
            else:
                print(f"✘ {name}: {check['detail']}")

        if args.detailed:
            # 상세 헬스체크
            health_report = await health_monitor.run_comprehensive_health_check()
            health_report["active_checks"] = active_checks
            health_monitor.print_detailed_health_report(health_report)
        else:
            # 간단한 헬스체크
            is_healthy = await health_monitor.quick_health_check()
            if is_healthy:
                print("✔ System is healthy")
            else:
                print("✘ System has issues")
                return 1

        # 샌드박스가 기본적인 명령조차 실행하지 못하면 백엔드가 실질적으로 고장난 것
        if active_checks["sandbox_write"]["ok"] is False:
            print("✘ Sandbox cannot execute commands")
            return 1

    except Exception as e:
        print(f"✘ Health check failed: {e}")
        return 1
    return 0


async def handle_tools_command(args):
    """도구 관리 커맨드 처리"""

    def _default_tool_test_parameters(tool_name: str) -> Dict[str, Any]:
        """Return minimal non-destructive parameters for CLI tool smoke tests."""
        name = tool_name.lower()
        if "fetch" in name:
            return {"url": "https://example.com"}
        if "arxiv" in name or "scholar" in name:
            return {"query": "machine learning", "max_results": 1}
        if "search" in name or name in {"ddg_search", "g-search", "exa", "tavily"}:
            return {"query": "SparkleForge MCP", "num_results": 1, "max_results": 1}
        return {}

    if args.tools_command == "list":
        logger.info("Listing available tools...")
        mcp_hub = None

        try:
            from src.core.mcp_integration import get_mcp_hub

            mcp_hub = get_mcp_hub()
            try:
                # 전체 초기화가 지연될 수 있으므로 타임아웃 후 부분 결과로 진행
                await asyncio.wait_for(mcp_hub.initialize_mcp(), timeout=25.0)
            except TimeoutError:
                logger.warning(
                    "MCP initialization timed out; showing currently discovered tools only"
                )

            # 도구 목록 출력 (ToolInfo dataclass 또는 dict 모두 허용)
            tools_by_category: Dict[str, List[str]] = {}
            for tool_name, tool_info in mcp_hub.tools.items():
                if isinstance(tool_info, dict):
                    raw_cat = tool_info.get("category", "unknown")
                    category = (
                        raw_cat.value
                        if hasattr(raw_cat, "value")
                        else str(raw_cat)
                    )
                else:
                    cat = getattr(tool_info, "category", None)
                    category = cat.value if hasattr(cat, "value") else str(
                        cat or "unknown"
                    )
                if category not in tools_by_category:
                    tools_by_category[category] = []
                tools_by_category[category].append(tool_name)

            for category, tools in tools_by_category.items():
                if not args.category or args.category == category:
                    print(f"\n{category.upper()}:")
                    for tool in sorted(tools):
                        print(f"  - {tool}")

            if not tools_by_category:
                logger.error(
                    "No tools discovered. Check MCP server connectivity with `sparkleforge mcp status`."
                )
                return 1

        except Exception as e:
            logger.error(f"Failed to list tools: {e}")
            return 1
        finally:
            if mcp_hub is not None:
                await mcp_hub.cleanup()

    elif args.tools_command == "test":
        logger.info(f"Testing tool: {args.tool_name}")
        mcp_hub = None

        try:
            from src.core.mcp_integration import get_mcp_hub

            mcp_hub = get_mcp_hub()
            await asyncio.wait_for(mcp_hub.initialize_mcp(), timeout=25.0)

            # 도구 테스트
            result = await mcp_hub.execute_tool(
                args.tool_name,
                _default_tool_test_parameters(args.tool_name),
            )
            if result.get("success"):
                print(f"[OK] Tool {args.tool_name} is working")
            else:
                print(f"[FAIL] Tool {args.tool_name} failed: {result.get('error')}")
                return 1

        except Exception as e:
            logger.error(f"Tool test failed: {e}")
            return 1
        finally:
            if mcp_hub is not None:
                await mcp_hub.cleanup()

    return 0


async def handle_docker_command(args):
    """Docker 서비스 관리 커맨드 처리 (Suna-style)"""
    import os
    import subprocess

    # Docker Compose 명령어 자동 감지
    def get_docker_compose_cmd():
        """Docker Compose 명령어 자동 감지"""
        # Docker Compose v2 (docker compose)
        try:
            subprocess.run(
                ["docker", "compose", "version"], capture_output=True, check=True
            )
            return ["docker", "compose"]
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        # Docker Compose v1 (docker-compose)
        try:
            subprocess.run(
                ["docker-compose", "version"], capture_output=True, check=True
            )
            return ["docker-compose"]
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        return None

    # Docker 설치 확인
    def check_docker():
        """Docker 설치 상태 확인"""
        try:
            subprocess.run(["docker", "--version"], capture_output=True, check=True)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    # Docker Compose 파일 존재 확인
    def check_compose_file():
        """docker-compose.yaml 파일 존재 확인"""
        compose_files = ["docker-compose.yaml", "docker-compose.yml"]
        for filename in compose_files:
            if (project_root / filename).exists():
                return filename
        return None

    # Docker 환경 확인
    if not check_docker():
        logger.error("Docker is not installed or not running")
        logger.info("Please install Docker: https://docs.docker.com/get-docker/")
        return 1

    compose_cmd = get_docker_compose_cmd()
    if not compose_cmd:
        logger.error("Docker Compose is not installed")
        logger.info(
            "Please install Docker Compose: https://docs.docker.com/compose/install/"
        )
        return 1

    compose_file = check_compose_file()
    if not compose_file:
        logger.error("docker-compose.yaml file not found")
        logger.info("Please ensure docker-compose.yaml exists in the project root")
        return 1

    if args.docker_command == "up":
        logger.info("Starting Docker services...")
        logger.info(f"Using Docker Compose: {' '.join(compose_cmd)}")
        logger.info(f"Compose file: {compose_file}")

        try:
            cmd = compose_cmd + ["-f", compose_file, "up", "-d"]
            if args.build:
                cmd.append("--build")
                logger.info("Building images...")

            # 프로필 지원 (예: sandbox)
            if hasattr(args, "profile") and args.profile:
                for profile in args.profile:
                    cmd.extend(["--profile", profile])
                    logger.info(f"Enabling profile: {profile}")

            # 환경 변수 로드 (.env 파일)
            env = os.environ.copy()
            env_file = project_root / ".env"
            if env_file.exists():
                logger.info("Loading environment from .env file")
                # .env 파일에서 환경 변수 로드 (간단한 구현)
                with open(env_file) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            key, value = line.split("=", 1)
                            env[key] = value

            result = subprocess.run(cmd, cwd=str(project_root), env=env)
            if result.returncode == 0:
                logger.info("[OK] Docker services started successfully")
                logger.info("Services:")
                logger.info("   - Backend API: http://localhost:8000")
                logger.info("   - Frontend: http://localhost:8501")
                logger.info("   - Redis: localhost:6379")
                logger.info("View logs: python main.py docker logs")
                logger.info("Check status: python main.py docker status")
            else:
                logger.error("Failed to start Docker services")
                return 1

        except Exception as e:
            logger.error(f"Docker command failed: {e}")
            return 1

    elif args.docker_command == "down":
        logger.info("Stopping Docker services...")

        try:
            cmd = compose_cmd + ["-f", compose_file, "down"]
            if hasattr(args, "volumes") and args.volumes:
                cmd.append("--volumes")
                logger.info("Removing volumes...")
            if hasattr(args, "images") and args.images:
                cmd.append("--rmi")
                cmd.append("all")
                logger.info("Removing images...")

            result = subprocess.run(cmd, cwd=str(project_root))
            if result.returncode == 0:
                logger.info("[OK] Docker services stopped successfully")
            else:
                logger.error("Failed to stop Docker services")
                return 1

        except Exception as e:
            logger.error(f"Docker command failed: {e}")
            return 1

    elif args.docker_command == "logs":
        service_name = getattr(args, "service", None)
        logger.info(
            f"Showing Docker service logs{f' for {service_name}' if service_name else ''}..."
        )

        try:
            cmd = compose_cmd + ["-f", compose_file, "logs"]
            if service_name:
                cmd.append(service_name)
            if hasattr(args, "follow") and args.follow:
                cmd.append("-f")

            if hasattr(args, "follow") and args.follow:
                subprocess.run(cmd, cwd=str(project_root))
            else:
                result = subprocess.run(
                    cmd, cwd=str(project_root), capture_output=True, text=True
                )
                if result.returncode == 0:
                    print(result.stdout)
                else:
                    logger.error("Failed to get logs")
                    return 1
        except KeyboardInterrupt:
            logger.info("Stopped log monitoring")
        except Exception as e:
            logger.error(f"Failed to show logs: {e}")
            return 1

    elif args.docker_command == "status":
        logger.info("Checking Docker service status...")

        try:
            cmd = compose_cmd + ["-f", compose_file, "ps"]
            result = subprocess.run(
                cmd, cwd=str(project_root), capture_output=True, text=True
            )
            if result.returncode == 0:
                print("Docker Services Status:")
                print("=" * 50)
                print(result.stdout)
            else:
                logger.error("Failed to get service status")
                return 1
        except Exception as e:
            logger.error(f"Failed to check status: {e}")
            return 1

    elif args.docker_command == "build":
        logger.info("Building Docker images...")

        try:
            cmd = compose_cmd + ["-f", compose_file, "build"]
            if hasattr(args, "no_cache") and args.no_cache:
                cmd.append("--no-cache")
                logger.info("Building without cache...")

            result = subprocess.run(cmd, cwd=str(project_root))
            if result.returncode == 0:
                logger.info("[OK] Docker images built successfully")
            else:
                logger.error("Failed to build Docker images")
                return 1
        except Exception as e:
            logger.error(f"Build failed: {e}")
            return 1

    elif args.docker_command == "restart":
        service_name = getattr(args, "service", None)
        logger.info(
            f"Restarting Docker services{f' ({service_name})' if service_name else ''}..."
        )

        try:
            cmd = compose_cmd + ["-f", compose_file, "restart"]
            if service_name:
                cmd.append(service_name)

            result = subprocess.run(cmd, cwd=str(project_root))
            if result.returncode == 0:
                logger.info("[OK] Docker services restarted successfully")
            else:
                logger.error("Failed to restart Docker services")
                return 1
        except Exception as e:
            logger.error(f"Restart failed: {e}")
            return 1

    else:
        logger.error(f"Unknown Docker command: {args.docker_command}")
        logger.info("Available commands: up, down, logs, status, build, restart")
        return 1

    return 0


async def handle_setup_command(args):
    """시스템 설정 커맨드 처리"""
    logger.info("Running system setup...")

    try:
        # 간단한 설정 확인
        required_files = [
            "pyproject.toml",
            "requirements.txt",
            "src/core/configs/researcher_config.yaml",
        ]

        missing_files = []
        for file_path in required_files:
            if not (project_root / file_path).exists():
                missing_files.append(file_path)

        if missing_files:
            logger.error(f"Missing required files: {missing_files}")
            return 1

        # 환경 변수 확인
        required_env_vars = ["OPENROUTER_API_KEY"]
        missing_env_vars = []
        for env_var in required_env_vars:
            if not os.getenv(env_var):
                missing_env_vars.append(env_var)

        if missing_env_vars:
            logger.warning(f"Missing environment variables: {missing_env_vars}")
            logger.info("Please set these in your .env file or environment")

        logger.info("[OK] System setup completed")

    except Exception as e:
        logger.error(f"Setup failed: {e}")
        return 1
    return 0


async def handle_dwell_command(args):
    """Environmental Self-Dwell & Auto-Install Engine (issue #1108).

    Detects the target OS/architecture/runtime, auto-installs missing
    dependencies/MCP servers, installs itself as a background resident
    service, and verifies cross-platform readiness so a single
    `python main.py dwell` is sufficient on a clean Linux/macOS host.
    """
    import platform
    import shutil
    import subprocess

    from src.core.env_configurator import EnvironmentConfigurator

    logger.info("SparkleForge Self-Dwell: detecting environment...")

    env_configurator = EnvironmentConfigurator()
    env_summary = env_configurator.detect_environment()
    logger.info(
        "OS=%s arch=%s python=%s uv=%s docker=%s",
        env_summary.get("os"),
        env_summary.get("architecture"),
        env_summary.get("python_version"),
        "yes" if env_summary.get("uv_available") else "no",
        "yes" if env_summary.get("docker_available") else "no",
    )

    missing = env_summary.get("missing_dependencies", [])
    if missing:
        logger.info("Auto-installing missing dependencies: %s", ", ".join(missing))
        install_ok, install_message = env_configurator.auto_install(missing)
        if not install_ok:
            logger.error("Auto-install failed: %s", install_message)
            return 1
        logger.info("[OK] Auto-install complete: %s", install_message)
    else:
        logger.info("[OK] All required dependencies already present")

    missing_mcp = env_summary.get("missing_mcp_servers", [])
    if missing_mcp:
        logger.info("Provisioning missing MCP servers: %s", ", ".join(missing_mcp))
        mcp_ok, mcp_message = env_configurator.provision_mcp_servers(missing_mcp)
        if not mcp_ok:
            logger.warning("MCP provisioning incomplete: %s", mcp_message)
        else:
            logger.info("[OK] MCP servers provisioned: %s", mcp_message)

    install_service = getattr(args, "install_service", True)
    if install_service:
        logger.info("Installing background resident service...")
        service_ok, service_message = env_configurator.install_resident_service()
        if service_ok:
            logger.info("[OK] Resident service installed: %s", service_message)
        else:
            logger.warning("Resident service install skipped: %s", service_message)

    verify = getattr(args, "verify", True)
    if verify:
        logger.info("Verifying cross-platform readiness...")
        verify_script = project_root / "scripts" / "verify_environment.py"
        if not verify_script.exists():
            logger.warning("scripts/verify_environment.py not found; skipping verification")
        else:
            python_bin = sys.executable or "python3"
            try:
                result = subprocess.run(
                    [python_bin, str(verify_script)],
                    cwd=str(project_root),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                print(result.stdout)
                if result.returncode != 0:
                    logger.error("Environment verification failed (exit %s)", result.returncode)
                    if result.stderr:
                        logger.error(result.stderr)
                    return 1
                logger.info("[OK] Environment verification passed")
            except Exception as e:
                logger.error("Environment verification raised: %s", e)
                return 1

    logger.info("SparkleForge is now dwelling in this environment ")
    return 0


async def handle_nightwelding_command(args):
    """Nightwelding(재현-우선 자율 이슈 수정 파이프라인) 커맨드 처리."""
    from src.core.nightwelding.models import NightweldingQueue

    if args.nightwelding_command == "run":
        from src.core.nightwelding.runner import (
            run_nightwelding_issue,
            run_nightwelding_sweep,
        )

        try:
            target_issue = getattr(args, "file", None) or getattr(args, "issue", None)
            provider = getattr(args, "provider", None)

            if target_issue:
                logger.info(f"Nightwelding: running issue {target_issue} (provider={provider or 'auto'})")
                item = await run_nightwelding_issue(
                    target_issue,
                    max_iterations=args.max_iterations,
                    provider=provider,
                )
                items = [item]
            else:
                logger.info(f"Nightwelding: sweeping backlog label '{args.backlog_label}' (provider={provider or 'auto'})")
                items = await run_nightwelding_sweep(
                    backlog_label=args.backlog_label,
                    max_per_run=args.max_per_run,
                    max_iterations=args.max_iterations,
                    provider=provider,
                )

            if not items:
                logger.info("Nightwelding: no eligible issues found.")
                return 0

            failed = 0
            for item in items:
                if item.status.value == "draft_opened":
                    logger.info(f"[OK] Issue #{item.issue_number}: Published -> {item.pr_url}")
                else:
                    failed += 1
                    logger.error(f"Issue #{item.issue_number}: {item.status.value} — {item.failure_reason}")
            return 1 if failed and failed == len(items) else 0

        except Exception as e:
            logger.error(f"Nightwelding run failed: {e}")
            return 1

    elif args.nightwelding_command == "status":
        try:
            queue = NightweldingQueue()
            items = queue.list()
            if not items:
                logger.info("Nightwelding: queue is empty.")
                return 0
            for item in items[:20]:
                status_str = f"#{item.issue_number}: {item.status.value}"
                if item.status.value == "failed" and item.failure_reason:
                    status_str += f" — {item.failure_reason.splitlines()[0]}"
                logger.info(f"{status_str} (updated {item.updated_at})")
        except Exception as e:
            logger.error(f"Failed to read Nightwelding status: {e}")
            return 1

    elif args.nightwelding_command == "list":
        try:
            queue = NightweldingQueue()
            verbose = getattr(args, "verbose", False)
            for item in queue.list():
                line = f"#{item.issue_number}: {item.status.value} pr={item.pr_url or '-'}"
                if item.status.value == "failed" and item.failure_reason:
                    line += f" | reason: {item.failure_reason.splitlines()[0]}"
                log_val = getattr(item, "log", None)
                if verbose and log_val:
                    line += f"\n  log: {log_val}"
                logger.info(line)
        except Exception as e:
            logger.error(f"Failed to list Nightwelding queue: {e}")
            return 1

    elif args.nightwelding_command == "digest":
        from src.core.nightwelding.runner import run_nightwelding_digest

        try:
            if getattr(args, "top_n", 10) <= 0 or getattr(args, "limit", 100) <= 0:
                raise ValueError("Parameters top_n and limit must be greater than zero.")
            digest = run_nightwelding_digest(
                label=getattr(args, "label", "nightwelding-queue"),
                limit=getattr(args, "limit", 100),
                top_n=getattr(args, "top_n", 10),
                post_to_issue=getattr(args, "post_to_issue", None),
            )
            post_target = getattr(args, "post_to_issue", None)
            if post_target is not None:
                import subprocess

                check_proc = subprocess.run(
                    ["gh", "issue", "view", str(post_target)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if check_proc.returncode != 0:
                    logger.error(f"Issue #{post_target} does not exist or cannot be accessed.")
                    return 1
                logger.info(f"[OK] Nightwelding digest posted to issue #{post_target}.")
            else:
                from rich.console import Console

                from src.core.nightwelding.github_adapter import render_digest_markdown
                console = Console(force_terminal=sys.stdout.isatty())
                console.print(render_digest_markdown(digest, top_n=getattr(args, "top_n", 10)))
        except Exception as e:
            logger.error(f"Nightwelding digest failed: {e}")
            return 1

    else:
        logger.error(f"Unknown nightwelding command: {args.nightwelding_command}")
        logger.info("Available commands: run, status, list, digest")
        return 1

    return 0


async def handle_ci_command(args):
    """CI 게이트 커맨드 처리 (code-review / issue-triage / merge-decision / fix-issue)."""
    from pathlib import Path

    if args.ci_command == "code-review":
        from src.core.ci.code_review import code_review

        return await code_review(Path(args.diff_file))
    elif args.ci_command == "issue-triage":
        from src.core.ci.issue_triage import issue_triage

        cerebras_file = Path(args.cerebras_file) if args.cerebras_file else None
        open_issues_file = Path(args.open_issues_file) if args.open_issues_file else None
        return await issue_triage(Path(args.review_file), cerebras_file, open_issues_file)
    elif args.ci_command == "merge-decision":
        from src.core.ci.merge_decision import merge_decision

        cerebras_file = Path(args.cerebras_file) if args.cerebras_file else None
        return await merge_decision(Path(args.pr_meta_file), Path(args.review_file), cerebras_file)
    elif args.ci_command == "fix-issue":
        from src.core.ci.fix_issue import fix_issue

        extra_context = Path(args.extra_context) if args.extra_context else None
        return await fix_issue(Path(args.issue_context), extra_context)
    elif args.ci_command == "publish":
        import json

        from src.core.ci.publish import commit_push_and_open_pr

        commit_body = Path(args.commit_body_file).read_text(encoding="utf-8") if args.commit_body_file else None
        pr_body = Path(args.pr_body_file).read_text(encoding="utf-8")
        try:
            result = commit_push_and_open_pr(
                repo=args.repo,
                repo_root=Path.cwd(),
                branch=args.branch,
                base_branch=args.base,
                commit_title=args.commit_title,
                commit_body=commit_body,
                paths=args.paths,
                pr_title=args.pr_title,
                pr_body=pr_body,
                labels=args.labels,
            )
        except RuntimeError as e:
            logger.error(f"ci publish failed: {e}")
            return 1
        Path("publish_result.json").write_text(
            json.dumps(result.__dict__, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if result.skipped_reason:
            print(f"ci publish: {result.skipped_reason}")
        else:
            print(f"ci publish: opened/reused {result.pr_url}")
        return 0
    elif args.ci_command == "select-issue":
        import json

        from src.core.ci.issue_selection import select_fixable_issue

        issues = json.loads(Path(args.issues_file).read_text(encoding="utf-8") or "[]")
        open_prs = json.loads(Path(args.open_prs_file).read_text(encoding="utf-8") or "[]")
        selected = select_fixable_issue(issues, open_prs)
        # Write to a file rather than printing the number for `$(...)`
        # capture -- a background init path unrelated to this command logs a
        # stray line to stdout after the command "returns" (see the
        # daily-roadmap-prompt handler above for the same issue), which would
        # corrupt a direct stdout capture.
        Path("selected_issue.txt").write_text(str(selected) if selected is not None else "", encoding="utf-8")
        return 0
    elif args.ci_command == "classify-commit":
        import json

        from src.core.ci.commit_classify import classify_conventional_commit

        commit = classify_conventional_commit(args.title)
        Path("commit_classification.json").write_text(
            json.dumps({"type": commit.type, "subject": commit.subject}), encoding="utf-8"
        )
        return 0
    elif args.ci_command == "assess-substantiality":
        import json

        from src.core.ci.fix_substantiality import (
            SubstantialityVerdict,
            assess_fix_substantiality,
            count_unchecked,
            gather_diff_stats,
        )

        issue_text = Path(args.issue_file).read_text(encoding="utf-8")
        try:
            diff_text, changed_files, changed_lines = gather_diff_stats(args.range)
            verdict = assess_fix_substantiality(
                issue_text=issue_text,
                diff_text=diff_text,
                changed_files=changed_files,
                changed_lines=changed_lines,
            )
        except Exception as e:
            logger.error(f"assess-substantiality: diff gathering failed: {e}")
            verdict = SubstantialityVerdict(
                substantial=False,
                reason=" and the scope-overlap check itself failed to run, so it could not be verified",
                unchecked=count_unchecked(issue_text),
            )
        Path("substantiality_result.json").write_text(
            json.dumps(
                {"substantial": verdict.substantial, "reason": verdict.reason, "unchecked": verdict.unchecked}
            ),
            encoding="utf-8",
        )
        return 0
    elif args.ci_command == "classify-scenario-outcome":
        import json

        from src.core.ci.scenario_classify import classify_scenario_outcome

        report = json.loads(Path(args.report_file).read_text(encoding="utf-8"))
        outcome = classify_scenario_outcome(report)
        Path("scenario_outcome.json").write_text(
            json.dumps(
                {
                    "overall_score": outcome.overall_score,
                    "infra_failed": outcome.infra_failed,
                    "total": outcome.total,
                    "infra_ratio": outcome.infra_ratio,
                    "is_infra_outage": outcome.is_infra_outage,
                }
            ),
            encoding="utf-8",
        )
        return 0
    elif args.ci_command == "stagnation-issue":
        import json
        import os

        from src.core.ci.stagnation_issue import (
            build_stagnation_issue,
            create_github_issue,
            load_history,
            maybe_auto_rollback,
        )

        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        history = load_history(Path(args.history))
        rolled_back = maybe_auto_rollback() if report.get("stagnation_detected") is True else None
        issue = build_stagnation_issue(report, history, rolled_back=rolled_back)
        if issue is None:
            return 0

        repo = args.repo or os.getenv("GITHUB_REPOSITORY", "")
        if not repo:
            logger.error("GITHUB_REPOSITORY not set; cannot create stagnation issue.")
            return 0
        create_github_issue(repo, issue)
        return 0
    elif args.ci_command == "issue-digest":
        import os

        from src.core.ci.issue_digest import (
            apply_digest,
            build_digest,
            fetch_open_issues,
        )

        repo = args.repo or os.getenv("GITHUB_REPOSITORY", "")
        if not repo:
            logger.error("GITHUB_REPOSITORY not set; cannot fetch issues.")
            return 0

        issues = fetch_open_issues(repo)
        digest = build_digest(issues, min_similarity=args.min_similarity, stale_days=args.stale_days)

        print(f"[issue-digest] {len(issues)} open issue(s) scanned.")
        print(f"[issue-digest] {len(digest.recurring_groups)} recurring group(s):")
        for group in digest.recurring_groups:
            print("  - " + ", ".join(f"#{i['number']} {i['title']}" for i in group))
        print(f"[issue-digest] {len(digest.stale_issues)} stale issue(s):")
        for issue in digest.stale_issues:
            print(f"  - #{issue['number']} {issue['title']} (updated {issue.get('updatedAt')})")

        if args.dry_run:
            print("[issue-digest] --dry-run: skipping comments/labels.")
        else:
            apply_digest(repo, digest)
        return 0
    elif args.ci_command == "collect-todos":
        import json

        from src.core.ci.todo_inventory import (
            collect_todos,
            generate_inventory,
            generate_json_inventory,
        )

        todos = collect_todos(project_root)
        docs_dir = project_root / "docs"
        docs_dir.mkdir(exist_ok=True)
        (docs_dir / "todo_inventory.md").write_text(generate_inventory(todos), encoding="utf-8")
        (docs_dir / "todo_inventory.json").write_text(
            json.dumps(generate_json_inventory(todos), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Collected {len(todos)} TODO/FIXME item(s).")
        return 0
    elif args.ci_command == "plan-todo-issues":
        import json

        from src.core.ci.todo_issue_plan import known_anchors, plan_todo_issues

        inventory = json.loads(Path(args.inventory_file).read_text(encoding="utf-8"))
        existing_issues = json.loads(Path(args.existing_issues_file).read_text(encoding="utf-8"))
        plan = plan_todo_issues(inventory, existing_issues)
        Path(args.plan_out).write_text(
            json.dumps([{"anchor": p.anchor, "title": p.title, "body": p.body} for p in plan]),
            encoding="utf-8",
        )
        print(f"Planned {len(plan)} new todo-debt issue(s); {len(known_anchors(existing_issues))} already tracked.")
        return 0

    logger.error(f"Unknown ci command: {args.ci_command}")
    return 2


async def handle_autofix_command(args):
    """SparkleForge repair-loop 커맨드 처리 (sparkleforge-auto-fix.yml의 bash 재시도 루프를 내재화)."""
    from pathlib import Path

    if args.autofix_command == "run":
        from src.core.autofix.runner import run_autofix_repair_loop

        result = run_autofix_repair_loop(
            issue_context_path=Path(args.issue_context),
            repo_root=Path.cwd(),
            commit_title=args.commit_title,
            max_iterations=args.max_iterations,
            verify_command=args.verify_command,
            self_verify_command=args.self_verify_command or None,
        )
        if result.success:
            logger.info(f"[OK] Autofix repair loop succeeded after {result.attempts} attempt(s).")
            return 0
        logger.error(f"Autofix repair loop failed: {result.reason}")
        return 1

    logger.error(f"Unknown autofix command: {args.autofix_command}")
    return 2


async def handle_interactive_command(args):
    """인터랙티브 모드 처리"""
    logger.info("Starting interactive mode...")
    scheduler = None

    async def _shutdown():
        # REPL work/coworker commands start MCP server subprocesses via the
        # get_mcp_hub() singleton (stdio transport, inherits this process's
        # stdin/stdout). Every other command path calls mcp_hub.cleanup() in
        # a finally block -- this one didn't, so those subprocesses outlived
        # the REPL and held the terminal open after "exit" (issue: exit
        # appeared to hang).
        if scheduler is not None:
            try:
                await scheduler.stop()
            except Exception:
                logger.debug("Scheduler stop during shutdown raised", exc_info=True)
        try:
            from src.core.mcp_integration import get_mcp_hub

            await get_mcp_hub().cleanup()
        except Exception:
            logger.debug("MCP Hub cleanup during shutdown raised", exc_info=True)

    try:
        from src.cli.repl_cli import REPLCLI
        from src.core.scheduler import (
            configure_scheduler_execution,
            get_scheduler,
        )

        scheduler = configure_scheduler_execution(get_scheduler())
        await scheduler.start()

        try:
            cli = REPLCLI()
            try:
                await cli.run()
            finally:
                await _shutdown()
        except asyncio.CancelledError:
            logger.info("Interactive mode cancelled; shutting down")
            raise
        return 0

    except (EOFError, KeyboardInterrupt, SystemExit):
        logger.info("Goodbye!")
        await _shutdown()
        return 0
    except Exception as e:
        logger.error(f"Interactive mode failed: {e}")
        await _shutdown()
        return 1
    return 0


async def handle_cli_command(args):
    """CLI 에이전트 관리 커맨드 처리"""
    from src.core.cli_agents.cli_agent_manager import get_cli_agent_manager
    from src.core.researcher_config import initialize_cli_agents

    # CLI Ʈ ȭ
    if not initialize_cli_agents():
        logger.debug("CLI agents not enabled or failed to initialize")

    cli_manager = get_cli_agent_manager()

    if args.cli_command == "list":
        logger.info("Available CLI Agents:")

        try:
            available_agents = cli_manager.get_available_agents()
            if not available_agents:
                logger.info("  No CLI agents configured")
                return 0

            for agent_name in available_agents:
                agent_info = cli_manager.get_agent_info(agent_name)
                if agent_info:
                    status = (
                        "[OK] Available" if agent_info.get("instance") else "[WARN] Configured"
                    )
                    print(f"  - {agent_name}: {status}")
                    if agent_info.get("type"):
                        print(f"    Type: {agent_info['type']}")
                    if agent_info.get("command"):
                        print(f"    Command: {agent_info['command']}")
                else:
                    logger.info(f"  - {agent_name}: [FAIL] Not configured")

        except Exception as e:
            logger.error(f"Failed to list CLI agents: {e}")
            return 1

    elif args.cli_command == "test":
        agent_name = args.agent_name
        logger.info(f"Testing CLI agent: {agent_name}")

        try:
            # 헬스체크
            agent = cli_manager.create_agent(agent_name)
            if not agent:
                logger.error(f"CLI agent not available: {agent_name}")
                return 1

            is_healthy = await agent.health_check()
            if is_healthy:
                logger.info(f"[OK] CLI agent {agent_name} is healthy")
                # 추가 정보 표시
                info = agent.get_info()
                logger.info(f"   Name: {info.get('name')}")
                logger.info(f"   Command: {info.get('command')}")
                logger.info(f"   Timeout: {info.get('timeout')}s")
            else:
                logger.error(f"CLI agent {agent_name} is not healthy")
                return 1

        except Exception as e:
            logger.error(f"CLI agent test failed: {e}")
            return 1

    elif args.cli_command == "run":
        agent_name = args.agent_name
        query = args.query
        logger.info(f"Running query with CLI agent: {agent_name}")
        logger.info(f"   Query: {query}")

        try:
            # 실행 옵션 준비
            kwargs = {}
            if hasattr(args, "files") and args.files:
                kwargs["files"] = args.files

            # CLI 에이전트로 쿼리 실행
            result = await cli_manager.execute_with_agent(agent_name, query, **kwargs)

            if result.get("success"):
                logger.info("[OK] CLI agent execution successful")
                logger.info("Response:")
                print(result.get("response", ""))

                # 메타데이터 표시
                metadata = result.get("metadata", {})
                if metadata:
                    logger.info("Metadata:")
                    for key, value in metadata.items():
                        if key != "execution_time":  # 실행 시간은 별도로 표시
                            logger.info(f"   {key}: {value}")

                execution_time = metadata.get("execution_time", 0)
                if execution_time:
                    logger.info(f"Execution time: {execution_time:.2f}s")

                confidence = result.get("confidence", 0)
                logger.info(f"Confidence: {confidence:.2f}")

            else:
                logger.error("CLI agent execution failed")
                error_msg = result.get("error", "Unknown error")
                logger.error(f"   Error: {error_msg}")
                return 1

        except Exception as e:
            logger.error(f"CLI agent execution failed: {e}")
            return 1

    else:
        logger.error(f"Unknown CLI command: {args.cli_command}")
        logger.info("Available commands: list, test, run")
        return 1

    return 0


async def handle_report_command(args):
    """보고서 및 에이전트 평가 명령어 처리."""
    if getattr(args, "report_command", None) == "daily-roadmap-prompt":
        # Piped straight into a file by the daily-roadmap workflow -- must be plain
        # text, so this bypasses the rich Console(force_terminal=True) shim below
        # (that would emit ANSI escape codes into the redirected file).
        import datetime
        import os
        import sys
        from zoneinfo import ZoneInfo

        from src.core.daily_roadmap import build_daily_roadmap_mission_brief

        today = getattr(args, "today", None) or datetime.datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
        sys.stdout.write(build_daily_roadmap_mission_brief(today) + "\n")
        sys.stdout.flush()
        # Some background init path (unrelated to this subcommand -- reproduces even on
        # `sparkleforge health`) logs a stray line to stdout after the command "returns".
        # This command's whole job is printing static text for a workflow to redirect to
        # a file, so exit immediately rather than risk that noise corrupting the output.
        return 0

    if getattr(args, "report_command", None) == "cli-ux-audit-prompt":
        # Same stray-stdout-log concern as daily-roadmap-prompt above.
        import datetime
        import os
        import sys
        from zoneinfo import ZoneInfo

        from src.core.cli_agents.base_cli_agent import BaseCLIAgent, CLIAgentConfig
        from src.core.roadmap.cli_ux_audit import (
            DEFAULT_AUDIT_COMMANDS,
            build_cli_ux_audit_prompt,
        )

        class _AuditRunner(BaseCLIAgent):
            async def execute_query(self, query, **kwargs):
                raise NotImplementedError

            def parse_output(self, result):
                raise NotImplementedError

        today = getattr(args, "today", None) or datetime.datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
        runner = _AuditRunner(CLIAgentConfig(name="cli_ux_audit", command="sparkleforge", timeout=60))

        transcripts = {}
        for command in DEFAULT_AUDIT_COMMANDS:
            result = await runner._execute_command_pty(list(command))
            label = " ".join(command)
            transcripts[label] = (
                result.output if result.success else f"[exit {result.exit_code}] {result.output}{result.error}"
            )

        sys.stdout.write(build_cli_ux_audit_prompt(today, transcripts) + "\n")
        sys.stdout.flush()
        return 0

    if getattr(args, "report_command", None) == "cli-ux-audit-run":
        import datetime
        import os
        import sys
        from zoneinfo import ZoneInfo

        from src.core.cli_agents.base_cli_agent import BaseCLIAgent, CLIAgentConfig
        from src.core.roadmap.cli_ux_audit import (
            DEFAULT_AUDIT_COMMANDS,
            build_cli_ux_audit_prompt,
        )
        from src.core.roadmap.terminal_render import (
            png_to_data_url,
            render_transcript_to_png,
        )
        from src.core.roadmap.vision_judge import call_vision_judge

        class _AuditRunner(BaseCLIAgent):
            async def execute_query(self, query, **kwargs):
                raise NotImplementedError

            def parse_output(self, result):
                raise NotImplementedError

        today = getattr(args, "today", None) or datetime.datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
        runner = _AuditRunner(CLIAgentConfig(name="cli_ux_audit", command="sparkleforge", timeout=60))

        transcripts = {}
        image_urls = []
        for command in DEFAULT_AUDIT_COMMANDS:
            result = await runner._execute_command_pty(list(command))
            label = " ".join(command)
            transcripts[label] = (
                result.output if result.success else f"[exit {result.exit_code}] {result.output}{result.error}"
            )
            image_urls.append(png_to_data_url(render_transcript_to_png(transcripts[label])))

        prompt = build_cli_ux_audit_prompt(today, transcripts)
        try:
            verdict = call_vision_judge(prompt, image_urls)
        except Exception as e:
            sys.stderr.write(f"cli-ux-audit-run: vision judge call failed: {e}\n")
            sys.stderr.flush()
            return 1

        if not isinstance(verdict, str) or not verdict.strip():
            sys.stderr.write("cli-ux-audit-run: vision judge returned empty verdict\n")
            sys.stderr.flush()
            return 1

        sys.stdout.write(verdict.strip() + "\n")
        sys.stdout.flush()
        return 0

    report_command_name = getattr(args, "report_command", None)
    if report_command_name in (
        "roadmap-target",
        "roadmap-fallback-issue",
        "roadmap-issue-body",
        "sync-anvil-doc",
    ):
        # Same stray-stdout-log concern as daily-roadmap-prompt above: these are
        # all piped straight into a file (or captured via `$(...)`) by the
        # workflow, so bypass the rich Console shim and exit immediately.
        import json as json_module
        import os
        import sys
        from pathlib import Path

        if report_command_name == "roadmap-target":
            from src.core.roadmap.target_selection import (
                render_planning_context,
                select_anvil_target,
                target_file_contents,
            )

            milestone_file = Path(args.milestone_file)
            raw = milestone_file.read_text(encoding="utf-8").strip() if milestone_file.exists() else ""
            milestone = json_module.loads(raw) if raw else None
            status_file = Path(args.subissue_status_file)
            sub_status = json_module.loads(status_file.read_text(encoding="utf-8") or "[]") if status_file.exists() else []

            sys.stdout.write(render_planning_context(milestone, sub_status) + "\n")
            sys.stdout.flush()
            target = select_anvil_target(milestone, sub_status)
            Path(args.target_out).write_text(target_file_contents(target), encoding="utf-8")
            return 0

        if report_command_name == "roadmap-fallback-issue":
            from src.core.roadmap.planning import build_fallback_roadmap

            context_file = Path(args.context_file)
            context_md = context_file.read_text(encoding="utf-8") if context_file.exists() else ""
            target_file = Path(args.anvil_target_file)
            anvil_target = target_file.read_text(encoding="utf-8").strip() if target_file.exists() else ""

            sys.stdout.write(
                build_fallback_roadmap(
                    context_md=context_md,
                    anvil_target=anvil_target,
                    rc=args.rc,
                    invalid_reason=args.invalid_reason,
                    output_bytes=args.output_bytes,
                    console_bytes=args.console_bytes,
                    error_bytes=args.error_bytes,
                )
            )
            sys.stdout.flush()
            return 0

        if report_command_name == "roadmap-issue-body":
            from src.core.roadmap.planning import build_issue_body

            roadmap_file = Path(args.roadmap_file)
            roadmap_text = roadmap_file.read_text(encoding="utf-8") if roadmap_file.exists() else ""
            previous_file = Path(args.previous_body_file)
            previous_body = previous_file.read_text(encoding="utf-8") if previous_file.exists() else ""

            sys.stdout.write(
                build_issue_body(
                    today=args.today,
                    status=args.status,
                    roadmap_text=roadmap_text,
                    previous_body=previous_body,
                )
            )
            sys.stdout.flush()
            return 0

        if report_command_name == "sync-anvil-doc":
            from src.core.roadmap.anvil_doc_sync import sync_anvil_doc

            milestone_file = Path(args.milestone_file)
            raw = milestone_file.read_text(encoding="utf-8").strip() if milestone_file.exists() else ""
            milestone = json_module.loads(raw) if raw else None
            status_file = Path(args.subissue_status_file)
            sub_status = json_module.loads(status_file.read_text(encoding="utf-8") or "[]") if status_file.exists() else []

            if not milestone:
                sys.stdout.write("nochange\n")
                sys.stdout.flush()
                return 0

            total = len(sub_status)
            closed = sum(1 for item in sub_status if item.get("state") == "CLOSED")
            changed = sync_anvil_doc(Path(args.plan_file), milestone["number"], closed, total)
            sys.stdout.write(("changed" if changed else "nochange") + "\n")
            sys.stdout.flush()
            return 0

    from rich.console import Console

    from src.cli.commands.report import report_command

    class CliShim:
        def __init__(self):
            self.console = Console(force_terminal=sys.stdout.isatty())

    cli = CliShim()
    report_args = []
    if getattr(args, "report_command", None):
        report_args.append(args.report_command)
    await report_command(cli, report_args)
    return 0



