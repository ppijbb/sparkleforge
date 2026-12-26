import logging

logger = logging.getLogger(__name__)
try:
    from src.core.health_monitor import HealthMonitor
except ImportError:
    HealthMonitor = None


async def run_command(args, config):
    """`run <query>` -- research/work is no longer a CLI-level choice.

    Always goes through AgentHarness's classify/TaskRouter (LLM) node via
    the coworker path (force_coworker=False), so the agent decides per
    request instead of a static flag.
    """
    import sys
    if hasattr(args, "list") and args.list:
        from src.cli.commands.config import list_command
        return list_command(args, config)
    from src.cli.commands.work import work_command_from_query

    if HealthMonitor is not None:
        HealthMonitor.suppress_noisy_init = True
    return await work_command_from_query(args, force_coworker=False)
