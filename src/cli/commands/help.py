"""Help command."""

import logging
from rich.console import Console
from rich.panel import Panel

logger = logging.getLogger(__name__)


async def help_command(console: Console):
    """Show help."""
    help_text = """
[bold cyan]SparkleForge CLI Commands (Autonomous AI Agent OS)[/bold cyan]
Usage: sparkleforge run "Future of AI"  # Run a research request

[bold]Research:[/bold]
  research <query>              Execute research request
  <query>                       Direct query (same as research)

[bold]Session Management:[/bold]
  session list [limit]          List all sessions
  session show <id>             Show session details
  session pause <id>            Pause session
  session resume <id>           Resume session
  session cancel <id>           Cancel session
  session delete <id>           Delete session
  session search <query>        Search sessions
  session stats                 Show session statistics
  session tasks <id>            List tasks for session

[bold]Context:[/bold]
  context show                  Show loaded project context
  context reload                Reload project context

[bold]Checkpoint:[/bold]
  checkpoint save [name]        Save checkpoint
  checkpoint list               List all checkpoints
  checkpoint restore <id>       Restore checkpoint
  checkpoint delete <id>        Delete checkpoint

[bold]Schedule:[/bold]
  schedule list                 List all schedules
  schedule create <name> <cron> <query>  Create schedule
  schedule show <id>            Show schedule details
  schedule pause <id>           Pause schedule
  schedule resume <id>          Resume schedule
  schedule delete <id>          Delete schedule
  schedule history [id] [limit] Show execution history
  schedule stats                Show scheduler statistics
  schedule run <id>             Run schedule immediately
  schedule add/remove/enable/disable    Legacy aliases

[bold]Config:[/bold]
  config show                   Show configuration
  config set <key> <value>      Set configuration (process-global, not session-scoped)
  config get <key>              Get configuration value

[bold]Health:[/bold]
  health                        Run system health check (logged at debug level)

[bold]Other:[/bold]
  help                          Show this help
  clear                         Clear screen
  exit / quit                   Exit REPL
"""

    console.print(Panel(help_text.strip(), title="SparkleForge Help", border_style="cyan", highlight=False))
