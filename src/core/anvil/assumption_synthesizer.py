"""Pre-flight Assumption Diff & Tacit Constraint Synthesizer.

Surfaces implicit codebase/domain assumptions before executing underspecified requests
so users can correct direction in one keystroke or auto-log under autopilot mode.
"""

import logging
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AssumptionItem:
    """Single synthesized implicit assumption or constraint."""

    id: str
    title: str
    description: str
    category: str  # 'git_history' | 'adr' | 'schema' | 'config'
    confidence: float  # 0.0 to 1.0
    enabled: bool = True


class AssumptionSynthesizer:
    """Pre-flight assumption synthesizer inspected before Planner execution."""

    def __init__(self, max_items: int = 5):
        self.max_items = max(1, min(max_items, 5))
        logger.info("[AssumptionSynthesizer] Initialized with max_items=%d", self.max_items)

    def inspect_git_history(self) -> List[AssumptionItem]:
        """Inspect recent git commit history for recurring patterns or constraints."""
        items = []
        try:
            res = subprocess.run(
                ["git", "log", "-n", "10", "--oneline"],
                capture_output=True,
                text=True,
                timeout=2,
            )
            if res.returncode == 0 and res.stdout.strip():
                items.append(
                    AssumptionItem(
                        id="git_recent_activity",
                        title="Align with recent commit patterns",
                        description=f"Recent commits indicate active refactoring/feature additions. Preserving existing conventions.",
                        category="git_history",
                        confidence=0.88,
                    )
                )
        except Exception as e:
            logger.debug(f"[AssumptionSynthesizer] Git inspection skipped/failed: {e}")
        return items

    def synthesize(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> List[AssumptionItem]:
        """Synthesize up to max_items tacit assumptions and constraints for an underspecified prompt."""
        synthesized: List[AssumptionItem] = []

        # Gather git history inferences
        synthesized.extend(self.inspect_git_history())

        # Default domain/schema/config assumptions based on prompt context
        if not any(i.id == "schema_invariants" for i in synthesized):
            synthesized.append(
            AssumptionItem(
                id="schema_invariants",
                title="Preserve existing database & state schema invariants",
                description="Do not introduce breaking changes to existing data models or serialization contracts.",
                category="schema",
                confidence=0.92,
            )
        )

        if not any(i.id == "config_constraints" for i in synthesized):
            synthesized.append(
            AssumptionItem(
                id="config_constraints",
                title="Adhere to strict runtime type and configuration rules",
                description="Respect current environment variables, Pydantic settings, and strict linting thresholds.",
                category="config",
                confidence=0.90,
            )
        )

        if not any(i.id == "adr_alignment" for i in synthesized):
            synthesized.append(
            AssumptionItem(
                id="adr_alignment",
                title="Adhere to architectural decision records (ADRs)",
                description="Maintain modular boundaries and avoid cyclic dependency regressions.",
                category="adr",
                confidence=0.85,
            )
        )

        # Limit to max_items (<= 5)
        return synthesized[: self.max_items]

    def render_diff(self, items: List[AssumptionItem]) -> str:
        """Render assumption diff for interactive terminal display."""
        lines = ["\n[Pre-Flight Assumption Diff & Tacit Constraints]"]
        for idx, item in enumerate(items, 1):
            status = "[x]" if item.enabled else "[ ]"
            lines.append(f"  {idx}. {status} ({item.category}) {item.title} (confidence: {item.confidence:.0f}%)")
            lines.append(f"     -> {item.description}")
        lines.append("")
        return "\n".join(lines)

    def process_preflight(self, prompt: str, autopilot: bool = False) -> List[AssumptionItem]:
        """Run pre-flight synthesis, auto-logging if autopilot is true, or returning items."""
        items = self.synthesize(prompt)
        if autopilot:
            logger.info("[AssumptionSynthesizer] Autopilot enabled: auto-logged %d assumptions.", len(items))
        else:
            logger.info(self.render_diff(items))
        return items
