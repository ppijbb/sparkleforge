"""Supabase exporter for SparkleForge.

Handles publishing completed research results and managing job states in Supabase.
Designed to be completely decoupled: if Supabase credentials are not found,
it gracefully logs a warning/debug message and skips the operation without throwing errors.
"""

import asyncio
import logging
import os
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Try to import supabase client
try:
    from supabase import Client, create_client
    HAS_SUPABASE = True
except ImportError:
    HAS_SUPABASE = False
    logger.debug("Supabase python package not installed or import failed.")


def get_supabase_client() -> Optional["Client"]:
    """Initialize and return the Supabase client if credentials are configured."""
    if not HAS_SUPABASE:
        return None

    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_KEY") or os.environ.get("SUPABASE_KEY") or os.environ.get("SUPABASE_ANON_KEY")

    if not url or not key:
        logger.debug("Supabase credentials not configured in environment variables.")
        return None

    try:
        return create_client(url, key)
    except Exception as e:
        logger.warning(f"Failed to create Supabase client: {e}")
        return None


async def publish_report(
    topic: str,
    full_report: str,
    confidence_score: float = 0.0,
    source_count: int = 0,
    sources: List[Dict[str, Any]] | None = None,
    keywords: List[str] | None = None,
    user_id: str | None = None,
    summary: str | None = None,
) -> Dict[str, Any] | None:
    """Publish a completed research report to the Supabase database.

    Returns the inserted record if successful, or None.
    """
    client = get_supabase_client()
    if not client:
        logger.debug("Skipping Supabase report publish (not configured).")
        return None

    sources = sources or []
    keywords = keywords or []
    
    # Generate simple summary from report if not provided
    if not summary and full_report:
        lines = full_report.split("\n")
        summary_lines = []
        for line in lines:
            if line.startswith("#"):
                continue
            if line.strip():
                summary_lines.append(line.strip())
            if len(summary_lines) >= 3:
                break
        summary = " ".join(summary_lines)

    data = {
        "topic": topic,
        "summary": summary or topic,
        "full_report": full_report,
        "confidence_score": float(confidence_score),
        "source_count": int(source_count),
        "sources": sources,
        "keywords": keywords,
    }

    if user_id:
        data["user_id"] = user_id

    try:
        logger.info(f"Publishing report to Supabase: {topic[:30]}...")
        # Offload sync client calls to a thread pool to avoid blocking the event loop
        response = await asyncio.to_thread(
            lambda: client.table("reports").insert(data).execute()
        )
        
        if response.data and len(response.data) > 0:
            logger.info("Successfully published report to Supabase.")
            return response.data[0]
        
        logger.warning("Supabase insertion completed but returned no data.")
        return None
    except Exception as e:
        logger.error(f"Failed to publish report to Supabase: {e}")
        return None


async def create_job(topic: str, user_id: str | None = None) -> Dict[str, Any] | None:
    """Create a new pending research job in Supabase."""
    client = get_supabase_client()
    if not client:
        return None

    data = {
        "topic": topic,
        "status": "pending",
    }
    if user_id:
        data["user_id"] = user_id

    try:
        response = await asyncio.to_thread(
            lambda: client.table("forge_jobs").insert(data).execute()
        )
        if response.data and len(response.data) > 0:
            return response.data[0]
        return None
    except Exception as e:
        logger.error(f"Failed to create job in Supabase: {e}")
        return None


FORGE_JOB_TTL_DAYS = int(os.environ.get("FORGE_JOB_TTL_DAYS", 30))
_TERMINAL_JOB_STATUSES = {"completed", "failed"}


async def update_job_status(
    job_id: str, status: str, error_message: str | None = None
) -> bool:
    """Update status of a research job in Supabase.

    #1619: reaching a terminal status (completed/failed) sets expires_at
    FORGE_JOB_TTL_DAYS out, so cleanup_expired_jobs.py can later delete it.
    """
    client = get_supabase_client()
    if not client:
        return False

    data = {
        "status": status,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    if error_message:
        data["error_message"] = error_message
    if status in _TERMINAL_JOB_STATUSES:
        data["expires_at"] = (
            datetime.now(UTC) + timedelta(days=FORGE_JOB_TTL_DAYS)
        ).isoformat()

    try:
        response = await asyncio.to_thread(
            lambda: client.table("forge_jobs").update(data).eq("id", job_id).execute()
        )
        return len(response.data) > 0
    except Exception as e:
        logger.error(f"Failed to update job status in Supabase: {e}")
        return False


# Reference frontier-model pricing (USD per 1M tokens) used only to compute
# an informational "what this would've cost on a frontier model" comparison.
# Not used for billing or model routing. Source: Anthropic's published API
# pricing for claude-opus-4, captured 2026-08 -- rates may drift over time;
# this is a rough reference point, not a live-priced billing figure.
# Source: https://openrouter.ai/models/anthropic/claude-opus-4 (pricing as of 2026-09-21)
FRONTIER_PRICING: Dict[str, Dict[str, float]] = {
    "claude-opus-4": {"input": 15.00, "output": 75.00},
}
# NOTE: 아래 가격은 실제 호출용 기본 모델이 아니라, 저비용 모델 사용으로 절감한 비용(cost savings)을
# 산출하기 위한 비교 기준치(reference benchmark) 전용 상수입니다. 런타임 LLM 기본값은 반드시 low-cost 모델이어야 합니다.
DEFAULT_FRONTIER_MODEL = "claude-opus-4"


def frontier_equivalent_cost_usd(
    prompt_tokens: int, completion_tokens: int, frontier_model: str = DEFAULT_FRONTIER_MODEL
) -> float:
    """Price a given token count at reference frontier-model rates."""
    rates = FRONTIER_PRICING.get(frontier_model, FRONTIER_PRICING[DEFAULT_FRONTIER_MODEL])
    return (prompt_tokens / 1_000_000) * rates["input"] + (completion_tokens / 1_000_000) * rates["output"]


async def update_session_tokens_and_cost(session_id: str) -> bool:
    """Aggregate tokens and cost from history events for a session and update session metadata."""
    client = get_supabase_client()
    if not client:
        return False
    try:
        response = await asyncio.to_thread(
            lambda: client.table("sparkleforge_history_events")
            .select("metadata")
            .eq("session_id", session_id)
            .execute()
        )
        events = response.data or []
        total_tokens = 0
        total_cost_usd = 0.0
        for ev in events:
            meta = ev.get("metadata") or {}
            if isinstance(meta, str):
                import json
                try:
                    meta = json.loads(meta)
                except (json.JSONDecodeError, TypeError, ValueError):
                    meta = {}
            usage = meta.get("token_usage") or {}
            total_tokens += usage.get("total_tokens", 0)
            total_cost_usd += meta.get("estimated_cost", 0.0)

        await asyncio.to_thread(
            lambda: client.table("sparkleforge_sessions")
            .update({"metadata": {"total_tokens": total_tokens, "total_cost_usd": total_cost_usd}})
            .eq("id", session_id)
            .execute()
        )
        return True
    except Exception as e:
        logger.error(f"Failed to update session tokens and cost: {e}")
        return False


class SupabaseQueryError(Exception):
    """Raised when a configured Supabase query itself fails (network, auth, etc).

    Distinct from returning None, which means "not configured" or "no such
    row" -- callers (e.g. the status API) need to tell those apart to return
    503 vs 404 instead of treating every failure as "not found".
    """


_JOB_STATUS_COLUMNS = "id,topic,status,user_id,error_message,created_at,updated_at"
_REPORT_COLUMNS = (
    "id,topic,summary,full_report,confidence_score,source_count,sources,"
    "keywords,user_id,created_at"
)


async def get_job_status(job_id: str) -> Dict[str, Any] | None:
    """Fetch one research job's row from Supabase by id, or None if unconfigured/not found.

    Raises SupabaseQueryError if the query itself fails (row not present is
    not a failure -- that's a None return).
    """
    client = get_supabase_client()
    if not client:
        return None

    try:
        response = await asyncio.to_thread(
            lambda: client.table("forge_jobs")
            .select(_JOB_STATUS_COLUMNS)
            .eq("id", job_id)
            .limit(1)
            .execute()
        )
    except Exception as e:
        logger.error(f"Failed to fetch job status from Supabase: {e}")
        raise SupabaseQueryError(str(e)) from e
    return response.data[0] if response.data else None


async def get_report(report_id: str) -> Dict[str, Any] | None:
    """Fetch one published report row from Supabase by id, or None if unconfigured/not found.

    Raises SupabaseQueryError if the query itself fails (row not present is
    not a failure -- that's a None return).
    """
    client = get_supabase_client()
    if not client:
        return None

    try:
        response = await asyncio.to_thread(
            lambda: client.table("reports")
            .select(_REPORT_COLUMNS)
            .eq("id", report_id)
            .limit(1)
            .execute()
        )
    except Exception as e:
        logger.error(f"Failed to fetch report from Supabase: {e}")
        raise SupabaseQueryError(str(e)) from e
    return response.data[0] if response.data else None


class SupabaseExporter:
    """Publishes reports to Supabase without blocking the event loop."""

    def __init__(self, client=None):
        self._client = client

    def _get_client(self):
        if self._client is None:
            self._client = get_supabase_client()
        return self._client

    async def publish_report(self, report: dict) -> None:
        await asyncio.to_thread(self._publish_report_sync, report)

    def _publish_report_sync(self, report: dict) -> None:
        client = self._get_client()
        if client:
            client.table("reports").insert(report).execute()
