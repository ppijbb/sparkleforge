"""Session Control & Backoffice (24/7 연중무휴 + 세션 관리)

세션 검색, 제어(중지/재개/삭제), 연속성 보장, 세션 단위 작업 제어 기능 제공.
백오피스 수준의 세션 관리 시스템.
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List

from src.utils.sparkleforge_history import (
    end_history_session,
    log_history_event,
    start_history_session,
)

logger = logging.getLogger(__name__)

BUDGET_WARNING_PCT = 80.0


@dataclass
class SessionQuota:
    """세션별 리소스 쿼터."""

    max_concurrent_sessions: int = 5
    max_tokens_per_session: int = 100000
    max_cost_per_session: float = 1.0
    wall_clock_timeout_seconds: int = 3600

    @classmethod
    def from_env(cls) -> "SessionQuota":
        """환경변수 오버라이드를 적용한 기본 쿼터를 생성한다. 이전 버전 호환성을 위해 대체 환경변수도 지원한다."""
        max_tokens = os.getenv("SESSION_MAX_TOKENS")
        if max_tokens is None:
            max_tokens = os.getenv("COST_BUDGET_SESSION_TOKEN_LIMIT")
            
        max_cost = os.getenv("SESSION_MAX_COST")
        if max_cost is None:
            max_cost = os.getenv("COST_BUDGET_SESSION_COST_LIMIT")
            
        timeout = os.getenv("SESSION_TIMEOUT")
        if timeout is None:
            timeout = os.getenv("SESSION_TIMEOUT_SECONDS")

        return cls(
            max_concurrent_sessions=int(
                os.getenv("MAX_CONCURRENT_SESSIONS", cls.max_concurrent_sessions)
            ),
            max_tokens_per_session=int(max_tokens) if max_tokens is not None else cls.max_tokens_per_session,
            max_cost_per_session=float(max_cost) if max_cost is not None else cls.max_cost_per_session,
            wall_clock_timeout_seconds=int(timeout) if timeout is not None else cls.wall_clock_timeout_seconds,
        )


class SessionStatus(Enum):
    """세션 상태."""

    ACTIVE = "active"  # 실행 중
    PAUSED = "paused"  # 일시 중지
    COMPLETED = "completed"  # 완료
    FAILED = "failed"  # 실패
    CANCELLED = "cancelled"  # 취소됨
    WAITING = "waiting"  # 대기 중 (사용자 응답 등)
    QUOTA_EXCEEDED = "quota_exceeded"  # 토큰/비용 쿼터 초과로 강제 종료됨


class TaskStatus(Enum):
    """작업 상태."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


@dataclass
class SessionInfo:
    """세션 정보."""

    session_id: str
    status: SessionStatus
    created_at: datetime
    last_activity: datetime
    user_query: str | None = None
    current_task: str | None = None
    progress_percentage: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0


@dataclass
class TaskInfo:
    """작업 정보."""

    task_id: str
    session_id: str
    status: TaskStatus
    task_type: str
    description: str
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    progress: float = 0.0
    result: Dict[str, Any] | None = None
    error: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class MemoryGovernor:
    """Automated memory governor monitoring RSS, token windows, cache hit rates,
    and subagent lifecycle events with watermark-based compaction and backpressure.
    """
    def __init__(self, rss_watermark_pct: float = 70.0, backpressure_watermark_pct: float = 85.0):
        self.rss_watermark_pct = rss_watermark_pct
        self.backpressure_watermark_pct = backpressure_watermark_pct
        self._subagent_admission_queue: asyncio.Queue | None = None
        self.lock = asyncio.Lock()

    def get_process_rss_mb(self) -> float:
        try:
            import psutil
            process = psutil.Process(os.getpid())
            return process.memory_info().rss / (1024 * 1024)
        except Exception:
            return 0.0

    def check_memory_watermarks(self, shared_memory: Any = None) -> str:
        """Check watermarks and trigger compaction or backpressure if needed."""
        rss = self.get_process_rss_mb()
        # Assume a nominal container/system limit or evaluate relative to typical limits (e.g., 4096MB)
        limit_mb = float(os.getenv("SPARKLEFORGE_MAX_RSS_MB", "4096"))
        pct = (rss / limit_mb) * 100.0 if limit_mb > 0 else 0.0

        if pct >= self.backpressure_watermark_pct:
            logger.warning(f"🚨 Memory pressure at {pct:.1f}% RSS — applying subagent admission backpressure.")
            return "backpressure"
        elif pct >= self.rss_watermark_pct:
            logger.info(f"⚠️ Memory pressure at {pct:.1f}% RSS — compacting L1 working context and evicting cold cache entries.")
            if shared_memory:
                try:
                    shared_memory.global_cache.cleanup_expired()
                    for sc in shared_memory.session_caches.values():
                        sc.cleanup_expired()
                except Exception:
                    pass
            return "compact"
        return "normal"

    async def admit_subagent(self, coro_factory, max_queue_size: int = 500) -> Any:
        """Bounded asyncio.Queue admission backpressure on new subagent spawns."""
        if self._subagent_admission_queue is None:
            self._subagent_admission_queue = asyncio.Queue(maxsize=max_queue_size)
        
        # Check watermarks before admission
        status = self.check_memory_watermarks()
        if status == "backpressure":
            # Delay admission slightly or apply backpressure
            await asyncio.sleep(0.05)

        await self._subagent_admission_queue.put(1)
        try:
            return await coro_factory()
        finally:
            try:
                self._subagent_admission_queue.get_nowait()
                self._subagent_admission_queue.task_done()
            except Exception:
                pass

    def release_subagent_frame(self, session_id: str, task_id: str, session_control: Any) -> None:
        """Immediately release and GC finished/cancelled subagent state frames and task handles."""
        if session_id in session_control.session_tasks and task_id in session_control.session_tasks[session_id]:
            del session_control.session_tasks[session_id][task_id]
        # Force garbage collection hint
        import gc
        gc.collect()
        logger.debug(f"Reclaimed subagent state frame for session={session_id}, task={task_id}")


class SessionControl:
    """세션 제어 및 백오피스 시스템."""

    # 쿼터 기본값
    DEFAULT_MAX_CONCURRENT_SESSIONS = 5
    DEFAULT_MAX_TOKENS_PER_SESSION = 100000
    DEFAULT_BUDGET_PER_SESSION = 1.0
    DEFAULT_TIMEOUT_SECONDS = 3600

    def __init__(self):
        """초기화."""
        from src.core.checkpoint_manager import CheckpointManager
        from src.core.session_manager import get_session_manager

        self.session_manager = get_session_manager()
        self.checkpoint_manager = CheckpointManager()

        # 활성 세션 추적
        self.active_sessions: Dict[str, Dict[str, Any]] = {}
        self.session_tasks: Dict[str, Dict[str, TaskInfo]] = (
            {}
        )  # session_id -> {task_id -> TaskInfo}
        self.session_controls: Dict[str, asyncio.Event] = {}  # session_id -> control event
        self._session_quotas: Dict[str, Dict[str, Any]] = {}  # session_id -> quota state
        self.current_session_id: str | None = None

        logger.info("SessionControl initialized")
        self.default_quota = SessionQuota.from_env()
        self.memory_governor = MemoryGovernor()

    async def search_sessions(
        self,
        query: str | None = None,
        status: SessionStatus | None = None,
        tags: List[str] | None = None,
        created_after: datetime | None = None,
        created_before: datetime | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[SessionInfo]:
        """세션 검색.

        Args:
            query: 검색 쿼리 (user_query, session_id 등에서 검색)
            status: 상태 필터
            tags: 태그 필터
            created_after: 생성일 이후
            created_before: 생성일 이전
            limit: 최대 결과 수
            offset: 오프셋

        Returns:
            세션 정보 리스트
        """
        # 저장된 세션 목록 가져오기
        all_sessions = self.session_manager.list_sessions(limit=limit * 2, offset=offset)

        results = []

        for session_meta in all_sessions:
            session_id = session_meta.session_id

            # 활성 세션 정보와 병합
            active_info = self.active_sessions.get(session_id, {})

            # 상태 결정
            if session_id in self.active_sessions:
                status_val = active_info.get("status", SessionStatus.ACTIVE)
            else:
                status_val = SessionStatus.COMPLETED

            # 필터 적용
            if status and status_val != status:
                continue

            if tags and not any(tag in session_meta.tags for tag in tags):
                continue

            if created_after and session_meta.created_at < created_after:
                continue

            if created_before and session_meta.created_at > created_before:
                continue

            if query:
                query_lower = query.lower()
                if (
                    query_lower not in session_id.lower()
                    and query_lower not in (session_meta.description or "").lower()
                    and query_lower not in (active_info.get("user_query", "") or "").lower()
                ):
                    continue

            # SessionInfo 생성
            session_info = SessionInfo(
                session_id=session_id,
                status=status_val,
                created_at=session_meta.created_at,
                last_activity=session_meta.last_accessed,
                user_query=active_info.get("user_query"),
                current_task=active_info.get("current_task"),
                progress_percentage=active_info.get("progress", 0.0),
                metadata=active_info.get("metadata", {}),
                tags=session_meta.tags,
                error_count=active_info.get("error_count", 0),
                warning_count=active_info.get("warning_count", 0),
            )

            results.append(session_info)

        # 정렬 (최근 활동 순)
        results.sort(key=lambda x: x.last_activity, reverse=True)

        return results[:limit]

    async def get_session(self, session_id: str) -> SessionInfo | None:
        """세션 정보 조회.

        Args:
            session_id: 세션 ID

        Returns:
            SessionInfo 또는 None
        """
        # 활성 세션 확인
        if session_id in self.active_sessions:
            active_info = self.active_sessions[session_id]
            return SessionInfo(
                session_id=session_id,
                status=active_info.get("status", SessionStatus.ACTIVE),
                created_at=active_info.get("created_at", datetime.now()),
                last_activity=active_info.get("last_activity", datetime.now()),
                user_query=active_info.get("user_query"),
                current_task=active_info.get("current_task"),
                progress_percentage=active_info.get("progress", 0.0),
                metadata=active_info.get("metadata", {}),
                tags=active_info.get("tags", []),
                error_count=active_info.get("error_count", 0),
                warning_count=active_info.get("warning_count", 0),
            )

        # 저장된 세션 확인
        session_state = self.session_manager.load_session(session_id)
        if session_state:
            return SessionInfo(
                session_id=session_id,
                status=SessionStatus.COMPLETED,
                created_at=datetime.fromisoformat(
                    session_state.metadata.get("created_at", datetime.now().isoformat())
                ),
                last_activity=datetime.fromisoformat(
                    session_state.metadata.get("last_accessed", datetime.now().isoformat())
                ),
                metadata=session_state.metadata,
                tags=session_state.metadata.get("tags", []),
            )

        return None

    async def pause_session(self, session_id: str) -> bool:
        """세션 일시 중지.

        Args:
            session_id: 세션 ID

        Returns:
            성공 여부
        """
        if session_id not in self.active_sessions:
            logger.warning(f"Session not active: {session_id}")
            return False

        # 제어 이벤트 설정
        if session_id not in self.session_controls:
            self.session_controls[session_id] = asyncio.Event()

        self.session_controls[session_id].clear()  # pause 신호

        # 상태 업데이트
        self.active_sessions[session_id]["status"] = SessionStatus.PAUSED
        self.active_sessions[session_id]["paused_at"] = datetime.now()

        logger.info(f"Session paused: {session_id}")
        return True

    async def resume_session(self, session_id: str) -> bool:
        """세션 재개.

        Args:
            session_id: 세션 ID

        Returns:
            성공 여부
        """
        if session_id not in self.active_sessions:
            logger.warning(f"Session not active: {session_id}")
            return False

        # 제어 이벤트 설정
        if session_id in self.session_controls:
            self.session_controls[session_id].set()  # resume 신호

        # 상태 업데이트
        self.active_sessions[session_id]["status"] = SessionStatus.ACTIVE
        if "paused_at" in self.active_sessions[session_id]:
            paused_at = self.active_sessions[session_id]["paused_at"]
            pause_duration = (datetime.now() - paused_at).total_seconds()
            self.active_sessions[session_id]["total_pause_time"] = (
                self.active_sessions[session_id].get("total_pause_time", 0) + pause_duration
            )
            del self.active_sessions[session_id]["paused_at"]

        logger.info(f"Session resumed: {session_id}")
        return True

    async def cancel_session(self, session_id: str, reason: str | None = None) -> bool:
        """세션 취소.

        Args:
            session_id: 세션 ID
            reason: 취소 사유 (쿼터 초과 등, 선택)

        Returns:
            성공 여부
        """
        if session_id not in self.active_sessions:
            logger.warning(f"Session not active: {session_id}")
            return False

        # 상태 업데이트
        self.active_sessions[session_id]["status"] = SessionStatus.CANCELLED
        self.active_sessions[session_id]["cancelled_at"] = datetime.now()
        if reason:
            self.active_sessions[session_id]["cancel_reason"] = reason

        # 제어 이벤트 설정 (취소 신호)
        if session_id in self.session_controls:
            self.session_controls[session_id].clear()

        # 모든 작업 취소
        if session_id in self.session_tasks:
            for task_info in self.session_tasks[session_id].values():
                if task_info.status == TaskStatus.RUNNING:
                    task_info.status = TaskStatus.CANCELLED
                    task_info.completed_at = datetime.now()

        logger.info(f"Session cancelled: {session_id}")
        return True

    async def cancel_session_with_reason(self, session_id: str, reason: str) -> bool:
        """사유를 기록하며 세션 취소.

        Args:
            session_id: 세션 ID
            reason: 취소 사유 (쿼터 초과 등)

        Returns:
            성공 여부
        """
        return await self.cancel_session(session_id, reason=reason)

    async def delete_session(self, session_id: str, delete_storage: bool = True) -> bool:
        """세션 삭제.

        Args:
            session_id: 세션 ID
            delete_storage: 저장소에서도 삭제할지 여부

        Returns:
            성공 여부
        """
        # 활성 세션에서 제거
        if session_id in self.active_sessions:
            # 먼저 취소
            await self.cancel_session(session_id)
            del self.active_sessions[session_id]

        # 제어 이벤트 제거
        if session_id in self.session_controls:
            del self.session_controls[session_id]

        # 작업 정보 제거
        if session_id in self.session_tasks:
            del self.session_tasks[session_id]

        # 저장소에서 삭제
        if delete_storage:
            success = self.session_manager.delete_session(session_id)
            if success:
                logger.info(f"Session deleted from storage: {session_id}")
            else:
                logger.warning(f"Failed to delete session from storage: {session_id}")

        logger.info(f"Session deleted: {session_id}")
        return True

    async def restore_session(self, session_id: str) -> Dict[str, Any] | None:
        """세션 복원 (연속성 보장).

        Args:
            session_id: 세션 ID

        Returns:
            복원된 상태 또는 None
        """
        # 저장된 세션 로드
        session_state = self.session_manager.load_session(session_id)
        if not session_state:
            logger.warning(f"Session not found: {session_id}")
            return None

        # 활성 세션으로 등록
        self.active_sessions[session_id] = {
            "status": SessionStatus.ACTIVE,
            "created_at": datetime.fromisoformat(
                session_state.metadata.get("created_at", datetime.now().isoformat())
            ),
            "last_activity": datetime.now(),
            "user_query": session_state.agent_state.get("user_query"),
            "metadata": session_state.metadata,
            "tags": session_state.metadata.get("tags", []),
            "restored": True,
            "restored_at": datetime.now().isoformat(),
        }

        # 제어 이벤트 생성
        if session_id not in self.session_controls:
            self.session_controls[session_id] = asyncio.Event()
            self.session_controls[session_id].set()  # 기본적으로 활성

        self.current_session_id = session_id
        logger.info(f"Session restored: {session_id}")
        return session_state.agent_state

    def get_session_state(self, session_id: str) -> Dict[str, Any] | None:
        """세션의 내부 상태(쿼터 포함)를 반환."""
        if session_id in self.active_sessions:
            state = self.active_sessions[session_id].copy()
            state["quota"] = self._session_quotas.get(session_id, {})
            return state
        return None

    def register_active_session(
        self, session_id: str, user_query: str, metadata: Dict[str, Any] | None = None
    ):
        """활성 세션 등록 및 쿼터 할당.

        Args:
            session_id: 세션 ID
            user_query: 사용자 쿼리
            metadata: 추가 메타데이터

        Raises:
            RuntimeError: 동시 세션 수 상한에 도달한 경우
        """
        # 동시 세션 캡 확인 (설정으로 오버라이드 가능, 기본값 DEFAULT_MAX_CONCURRENT_SESSIONS)
        active_sessions = [s for s in self.active_sessions.values() if s.get("status") == SessionStatus.ACTIVE]
        max_active_sessions = self._get_max_active_sessions()
        if len(active_sessions) >= max_active_sessions:
            raise RuntimeError(
                f"Active session quota reached ({len(active_sessions)}/{max_active_sessions}); "
                "cancel an existing session before creating a new one."
            )

        self._session_quotas[session_id] = {
            "max_tokens": self.default_quota.max_tokens_per_session,
            "budget": self.default_quota.max_cost_per_session,
            "timeout": self.default_quota.wall_clock_timeout_seconds,
            "start_time": time.time(),
            "tokens_used": 0,
            "cost_incurred": 0.0,
        }

        self.active_sessions[session_id] = {
            "status": SessionStatus.ACTIVE,
            "created_at": datetime.now(),
            "last_activity": datetime.now(),
            "user_query": user_query,
            "current_task": None,
            "progress": 0.0,
            "metadata": metadata or {},
            "tags": [],
            "error_count": 0,
            "warning_count": 0,
        }

        # 제어 이벤트 생성
        if session_id not in self.session_controls:
            self.session_controls[session_id] = asyncio.Event()
            self.session_controls[session_id].set()  # 기본적으로 활성

        # 작업 딕셔너리 초기화
        if session_id not in self.session_tasks:
            self.session_tasks[session_id] = {}

        self.current_session_id = session_id
        logger.info(f"Active session registered: {session_id}")

    def release_active_session(self, session_id: str, status: SessionStatus = SessionStatus.COMPLETED) -> None:
        """세션 종료 후 동시 세션 카운트에서 제외 (쿼터 슬롯 반환).

        register_active_session()으로 등록된 세션은 실행이 끝난 뒤 반드시 이
        메서드를 호출해야 카운트에서 빠진다 — 그렇지 않으면 프로세스 수명 동안
        (예: REPL 모드에서 여러 요청을 처리하는 동안) 슬롯이 영구히 점유된다.
        등록되지 않은 session_id는 안전하게 무시한다.
        """
        if session_id in self.active_sessions:
            self.active_sessions[session_id]["status"] = status

    def _ensure_history_session(self, session_id: str, q: Dict[str, Any]) -> str:
        """Lazily start (and cache) the sparkleforge_history session backing this
        SessionControl session_id (see #1618) -- these are different id spaces:
        SessionControl session_ids are plain strings like "session_20260921_...",
        not the UUIDs sparkleforge_history_events.session_id has a foreign key to.
        """
        history_session_id = q.get("history_session_id")
        if history_session_id is None:
            history_session_id = start_history_session("session_control", external_ref=session_id)
            q["history_session_id"] = history_session_id
        return history_session_id

    async def _cancel_for_quota_exceeded(self, session_id: str, reason: str) -> None:
        """Cancel a session for a budget/token overage, then mark it QUOTA_EXCEEDED
        (cancel_session() always sets CANCELLED, which would otherwise overwrite
        this more specific status once the task runs)."""
        await self.cancel_session(session_id, reason=reason)
        if session_id in self.active_sessions:
            self.active_sessions[session_id]["status"] = SessionStatus.QUOTA_EXCEEDED

    def check_quotas(self, session_id: str) -> bool:
        """쿼터 초과 여부 확인 및 초과 시 자동 취소."""
        if session_id not in self._session_quotas:
            return True

        q = self._session_quotas[session_id]
        cost_pct = (q["cost_incurred"] / q["budget"] * 100.0) if q["budget"] > 0 else 0.0
        token_pct = (q["tokens_used"] / q["max_tokens"] * 100.0) if q["max_tokens"] > 0 else 0.0
        budget_pct = max(cost_pct, token_pct)
        cost_exceeded = q["cost_incurred"] >= q["budget"]
        tokens_exceeded = q["tokens_used"] >= q["max_tokens"]
        is_budget_reason = cost_exceeded or tokens_exceeded
        timed_out = time.time() - q["start_time"] > q["timeout"]

        usage_metadata = {
            "cost_incurred": q["cost_incurred"],
            "budget": q["budget"],
            "tokens_used": q["tokens_used"],
            "max_tokens": q["max_tokens"],
        }
        if is_budget_reason and not q.get("budget_exceeded_logged"):
            q["budget_exceeded_logged"] = True
            if cost_exceeded and tokens_exceeded:
                reason = "cost_and_tokens_exceeded"
            elif cost_exceeded:
                reason = "cost_exceeded"
            else:
                reason = "tokens_exceeded"
            history_session_id = self._ensure_history_session(session_id, q)
            log_history_event(
                history_session_id,
                "budget_exceeded",
                f"session {session_id} exceeded its {reason} quota",
                level="error",
                metadata={**usage_metadata, "reason": reason},
            )
            end_history_session(
                history_session_id, status="quota_exceeded", metadata={"reason": reason}
            )
        elif budget_pct >= BUDGET_WARNING_PCT and not q.get("budget_warning_logged"):
            q["budget_warning_logged"] = True
            history_session_id = self._ensure_history_session(session_id, q)
            log_history_event(
                history_session_id,
                "budget_warning",
                f"session {session_id} reached {budget_pct:.0f}% of its token/cost budget",
                level="warning",
                metadata=usage_metadata,
            )

        if timed_out or is_budget_reason:
            logger.warning(f"Session {session_id} exceeded quotas and was cancelled.")
            try:
                from src.core.surface.notification_channel import (
                    NotificationChannel,
                    Notification,
                    NotificationLevel,
                )

                notification = Notification(
                    title="🛑 Session cancelled (quota exceeded)",
                    message=(
                        f"Session '{session_id}' was automatically cancelled after "
                        "exceeding its token/cost/time quota."
                    ),
                    level=NotificationLevel.WARNING,
                    action_id=session_id,
                )
                try:
                    loop = asyncio.get_running_loop()
                    loop.run_in_executor(None, NotificationChannel().send, notification)
                except RuntimeError:
                    NotificationChannel().send(notification)
            except Exception as notify_ex:
                logger.warning("Failed to send quota cancellation notification: %s", notify_ex)
            try:
                loop = asyncio.get_running_loop()
                if is_budget_reason:
                    loop.create_task(self._cancel_for_quota_exceeded(session_id, "quota_exceeded"))
                else:
                    loop.create_task(self.cancel_session(session_id))
            except RuntimeError:
                # check_quotas is called from sync code paths with no
                # guaranteed running event loop; fall back to a direct
                # status flip so callers still observe the right status.
                if session_id in self.active_sessions:
                    self.active_sessions[session_id]["status"] = (
                        SessionStatus.QUOTA_EXCEEDED if is_budget_reason else SessionStatus.CANCELLED
                    )
                    self.active_sessions[session_id]["cancelled_at"] = datetime.now()
            return False

        return True

    def record_usage(self, session_id: str, cost: float = 0.0, tokens: int = 0) -> None:
        """Anvil Phase A-1: accumulate real $ cost (and, if known, tokens) against
        a session's quota, so cost_incurred/tokens_used stop being permanently
        zero (they were tracked in the quota state but never written to --
        check_quotas' cost/token thresholds could never actually trip).

        Best-effort: a session_id with no tracked quota is a no-op (debug-logged,
        not raised -- callers on the hot LLM-call path must never fail on this).
        """
        q = self._session_quotas.get(session_id)
        if q is None:
            logger.debug("[SessionControl] record_usage: no tracked quota for session %s", session_id)
            return
        q["cost_incurred"] += cost
        q["tokens_used"] += tokens

    def get_quota_usage(self, session_id: str) -> Dict[str, Any] | None:
        """세션의 쿼터 사용량(잔여 토큰/비용, 남은 시간)을 조회.

        Args:
            session_id: 세션 ID

        Returns:
            사용량 딕셔너리 (tokens/cost/time 각각 used, limit, remaining, pct_used) 또는
            해당 세션에 쿼터가 없으면 None.
        """
        q = self._session_quotas.get(session_id)
        if q is None:
            return None

        elapsed = time.time() - q["start_time"]

        def _usage(used: float, limit: float) -> Dict[str, float]:
            remaining = max(limit - used, 0.0)
            pct_used = (used / limit * 100.0) if limit > 0 else 0.0
            return {"used": used, "limit": limit, "remaining": remaining, "pct_used": pct_used}

        if q.get("budget_exceeded_logged"):
            quota_event = "exceeded"
        elif q.get("budget_warning_logged"):
            quota_event = "warning"
        else:
            quota_event = "none"

        return {
            "tokens": _usage(q["tokens_used"], q["max_tokens"]),
            "cost": _usage(q["cost_incurred"], q["budget"]),
            "time": _usage(elapsed, q["timeout"]),
            "quota_event": quota_event,
        }

    def get_all_quota_usage(self) -> Dict[str, Dict[str, Any]]:
        """Anvil Phase A-2: cost/token/time usage for every currently tracked session."""
        return {
            session_id: self.get_quota_usage(session_id)
            for session_id in self._session_quotas
        }

    def update_session_quota(
        self,
        session_id: str,
        *,
        max_tokens: int | None = None,
        budget: float | None = None,
        timeout: int | None = None,
    ) -> bool:
        """활성 세션의 쿼터 설정을 변경.

        Args:
            session_id: 세션 ID
            max_tokens: 새 토큰 상한 (None이면 변경 안 함)
            budget: 새 비용 상한 (None이면 변경 안 함)
            timeout: 새 타임아웃(초) (None이면 변경 안 함)

        Returns:
            변경 성공 여부 (세션에 추적 중인 쿼터가 없으면 False)
        """
        q = self._session_quotas.get(session_id)
        if q is None:
            return False

        if max_tokens is not None:
            q["max_tokens"] = max_tokens
        if budget is not None:
            q["budget"] = budget
        if timeout is not None:
            q["timeout"] = timeout

        logger.info(f"Session {session_id} quota updated: {q}")
        return True

    def update_session_progress(
        self,
        session_id: str,
        current_task: str | None = None,
        progress: float | None = None,
    ):
        """세션 진행 상황 업데이트.

        Args:
            session_id: 세션 ID
            current_task: 현재 작업
            progress: 진행률 (0.0-100.0)
        """
        if session_id not in self.active_sessions:
            return

        # 쿼터 체크
        if not self.check_quotas(session_id):
            return

        self.active_sessions[session_id]["last_activity"] = datetime.now()

        if current_task is not None:
            self.active_sessions[session_id]["current_task"] = current_task

        if progress is not None:
            self.active_sessions[session_id]["progress"] = progress

    def register_task(
        self,
        session_id: str,
        task_id: str,
        task_type: str,
        description: str,
        metadata: Dict[str, Any] | None = None,
    ) -> TaskInfo:
        """작업 등록.

        Args:
            session_id: 세션 ID
            task_id: 작업 ID
            task_type: 작업 타입
            description: 작업 설명
            metadata: 추가 메타데이터

        Returns:
            TaskInfo
        """
        if session_id not in self.session_tasks:
            self.session_tasks[session_id] = {}

        task_info = TaskInfo(
            task_id=task_id,
            session_id=session_id,
            status=TaskStatus.PENDING,
            task_type=task_type,
            description=description,
            created_at=datetime.now(),
            metadata=metadata or {},
        )

        self.session_tasks[session_id][task_id] = task_info
        return task_info

    def update_task_status(
        self,
        session_id: str,
        task_id: str,
        status: TaskStatus,
        progress: float | None = None,
        result: Dict[str, Any] | None = None,
        error: str | None = None,
    ):
        """작업 상태 업데이트.

        Args:
            session_id: 세션 ID
            task_id: 작업 ID
            status: 상태
            progress: 진행률
            result: 결과
            error: 에러 메시지
        """
        if session_id not in self.session_tasks:
            return

        if task_id not in self.session_tasks[session_id]:
            return

        task_info = self.session_tasks[session_id][task_id]
        task_info.status = status

        if status == TaskStatus.RUNNING and not task_info.started_at:
            task_info.started_at = datetime.now()

        if status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
            task_info.completed_at = datetime.now()

        if progress is not None:
            task_info.progress = progress

        if result is not None:
            task_info.result = result

        if error is not None:
            task_info.error = error

    async def pause_task(self, session_id: str, task_id: str) -> bool:
        """작업 일시 중지.

        Args:
            session_id: 세션 ID
            task_id: 작업 ID

        Returns:
            성공 여부
        """
        if session_id not in self.session_tasks:
            return False

        if task_id not in self.session_tasks[session_id]:
            return False

        task_info = self.session_tasks[session_id][task_id]
        if task_info.status == TaskStatus.RUNNING:
            task_info.status = TaskStatus.PAUSED
            logger.info(f"Task paused: {session_id}/{task_id}")
            return True

        return False

    async def resume_task(self, session_id: str, task_id: str) -> bool:
        """작업 재개.

        Args:
            session_id: 세션 ID
            task_id: 작업 ID

        Returns:
            성공 여부
        """
        if session_id not in self.session_tasks:
            return False

        if task_id not in self.session_tasks[session_id]:
            return False

        task_info = self.session_tasks[session_id][task_id]
        if task_info.status == TaskStatus.PAUSED:
            task_info.status = TaskStatus.RUNNING
            logger.info(f"Task resumed: {session_id}/{task_id}")
            return True

        return False

    async def cancel_task(self, session_id: str, task_id: str) -> bool:
        """작업 취소.

        Args:
            session_id: 세션 ID
            task_id: 작업 ID

        Returns:
            성공 여부
        """
        if session_id not in self.session_tasks:
            return False

        if task_id not in self.session_tasks[session_id]:
            return False

        task_info = self.session_tasks[session_id][task_id]
        if task_info.status in [
            TaskStatus.RUNNING,
            TaskStatus.PAUSED,
            TaskStatus.PENDING,
        ]:
            task_info.status = TaskStatus.CANCELLED
            task_info.completed_at = datetime.now()
            logger.info(f"Task cancelled: {session_id}/{task_id}")
            return True

        return False

    def get_session_tasks(self, session_id: str) -> List[TaskInfo]:
        """세션의 모든 작업 조회.

        Args:
            session_id: 세션 ID

        Returns:
            작업 정보 리스트
        """
        if session_id not in self.session_tasks:
            return []

        return list(self.session_tasks[session_id].values())

    def get_task(self, session_id: str, task_id: str) -> TaskInfo | None:
        """작업 정보 조회.

        Args:
            session_id: 세션 ID
            task_id: 작업 ID

        Returns:
            TaskInfo 또는 None
        """
        if session_id not in self.session_tasks:
            return None

        return self.session_tasks[session_id].get(task_id)

    def check_session_control(self, session_id: str) -> bool:
        """세션 제어 상태 확인 (pause/resume 체크).

        Args:
            session_id: 세션 ID

        Returns:
            True면 계속 진행, False면 일시 중지
        """
        if session_id not in self.session_controls:
            return True

        event = self.session_controls[session_id]
        return event.is_set()

    def _get_max_active_sessions(self) -> int:
        """동시 활성 세션 상한을 조회한다 (설정으로 오버라이드 가능).

        Returns:
            상한 값. 설정에 없으면 DEFAULT_MAX_CONCURRENT_SESSIONS.
        """
        try:
            from src.core.config import get_config

            config = get_config()
            value = getattr(config, "max_active_sessions", None)
            if value is None and isinstance(config, dict):
                value = config.get("max_active_sessions")
            if value is None:
                return self.DEFAULT_MAX_CONCURRENT_SESSIONS
            return int(value)
        except Exception:
            return self.DEFAULT_MAX_CONCURRENT_SESSIONS

    async def wait_for_resume(self, session_id: str, timeout: float | None = None):
        """세션 재개 대기.

        Args:
            session_id: 세션 ID
            timeout: 타임아웃 (초, None이면 무제한)
        """
        if session_id not in self.session_controls:
            return

        event = self.session_controls[session_id]
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except TimeoutError:
            pass

    def get_active_sessions(self) -> List[SessionInfo]:
        """활성 세션 목록 조회.

        Returns:
            활성 세션 정보 리스트
        """
        sessions = []
        for session_id, active_info in self.active_sessions.items():
            sessions.append(
                SessionInfo(
                    session_id=session_id,
                    status=active_info.get("status", SessionStatus.ACTIVE),
                    created_at=active_info.get("created_at", datetime.now()),
                    last_activity=active_info.get("last_activity", datetime.now()),
                    user_query=active_info.get("user_query"),
                    current_task=active_info.get("current_task"),
                    progress_percentage=active_info.get("progress", 0.0),
                    metadata=active_info.get("metadata", {}),
                    tags=active_info.get("tags", []),
                    error_count=active_info.get("error_count", 0),
                    warning_count=active_info.get("warning_count", 0),
                )
            )

        return sessions

    def get_session_statistics(self) -> Dict[str, Any]:
        """세션 통계 조회.

        Returns:
            통계 딕셔너리
        """
        active_count = len(self.active_sessions)
        total_tasks = sum(len(tasks) for tasks in self.session_tasks.values())

        status_counts = {}
        for active_info in self.active_sessions.values():
            status = active_info.get("status", SessionStatus.ACTIVE).value
            status_counts[status] = status_counts.get(status, 0) + 1

        return {
            "active_sessions": active_count,
            "total_tasks": total_tasks,
            "quotas": {
                "max_concurrent": self.DEFAULT_MAX_CONCURRENT_SESSIONS,
                "active_count": active_count,
                "limit_reached": active_count >= self.DEFAULT_MAX_CONCURRENT_SESSIONS
            },
            "status_distribution": status_counts,
            "sessions_by_status": status_counts,
        }


# 전역 인스턴스
_session_control: SessionControl | None = None


def get_session_control() -> SessionControl:
    """전역 세션 제어 인스턴스 반환."""
    global _session_control
    if _session_control is None:
        _session_control = SessionControl()
    return _session_control
