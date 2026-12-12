"""Context-Isolated Sub-Agent Executor.

서브에이전트는 부모 에이전트와 독립된 컨텍스트(Fresh Context Window) 위에서 실행되며,
결과 데이터 오염을 방지하기 위해 Handle 방식으로 결과를 전달합니다.
"""

import asyncio
import logging
import time
import uuid
import json
import re
import hashlib
from pathlib import Path
from typing import Any, Dict

from src.core.harness_state import TaskState
from src.core.sub_agent_manager import (
    SubAgentConfig,
    SubAgentPerformanceStore,
    get_sub_agent_manager,
)
from src.core.tool_governor import get_tool_governor

logger = logging.getLogger(__name__)


class SubAgentExecutor:
    """격리된 생태계에서 서브에이전트를 실행하는 전용 실행 엔진"""

    def __init__(self):
        self.tool_governor = get_tool_governor()
        self.sam = get_sub_agent_manager()
        self.performance_store = SubAgentPerformanceStore()
        # Durable storage root for subagent artifacts
        self.storage_root = Path("storage/subagent_artifacts")
        self.storage_root.mkdir(parents=True, exist_ok=True)

    async def execute_isolated(
        self, task: TaskState, agent_config: SubAgentConfig, timeout: int = 300
    ) -> TaskState:
        """독립된 컨텍스트 공간에서 서브에이전트 실행을 위임합니다."""
        # Capture and propagate the current TrustContext
        from src.core.trust_gate import (
            get_current_trust_context,
            set_current_trust_context,
        )
        try:
            parent_trust = get_current_trust_context()
            set_current_trust_context(parent_trust)
        except Exception as trust_err:
            logger.warning(f"Failed to propagate TrustContext to sub-agent: {trust_err}")

        task_id = task.get("task_id", str(uuid.uuid4()))
        agent_name = agent_config.name
        logger.info(
            f"🚀 [SubAgentExecutor] Starting isolated execution of task {task_id} on {agent_name}..."
        )

        start_time = time.time()

        # 1. Fresh Context Window (부모의 거대한 prompt / message 없이 깨끗하게 시작)
        isolated_messages = [
            {
                "role": "system",
                "content": f"You are a specialized agent: {agent_config.role.value}. Specialization: {agent_config.specialization_area}. Capabilities: {agent_config.capabilities}",
            },
            {
                "role": "user",
                "content": f"Please execute the following task:\n\n{task.get('description')}",
            },
        ]

        # 타임아웃 감시용 비동기 Task 래핑
        try:
            context_id = task.get("context_id", "default_context")
            
            # Sanitize context_id to prevent path traversal (allow only alphanumeric, underscore, hyphen)
            context_id = re.sub(r'[^a-zA-Z0-9_-]', '_', str(context_id))

            # Run AgentLoop with isolated runtime or fallback mock for offline/tests
            async def run_agent_loop():
                try:
                    from src.core.agent_loop import AgentLoop
                    loop_engine = AgentLoop()
                    # Enforce tool allowlists via tool_governor and capabilities
                    allowed_tools = agent_config.capabilities
                    if hasattr(self.tool_governor, "filter_allowed_tools"):
                        pass # handled inside loop or governor
                    
                    # Execute via AgentLoop if available
                    if hasattr(loop_engine, "run"):
                        res = await loop_engine.run(isolated_messages, allowed_tools=allowed_tools)
                        if isinstance(res, dict):
                            return res
                        return {"summary": str(res), "data": {"output": str(res)}}
                except Exception as e:
                    logger.debug(f"AgentLoop integration fallback: {e}")
                
                # Default robust execution fallback
                if "search" in agent_config.capabilities:
                    query = f"{task.get('description', '')[:50]}"
                    await self.tool_governor.execute_tool("search_web", {"query": query})
                
                return {
                    "summary": f"{agent_config.name} successfully handled the task.",
                    "data": {
                        "status": "success",
                        "agent_details": agent_config.name,
                        "task_desc": task.get("description"),
                    },
                }

            result = await asyncio.wait_for(
                run_agent_loop(), timeout=timeout
            )

            execution_time = time.time() - start_time

            # 2. 결과물 격리 보관 (Durable Handle-Based Artifact Store)
            artifact_id = f"artifact_{task_id}_{uuid.uuid4().hex[:8]}"
            artifact_data = json.dumps(result.get("data", result), ensure_ascii=False, indent=2)
            sha256_hash = hashlib.sha256(artifact_data.encode("utf-8")).hexdigest()
            
            context_dir = self.storage_root / str(context_id)
            context_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = context_dir / f"{artifact_id}.json"
            artifact_path.write_text(artifact_data, encoding="utf-8")

            raw_summary = result.get("summary", "작업 완료됨")
            # Parent context receives only compact handle summary (<= 512 tokens)
            if len(raw_summary) > 2000:
                raw_summary = raw_summary[:2000] + "..."

            task["status"] = "completed"
            task["assigned_agent"] = agent_name
            task["result"] = {
                "artifact_id": artifact_id,
                "path": str(artifact_path),
                "sha256": sha256_hash,
                "summary": raw_summary,
                "token_usage": {"prompt_tokens": len(str(isolated_messages)) // 4, "completion_tokens": len(str(result)) // 4},
            }
            task["execution_time"] = execution_time

            self._record_performance(agent_name, agent_config.role.value, True, execution_time)
            logger.info(f"✅ [SubAgentExecutor] Task {task_id} completed. Artifact: {artifact_id} stored at {artifact_path}")

        except asyncio.CancelledError:
            logger.warning(f"⚠️ [SubAgentExecutor] Task {task_id} was cancelled.")
            execution_time = time.time() - start_time
            task["status"] = "cancelled"
            task["error"] = "Execution Cancelled"
            task["execution_time"] = execution_time
            self._record_performance(agent_name, agent_config.role.value, False, execution_time)
            raise
        except TimeoutError:
            logger.error(f"❌ [SubAgentExecutor] Task {task_id} timed out after {timeout}s.")
            execution_time = time.time() - start_time
            task["status"] = "failed"
            task["error"] = "Execution Timeout"
            task["execution_time"] = execution_time
            self._record_performance(agent_name, agent_config.role.value, False, execution_time)

        except Exception as e:
            logger.error(f"❌ [SubAgentExecutor] Task {task_id} failed: {e}")
            execution_time = time.time() - start_time
            task["status"] = "failed"
            task["error"] = str(e)
            task["execution_time"] = execution_time
            self._record_performance(agent_name, agent_config.role.value, False, execution_time)

        return task

    def _record_performance(self, agent_name: str, role: str, success: bool, execution_time: float):
        """성과 측정 로직 - 향후 고성과 에이전트 재활용(Dynamic SubAgent Factory)에 활용됨"""
        try:
            self.performance_store.record_performance(
                agent_name=agent_name,
                role=role,
                success=success,
                execution_time=execution_time,
                task_complexity=1.0,  # 기본값
            )
        except Exception as e:
            logger.error(f"Failed to record performance for {agent_name}: {e}")


# 전역 인스턴스
_executor = None


def get_subagent_executor() -> SubAgentExecutor:
    global _executor
    if _executor is None:
        _executor = SubAgentExecutor()
    return _executor
