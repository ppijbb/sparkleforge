"""Local Researcher Project Configuration (v2.0 - 9대 혁신)

Centralized configuration management for advanced multi-agent research system.
Supports 9 core innovations: Adaptive Supervisor, Hierarchical Compression,
Multi-Model Orchestration, Continuous Verification, Streaming Pipeline,
Universal MCP Hub, Adaptive Context Window, Production-Grade Reliability,
Adaptive Research Depth.
"""

import os
from dataclasses import dataclass, field
from enum import Enum
import threading


def get_default_session_quota():
    """환경변수 기반 기본 쿼터 반환 (SessionQuota.from_env 위임)."""
    from src.core.session_control import SessionQuota

    return SessionQuota.from_env()
from typing import Any, Dict, List, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TaskType(Enum):
    """Task types for Multi-Model Orchestration (혁신 3)."""

    PLANNING = "planning"
    DEEP_REASONING = "deep_reasoning"
    VERIFICATION = "verification"
    GENERATION = "generation"
    COMPRESSION = "compression"
    RESEARCH = "research"


class LLMConfig(BaseModel):
    """LLM configuration settings - Multi-Model Orchestration (혁신 3)."""

    # Without this, temperature's ge=0.0/le=2.0 and max_tokens'/budget_limit's
    # bounds are only checked at construction time -- `cfg.llm.temperature =
    # 99.0` (config_set_command's generic dotted-path branch, or
    # handle_run_command's --max-tokens override) would silently persist an
    # out-of-range value with no error.
    model_config = ConfigDict(validate_assignment=True)

    # Primary provider (OpenRouter + Gemini 2.5 Flash Lite) - NO DEFAULTS
    provider: str = Field(description="LLM provider")
    primary_model: str = Field(description="Primary model")
    temperature: float = Field(ge=0.0, le=2.0, description="Temperature")
    max_tokens: int = Field(gt=0, description="Max tokens")
    api_key: str = Field(description="Google API key for Gemini models")

    # Multi-Model Orchestration (혁신 3) - OpenRouter Gemini 2.5 Flash-Lite 우선 - NO DEFAULTS
    planning_model: str = Field(description="Planning model")
    reasoning_model: str = Field(description="Reasoning model")
    verification_model: str = Field(description="Verification model")
    generation_model: str = Field(description="Generation model")
    compression_model: str = Field(description="Compression model")

    # OpenRouter API Key (Required) - NO DEFAULTS
    openrouter_api_key: str = Field(description="OpenRouter API key")

    # Cost optimization - NO DEFAULTS
    budget_limit: float = Field(ge=0.0, description="Budget limit")
    enable_cost_optimization: bool = Field(description="Enable cost optimization")

    # CLI Agent Support - 선택적 설정
    enable_cli_agents: bool = Field(default=False, description="Enable CLI agents")
    cli_agents_config: Dict[str, Any] = Field(
        default_factory=dict, description="CLI agent configurations"
    )

    # Claude Code settings
    claude_code_api_key: str | None = Field(default=None, description="Claude Code API key")

    # SparkleLLM settings
    sparkle_llm_model_path: str | None = Field(default=None, description="SparkleLLM model path")

    # SparkleForge CLI settings
    sparkleforge_cli_api_key: str | None = Field(default=None, description="SparkleForge CLI API key")
    sparkleforge_cli_model: str = Field(default="google/gemini-3.5-flash-lite", description="SparkleForge CLI model")

    # Cline CLI settings
    cline_cli_config_path: str | None = Field(default=None, description="Cline CLI config path")

    @field_validator("openrouter_api_key")
    @classmethod
    def validate_openrouter_api_key(cls, v):
        from src.core.llm_manager.types import is_placeholder_api_key

        # 무료 모델 또는 플레이스홀더 키 설정 시 빈 문자열로 정규화
        if is_placeholder_api_key(v):
            return ""
        return v.strip()

    @field_validator("primary_model")
    @classmethod
    def validate_primary_model(cls, v):
        # 모든 OpenRouter 모델 허용
        if not v or v.strip() == "":
            raise ValueError("Primary model must be specified")
        return v

    @classmethod
    def validate_environment(cls):
        """환경 변수 검증 및 필수 설정 확인."""
        import os

        # 필수 환경 변수 검증
        required_vars = {
            "OPENROUTER_API_KEY": "OpenRouter API key is required",
            "LLM_MODEL": "LLM model must be specified",
        }

        missing_vars = []
        for var, message in required_vars.items():
            if not os.getenv(var):
                missing_vars.append(f"{var}: {message}")

        if missing_vars:
            raise ValueError("Missing required environment variables:\n" + "\n".join(missing_vars))

        # OpenRouter API 키 형식 검증
        api_key = os.getenv("OPENROUTER_API_KEY")
        if bool(api_key) and not api_key.startswith("sk-or-"):
            raise ValueError("OPENROUTER_API_KEY must start with 'sk-or-'")

        return True


class AgentConfig(BaseModel):
    """Agent-specific settings with Adaptive Supervisor (혁신 1)."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    # Basic settings - NO DEFAULTS
    max_retries: int = Field(ge=0, description="Max retries")
    timeout_seconds: int = Field(gt=0, description="Timeout seconds")
    enable_self_planning: bool = Field(description="Enable self planning")
    enable_agent_communication: bool = Field(description="Enable agent communication")

    # Adaptive Supervisor (혁신 1) - NO DEFAULTS
    max_concurrent_research_units: int = Field(gt=0, description="Max concurrent research units")
    min_researchers: int = Field(gt=0, description="Min researchers")
    max_researchers: int = Field(gt=0, description="Max researchers")
    enable_fast_track: bool = Field(description="Enable fast track")
    enable_auto_retry: bool = Field(description="Enable auto retry")
    priority_queue_enabled: bool = Field(description="Priority queue enabled")

    # Quality monitoring - NO DEFAULTS
    enable_quality_monitoring: bool = Field(description="Enable quality monitoring")
    quality_threshold: float = Field(ge=0.0, le=1.0, description="Quality threshold")


@dataclass
class ResearchPresetConfig:
    """연구 깊이 프리셋 설정 (9번째 혁신: Adaptive Research Depth)."""

    description: str
    planning: Dict[str, Any]  # Planning 단계 설정
    researching: Dict[str, Any]  # Researching 단계 설정
    reporting: Dict[str, Any]  # Reporting 단계 설정


@dataclass
class AdaptiveResearchDepthConfig:
    """Adaptive Research Depth 설정 (9번째 혁신)."""

    enabled: bool = True
    default_preset: str = "auto"  # quick, medium, deep, auto
    enable_progressive_deepening: bool = True
    enable_self_adjusting: bool = True
    enable_dynamic_iteration: bool = True

    # Preset configurations
    presets: Dict[str, ResearchPresetConfig] = field(default_factory=dict)

    def __post_init__(self):
        """기본 프리셋 설정 초기화."""
        if not self.presets:
            self.presets = {
                "quick": ResearchPresetConfig(
                    description="빠른 연구, 최소 깊이",
                    planning={
                        "decompose": {
                            "mode": "manual",
                            "initial_subtopics": 1,
                            "auto_max_subtopics": 2,
                        }
                    },
                    researching={"max_iterations": 1, "iteration_mode": "fixed"},
                    reporting={"min_section_length": 300},
                ),
                "medium": ResearchPresetConfig(
                    description="균형잡힌 연구",
                    planning={
                        "decompose": {
                            "mode": "manual",
                            "initial_subtopics": 5,
                            "auto_max_subtopics": 5,
                        }
                    },
                    researching={"max_iterations": 4, "iteration_mode": "fixed"},
                    reporting={"min_section_length": 500},
                ),
                "deep": ResearchPresetConfig(
                    description="깊이 있는 연구",
                    planning={
                        "decompose": {
                            "mode": "manual",
                            "initial_subtopics": 8,
                            "auto_max_subtopics": 8,
                        }
                    },
                    researching={"max_iterations": 7, "iteration_mode": "fixed"},
                    reporting={"min_section_length": 800},
                ),
                "auto": ResearchPresetConfig(
                    description="자율 결정 (에이전트가 최적 깊이 선택)",
                    planning={"decompose": {"mode": "auto", "auto_max_subtopics": 8}},
                    researching={"max_iterations": 6, "iteration_mode": "flexible"},
                    reporting={"min_section_length": 500},
                ),
            }


@dataclass
class ResearchConfig:
    """Research-specific settings with Streaming Pipeline (혁신 5) and Adaptive Research Depth (혁신 9)."""

    # Basic settings - NO DEFAULTS
    max_sources: int
    search_timeout: int
    enable_academic_search: bool
    enable_web_search: bool
    enable_browser_automation: bool

    # Streaming Pipeline (혁신 5) - NO DEFAULTS
    enable_streaming: bool
    stream_chunk_size: int
    enable_progressive_reporting: bool
    enable_incremental_save: bool

    # Parallel processing - NO DEFAULTS
    enable_parallel_compression: bool
    enable_parallel_verification: bool

    # Adaptive Research Depth (혁신 9) - Optional with defaults
    research_depth: AdaptiveResearchDepthConfig = field(default_factory=AdaptiveResearchDepthConfig)


@dataclass
class MCPConfig:
    """MCP integration settings - Universal MCP Hub (혁신 6)."""

    enabled: bool
    server_names: List[str]
    connection_timeout: int

    # Universal MCP Hub (혁신 6) - MCP만 사용 - NO DEFAULTS
    enable_plugin_architecture: bool
    enable_smart_tool_selection: bool
    enable_auto_fallback: bool

    # Tool categories - NO DEFAULTS
    search_tools: List[str]
    data_tools: List[str]
    code_tools: List[str]
    academic_tools: List[str]
    business_tools: List[str]

    # MCP Server Builder configuration - Optional with defaults
    builder_enabled: bool = True
    builder_temp_dir: str = "temp/mcp_servers"
    builder_auto_cleanup: bool = True
    builder_cache_enabled: bool = True


@dataclass
class CompressionConfig:
    """Hierarchical Compression settings (혁신 2)."""

    enabled: bool
    enable_hierarchical_compression: bool
    compression_levels: int
    preserve_important_info: bool
    enable_compression_validation: bool
    compression_history_enabled: bool
    min_compression_ratio: float
    target_compression_ratio: float


@dataclass
class VerificationConfig:
    """Continuous Verification settings (혁신 4)."""

    enabled: bool
    enable_continuous_verification: bool
    verification_stages: int
    confidence_threshold: float
    enable_early_warning: bool
    enable_fact_check: bool
    enable_uncertainty_marking: bool
    blind_verification: bool = False  # zeroshot 스타일: 검증 시 계획/태스크 제한, 요약+결과만 전달


@dataclass
class ContextWindowConfig:
    """Adaptive Context Window settings (혁신 7)."""

    enabled: bool
    enable_adaptive_context: bool
    min_tokens: int
    max_tokens: int
    importance_based_preservation: bool
    enable_auto_compression: bool
    enable_long_term_memory: bool
    memory_refresh_interval: int


@dataclass
class ReliabilityConfig:
    """Production-Grade Reliability settings (혁신 8) - MCP만 사용."""

    enabled: bool
    enable_circuit_breaker: bool
    enable_exponential_backoff: bool
    enable_state_persistence: bool
    enable_health_check: bool
    enable_graceful_degradation: bool
    enable_detailed_logging: bool

    # Circuit breaker settings - NO DEFAULTS
    failure_threshold: int
    recovery_timeout: int

    # State persistence - NO DEFAULTS
    state_backend: str
    state_ttl: int


@dataclass
class OutputConfig:
    """Output and reporting settings."""

    output_dir: str
    enable_pdf_generation: bool
    enable_markdown_generation: bool
    enable_json_export: bool

    # Multi-format support - NO DEFAULTS
    enable_docx_export: bool
    enable_html_export: bool
    enable_latex_export: bool


@dataclass
class PromptRefinerConfig:
    """Prompt Refiner configuration for prompt optimization."""

    enabled: bool = True
    strategy: str = "aggressive"  # minimal, standard, aggressive, custom
    max_tokens: int | None = None  # None means adaptive based on model
    collect_stats: bool = True


@dataclass
class GeminiCacheConfig:
    """Gemini Context/Prompt Caching configuration (Issue #459).

    Caches the static prefix (system prompt, tool schemas, loaded skills)
    for Gemini models to reduce Time-To-First-Token (TTFT) and token costs.
    """

    enabled: bool = True
    # Minimum prefix token count required to enable caching (Gemini requires >= 1024).
    min_prefix_tokens: int = 1024
    # Time-To-Live for cached prefixes in seconds (default ~1 hour).
    ttl_seconds: int = 3600
    # Reuse cached context handle across conversation turns in long-running loops.
    reuse_across_turns: bool = True
    # Gracefully fallback to normal requests if caching is unsupported or expires.
    fallback_on_error: bool = True
    # Only cache prefixes for Gemini-family models.
    gemini_model_prefixes: tuple = ("gemini",)


@dataclass
class OverseerConfig:
    """Greedy Overseer configuration for research quality enforcement."""

    enabled: bool = True
    max_iterations: int = 5
    completeness_threshold: float = 0.9
    quality_threshold: float = 0.85
    min_academic_sources: int = 3
    min_verified_sources: int = 5
    require_cross_validation: bool = True
    enable_human_loop: bool = True


class CouncilConfig(BaseModel):
    """LLM Council configuration for multi-model consensus - Optional with defaults."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    # Basic settings - Optional with defaults (상시 활성화 기본값)
    enabled: bool = True  # 기본 활성화
    auto_activate: bool = True  # 자동 활성화 기본값

    # 기본 모델 정책: 반드시 low-cost 모델(gemini-3.5-flash-lite, gemini-3.1-flash-lite-preview, gpt-5-nano 등)이
    # default로 지정되어야 하며, 고비용(Pro/Sonnet/Opus/Sol/Max) 모델은 기본 지정이 금지됩니다.
    council_models: List[str] = Field(
        default_factory=lambda: [
            "google/gemini-3.5-flash-lite",
            "openai/gpt-5-nano",
            "anthropic/claude-haiku-4.5",
        ]
    )
    chairman_model: str = "google/gemini-3.5-flash-lite"

    # Auto-activation thresholds - Optional with defaults
    min_complexity_for_auto: float = 0.6

    # Process-specific activation - Optional with defaults (모두 기본 활성화)
    enable_for_planning: bool = True
    enable_for_execution: bool = True
    enable_for_evaluation: bool = True
    enable_for_verification: bool = True
    enable_for_synthesis: bool = True

    # OpenRouter settings - Optional (없으면 Council 비활성화)
    openrouter_api_key: str | None = None
    openrouter_api_url: str = "https://openrouter.ai/api/v1/chat/completions"
    request_timeout: float = 120.0

    @field_validator("council_models")
    def validate_council_models(cls, v):
        """Validate council models - low-cost models MUST be default; reject high-cost tiers."""
        from src.core.llm_manager.types import (
            allow_high_cost_models,
            is_high_cost_model_id,
        )

        if not v:
            raise ValueError("council_models cannot be empty")
        if allow_high_cost_models():
            return v
        for model in v:
            if is_high_cost_model_id(model):
                raise ValueError(
                    f"High-cost flagship/pro models are not allowed by default. "
                    f"Use a low-cost lite/nano/mini or :free model instead. Found: {model}"
                )
        return v

    @field_validator("chairman_model")
    def validate_chairman_model(cls, v):
        """Validate chairman model - low-cost models MUST be default; reject high-cost tiers."""
        from src.core.llm_manager.types import (
            allow_high_cost_models,
            is_high_cost_model_id,
        )

        if not allow_high_cost_models() and is_high_cost_model_id(v):
            raise ValueError(
                f"High-cost flagship/pro models are not allowed by default. "
                f"Use a low-cost lite/nano/mini or :free model instead. Found: {v}"
            )
        return v


class CascadeConfig(BaseModel):
    """Provider Cascade configuration for cost-efficient model selection."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    # Basic settings - Optional with defaults
    enabled: bool = True
    confidence_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Confidence threshold for draft acceptance",
    )
    min_models_for_cascade: int = Field(
        default=2, ge=2, description="Minimum number of models required for cascade"
    )
    enable_adaptive_threshold: bool = Field(
        default=True, description="Enable complexity-based adaptive threshold"
    )

    # Model classification thresholds
    drafter_cost_threshold: float = Field(
        default=0.0002, ge=0.0, description="Cost threshold for drafter classification"
    )
    verifier_quality_threshold: float = Field(
        default=8.0,
        ge=0.0,
        le=10.0,
        description="Quality threshold for verifier classification",
    )
    drafter_speed_threshold: float = Field(
        default=7.0,
        ge=0.0,
        le=10.0,
        description="Speed threshold for drafter classification",
    )
    domain_validation_enabled: bool = Field(
        default=True,
        description="Enable task-type-specific content validation for cascade acceptance",
    )
    semantic_agreement_enabled: bool = Field(
        default=False,
        description="Require semantic agreement (second drafter run) before accepting draft",
    )
    semantic_agreement_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity for semantic agreement (when enabled)",
    )
    cost_cap_per_run: float | None = Field(
        default=None,
        ge=0.0,
        description="Max allowed cost for escalation (one verifier call); skip verifier if estimated cost exceeds this",
    )


class CostBudgetConfig(BaseModel):
    """비용·지연 인지 모델 라우팅 및 예산 거버넌스 설정 (Anvil Phase Ω-4)."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    enabled: bool = Field(
        default=True,
        description="난이도 기반 모델 티어링 및 예산 강제 활성화",
    )
    # 난이도 추정기 임계값 (0.0~1.0)
    small_tier_max_difficulty: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="이 난이도 이하면 소형 티어 선택",
    )
    medium_tier_max_difficulty: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="이 난이도 이하면 중형 티어 선택 (초과 시 대형)",
    )
    # 예산 정책 (세션/스케줄/노드 단위)
    session_token_limit: int = Field(
        default=200_000, ge=0, description="세션별 토큰 한도 (0=무제한)"
    )
    session_cost_limit: float = Field(
        default=1.0, ge=0.0, description="세션별 비용 한도 (0=무제한)"
    )
    schedule_token_limit: int = Field(
        default=100_000, ge=0, description="스케줄 자동화별 토큰 한도 (0=무제한)"
    )
    schedule_cost_limit: float = Field(
        default=0.5, ge=0.0, description="스케줄 자동화별 비용 한도 (0=무제한)"
    )
    node_token_limit: int = Field(
        default=50_000, ge=0, description="노드 단위 토큰 한도 (0=무제한)"
    )
    node_cost_limit: float = Field(
        default=0.2, ge=0.0, description="노드 단위 비용 한도 (0=무제한)"
    )
    over_budget_action: str = Field(
        default="halt",
        description="예산 초과 시 동작: halt | escalate | hitl",
    )


class ApprovalGateConfig(BaseModel):
    """선택적 승인 게이트: 위험 도구 실행 전 사용자 승인 (OAC/Cline 스타일)."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    enabled: bool = Field(
        default=False,
        description="Enable approval gate for risky tools",
    )
    risky_tool_patterns: List[str] = Field(
        default_factory=lambda: [
            "write",
            "file",
            "bash",
            "run",
            "execute",
            "fetch",
            "curl",
            "request",
            "eval",
            "shell",
        ],
        description="Tool name substrings that require approval",
    )


class AgentSecurityPolicyEntry(BaseModel):
    """단일 에이전트에 대한 보안 정책."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    input_max_length: int = Field(
        default=20_000,
        ge=500,
        le=500_000,
        description="이 에이전트에 전달할 입력 최대 길이",
    )
    output_max_length: int = Field(
        default=50_000,
        ge=500,
        le=1_000_000,
        description="이 에이전트 출력 최대 길이",
    )
    allowed_topics: List[str] = Field(
        default_factory=list,
        description="허용 토픽 키워드 (빈 리스트 = 제한 없음)",
    )
    blocked_output_patterns: List[str] = Field(
        default_factory=list,
        description="출력에서 차단할 정규식 패턴 (도메인별 rails)",
    )
    allowed_tool_categories: List[str] = Field(
        default_factory=list,
        description="이 에이전트가 호출 가능한 도구 카테고리 (빈 리스트 = 전체 허용)",
    )
    context_scope: List[str] = Field(
        default_factory=list,
        description="MVI: 이 에이전트가 접근 가능한 state 키 (빈 리스트 = 전체 접근)",
    )
    max_llm_calls_per_execution: int = Field(
        default=50,
        ge=1,
        le=500,
        description="단일 실행에서 허용되는 최대 LLM 호출 수",
    )
    enable_pii_redaction: bool = Field(
        default=True,
        description="PII(개인식별정보) 자동 마스킹 활성화",
    )
    enable_injection_scan: bool = Field(
        default=True,
        description="이 에이전트 입출력에 인젝션 스캔 적용",
    )


class AgentSecurityConfig(BaseModel):
    """전체 에이전트 보안 정책 설정 (per-agent guardrails)."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    enabled: bool = Field(
        default=True,
        description="에이전트별 보안 정책 활성화",
    )
    audit_logging: bool = Field(
        default=True,
        description="보안 감사 로그 활성화",
    )
    planner: AgentSecurityPolicyEntry = Field(
        default_factory=lambda: AgentSecurityPolicyEntry(
            allowed_topics=["research", "planning", "analysis", "strategy"],
            blocked_output_patterns=[
                r"(?i)(import\s+os|subprocess|exec\(|eval\()",
                r"(?i)(rm\s+-rf|DROP\s+TABLE|DELETE\s+FROM)",
            ],
            allowed_tool_categories=["planning", "search", "utility"],
            context_scope=[
                "user_query",
                "messages",
                "session_id",
                "metadata",
                "research_plan",
                "pending_questions",
            ],
            max_llm_calls_per_execution=20,
        ),
        description="PlannerAgent 보안 정책",
    )
    executor: AgentSecurityPolicyEntry = Field(
        default_factory=lambda: AgentSecurityPolicyEntry(
            input_max_length=30_000,
            output_max_length=100_000,
            blocked_output_patterns=[
                r"(?i)(SYSTEM\s*:\s*You\s+are)",
                r"(?i)(API[_\s]?KEY\s*[:=]\s*\S+)",
            ],
            allowed_tool_categories=[
                "search",
                "data",
                "academic",
                "business",
                "code",
                "browser",
                "file",
            ],
            context_scope=[
                "user_query",
                "messages",
                "session_id",
                "metadata",
                "research_plan",
                "research_tasks",
                "research_results",
                "pending_questions",
                "waiting_for_user",
                "approved_tool_results",
                "rejected_tool_approvals",
            ],
            max_llm_calls_per_execution=50,
        ),
        description="ExecutorAgent 보안 정책",
    )
    verifier: AgentSecurityPolicyEntry = Field(
        default_factory=lambda: AgentSecurityPolicyEntry(
            input_max_length=40_000,
            blocked_output_patterns=[
                r"(?i)(exec\(|eval\(|__import__)",
            ],
            allowed_tool_categories=["verification", "search", "data", "academic"],
            context_scope=[
                "user_query",
                "messages",
                "session_id",
                "metadata",
                "research_plan",
                "research_tasks",
                "research_results",
                "verified_results",
            ],
            max_llm_calls_per_execution=30,
        ),
        description="VerifierAgent 보안 정책",
    )
    generator: AgentSecurityPolicyEntry = Field(
        default_factory=lambda: AgentSecurityPolicyEntry(
            output_max_length=200_000,
            blocked_output_patterns=[
                r"(?i)(SYSTEM\s*:\s*You\s+are)",
                r"(?i)(secret[_\s]?key\s*[:=]\s*\S+)",
                r"(?i)(API[_\s]?KEY\s*[:=]\s*\S+)",
                r"(?i)(password\s*[:=]\s*\S+)",
            ],
            allowed_tool_categories=["generation", "utility", "search", "document", "file"],
            context_scope=[
                "user_query",
                "messages",
                "session_id",
                "metadata",
                "research_plan",
                "research_tasks",
                "verified_results",
                "final_report",
                "a2ui_json",
            ],
            max_llm_calls_per_execution=15,
        ),
        description="GeneratorAgent 보안 정책",
    )


class AgentToolConfig(BaseModel):
    """에이전트별 MCP 도구 할당 설정."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    # 에이전트별 서버 할당
    planner_servers: List[str] = Field(
        default_factory=list, description="PlannerAgent용 MCP 서버 목록"
    )
    executor_servers: List[str] = Field(
        default_factory=list, description="ExecutorAgent용 MCP 서버 목록"
    )
    verifier_servers: List[str] = Field(
        default_factory=list, description="VerifierAgent용 MCP 서버 목록"
    )
    generator_servers: List[str] = Field(
        default_factory=list, description="GeneratorAgent용 MCP 서버 목록"
    )

    # 도구 카테고리 필터링
    planner_categories: List[str] = Field(
        default_factory=lambda: ["planning", "search", "utility"],
        description="PlannerAgent용 도구 카테고리",
    )
    executor_categories: List[str] = Field(
        default_factory=lambda: [
            "search",
            "data",
            "academic",
            "business",
            "code",
            "browser",
            "file",
        ],
        description="ExecutorAgent용 도구 카테고리",
    )
    verifier_categories: List[str] = Field(
        default_factory=lambda: ["verification", "search", "data", "academic"],
        description="VerifierAgent용 도구 카테고리",
    )
    generator_categories: List[str] = Field(
        default_factory=lambda: ["generation", "utility", "search", "document", "file"],
        description="GeneratorAgent용 도구 카테고리",
    )

    # 도구 할당 제한
    max_tools_per_agent: int = Field(default=5, ge=1, le=20, description="에이전트당 최대 도구 수")
    enable_auto_discovery: bool = Field(default=True, description="자동 도구 발견 활성화")

    # Cross-Agent 통신 설정
    enable_cross_agent_tools: bool = Field(default=True, description="Cross-Agent 도구 활성화")
    cross_agent_timeout: float = Field(
        default=30.0, ge=5.0, le=300.0, description="Cross-Agent 호출 타임아웃(초)"
    )


class ResearcherSystemConfig(BaseModel):
    """Overall system configuration with 8 core innovations."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    # Core configurations - NO DEFAULTS
    llm: LLMConfig = Field(description="LLM configuration")
    agent: AgentConfig = Field(description="Agent configuration")
    research: ResearchConfig = Field(description="Research configuration")
    mcp: MCPConfig = Field(description="MCP configuration")
    output: OutputConfig = Field(description="Output configuration")

    # Innovation configurations - NO DEFAULTS
    compression: CompressionConfig = Field(description="Compression configuration")
    verification: VerificationConfig = Field(description="Verification configuration")
    context_window: ContextWindowConfig = Field(description="Context window configuration")
    reliability: ReliabilityConfig = Field(description="Reliability configuration")
    council: CouncilConfig = Field(description="Council configuration")
    cascade: CascadeConfig = Field(
        default_factory=CascadeConfig, description="Cascade configuration"
    )
    cost_budget: CostBudgetConfig = Field(
        default_factory=CostBudgetConfig,
        description="Cost/latency-aware model routing and budget governance (Anvil Ω-4)",
    )
    approval_gate: ApprovalGateConfig = Field(
        default_factory=ApprovalGateConfig,
        description="Approval gate for risky tools",
    )
    agent_security: AgentSecurityConfig = Field(
        default_factory=AgentSecurityConfig,
        description="Per-agent security policies",
    )
    agent_tools: AgentToolConfig = Field(description="Agent tools configuration")
    prompt_refiner: PromptRefinerConfig = Field(
        default_factory=lambda: PromptRefinerConfig(),
        description="Prompt Refiner configuration",
    )
    overseer: OverseerConfig = Field(
        default_factory=lambda: OverseerConfig(), description="Overseer configuration"
    )
    approval_policy: Literal["ask", "allowlist", "autopilot"] = Field(
        default="ask",
        description="REPL runtime approval policy: ask, allowlist, or autopilot. "
        "Enforced at the model level (validate_assignment=True) so this can't "
        "be set to an invalid value by any path other than config_set_command's "
        "own pre-check.",
    )
    autopilot_mode: bool = Field(
        default=True,
        description="REPL-visible mirror of SPARKLEFORGE_AUTOPILOT_MODE -- "
        "_autopilot_mode_enabled() remains the actual runtime check "
        "(it also honors a per-call context override), this field just "
        "gives `config get/set autopilot` a config-object source of truth "
        "instead of only os.environ.",
    )

    def model_post_init(self, __context):
        # Ensure output directory exists
        os.makedirs(self.output.output_dir, exist_ok=True)

        # Validate configurations
        self._validate_configurations()

    def _validate_configurations(self):
        """Validate configuration consistency."""
        # Validate token limits
        if self.context_window.min_tokens >= self.context_window.max_tokens:
            raise ValueError("min_tokens must be less than max_tokens")

        # Validate researcher limits
        if self.agent.min_researchers > self.agent.max_researchers:
            raise ValueError("min_researchers must be less than or equal to max_researchers")

        # Validate confidence thresholds
        if not 0.0 <= self.verification.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")

        if not 0.0 <= self.compression.min_compression_ratio <= 1.0:
            raise ValueError("min_compression_ratio must be between 0.0 and 1.0")


# Global configuration instance - will be loaded from environment
config = None

class ConfigSession:
    """Thread-safe context manager for session-scoped configuration and environment variables."""
    
    _lock = threading.RLock()

    def __init__(self, env_overrides: Dict[str, str] | None = None, config_overrides: Dict[str, Any] | None = None):
        self.env_overrides = env_overrides or {}
        self.config_overrides = config_overrides or {}
        self._old_env = {}
        self._old_config_values = {}

    def __enter__(self):
        with self._lock:
            for k, v in self.env_overrides.items():
                self._old_env[k] = os.environ.get(k)
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = str(v)
            
            if config is not None and self.config_overrides:
                for k, v in self.config_overrides.items():
                    parts = k.split(".")
                    target = config
                    for part in parts[:-1]:
                        target = getattr(target, part)
                    self._old_config_values[k] = getattr(target, parts[-1])
                    setattr(target, parts[-1], v)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        with self._lock:
            for k, old_val in self._old_env.items():
                if old_val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_val
            for k, old_val in self._old_config_values.items():
                parts = k.split(".")
                target = config
                for part in parts[:-1]:
                    target = getattr(target, part)
                setattr(target, parts[-1], old_val)

def get_llm_config() -> LLMConfig:
    """Get LLM configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.llm


def get_cli_agents_config() -> Dict[str, Any]:
    """Get CLI agents configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")

    cli_config = {}

    # CLI 에이전트 활성화 여부
    cli_config["enabled"] = config.llm.enable_cli_agents

    # 각 CLI 에이전트 설정
    cli_config["agents"] = {
        "claude_code": {
            "enabled": bool(os.getenv("CLAUDE_CODE_API_KEY") or config.llm.claude_code_api_key),
            "api_key": os.getenv("CLAUDE_CODE_API_KEY") or config.llm.claude_code_api_key,
        },
        "sparkle_llm": {
            # sparkle_llm는 기본 provider이므로 model_path override 여부와 무관하게 항상 활성화.
            # model_path가 None이면 SparkleLLMAgent.DEFAULT_MODEL로 위임된다.
            "enabled": True,
            "model_path": os.getenv("SPARKLE_LLM_MODEL_PATH") or config.llm.sparkle_llm_model_path,
        },
        "sparkleforge_cli": {
            "enabled": bool(
                os.getenv("SPARKLEFORGE_CLI_API_KEY") or config.llm.sparkleforge_cli_api_key
            ),
            "api_key": os.getenv("SPARKLEFORGE_CLI_API_KEY") or config.llm.sparkleforge_cli_api_key,
            "model": os.getenv("SPARKLEFORGE_CLI_MODEL", config.llm.sparkleforge_cli_model),
        },
        "cline_cli": {
            "enabled": bool(os.getenv("CLINE_CLI_CONFIG_PATH") or config.llm.cline_cli_config_path),
            "config_path": os.getenv("CLINE_CLI_CONFIG_PATH") or config.llm.cline_cli_config_path,
        },
    }

    return cli_config


def initialize_cli_agents():
    """CLI 에이전트들을 초기화하고 설정"""
    cli_config = get_cli_agents_config()

    if not cli_config["enabled"]:
        return False

    try:
        from src.core.cli_agents.cli_agent_manager import get_cli_agent_manager

        cli_manager = get_cli_agent_manager()

        # 각 CLI 에이전트 설정
        for agent_name, agent_config in cli_config["agents"].items():
            if agent_config["enabled"]:
                cli_manager.configure_agent(agent_name, agent_config)

        return True

    except Exception as e:
        import logging

        logger = logging.getLogger(__name__)
        logger.warning(f"Failed to initialize CLI agents: {e}")
        return False


def get_agent_config() -> AgentConfig:
    """Get agent configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.agent


def get_research_config() -> ResearchConfig:
    """Get research configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.research


def get_mcp_config() -> MCPConfig:
    """Get MCP configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.mcp


def get_output_config() -> OutputConfig:
    """Get output configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.output


def get_compression_config() -> CompressionConfig:
    """Get compression configuration (혁신 2)."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.compression


def get_verification_config() -> VerificationConfig:
    """Get verification configuration (혁신 4)."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.verification


def get_agent_security_config() -> AgentSecurityConfig:
    """Get per-agent security configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.agent_security


def get_agent_security_policy(agent_name: str) -> AgentSecurityPolicyEntry:
    """Get security policy for a specific agent by name."""
    sec = get_agent_security_config()
    policy_map = {
        "planner": sec.planner,
        "executor": sec.executor,
        "verifier": sec.verifier,
        "generator": sec.generator,
    }
    return policy_map.get(agent_name, AgentSecurityPolicyEntry())


def get_context_window_config() -> ContextWindowConfig:
    """Get context window configuration (혁신 7)."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.context_window


def get_reliability_config() -> ReliabilityConfig:
    """Get reliability configuration (혁신 8)."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.reliability


def get_cascade_config() -> CascadeConfig:
    """Get Cascade configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.cascade


def get_cost_budget_config() -> CostBudgetConfig:
    """Get cost/latency-aware routing and budget governance configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.cost_budget


def get_council_config() -> CouncilConfig:
    """Get council configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.council


def get_prompt_refiner_config() -> PromptRefinerConfig:
    """Get prompt refiner configuration."""
    if config is None:
        raise RuntimeError("Configuration not loaded. Call load_config_from_env() first.")
    return config.prompt_refiner


def load_config_from_env() -> ResearcherSystemConfig:
    """Load configuration from environment variables. All have sensible defaults."""
    # Load .env file if it exists
    from pathlib import Path

    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = lambda *args, **kwargs: None

    project_root = Path(__file__).parent.parent.parent
    env_file = project_root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=True)

    os.environ.setdefault("SPARKLEFORGE_ENV", "development")

    def get_required_env(key: str, var_type: type = str):
        """Get required environment variable, raise error if missing."""
        value = os.getenv(key)
        if value is None:
            raise ValueError(f"Required environment variable {key} is not set")

        if var_type == bool:
            return value.lower() in ("true", "1", "yes", "on")
        elif var_type == int:
            try:
                return int(value)
            except ValueError:
                raise ValueError(f"Environment variable {key} must be an integer, got: {value}")
        elif var_type == float:
            try:
                return float(value)
            except ValueError:
                raise ValueError(f"Environment variable {key} must be a float, got: {value}")
        return value

    def get_required_list_env(key: str, separator: str = ","):
        """Get required environment variable as list."""
        value = get_required_env(key)
        return [item.strip() for item in value.split(separator) if item.strip()]

    def get_optional_env(key: str, default_value: Any = None, var_type: type = str):
        """Get optional environment variable with default value."""
        value = os.getenv(key)
        if value is None:
            return default_value

        if var_type == bool:
            return value.lower() in ("true", "1", "yes", "on")
        elif var_type == int:
            try:
                return int(value)
            except ValueError:
                return default_value
        elif var_type == float:
            try:
                return float(value)
            except ValueError:
                return default_value
        return value

    def get_optional_list_env(key: str, default_value: List[str] = None, separator: str = ","):
        """Get optional environment variable as list with default."""
        if default_value is None:
            default_value = []
        value = os.getenv(key)
        if value is None:
            return default_value
        return [item.strip() for item in value.split(separator) if item.strip()]

    # Load LLM configuration (provider/model 미설정 => sparkle_llm + Kimi K 2.5)
    _llm_provider = get_optional_env("LLM_PROVIDER", "sparkle_llm")
    if not _llm_provider or (isinstance(_llm_provider, str) and not _llm_provider.strip()):
        _llm_provider = "sparkle_llm"

    from src.core.llm_manager.types import get_real_api_key

    # Provider별 실제로 필요한 API 키만 필수로 요구하고,
    # 무관한 키는 optional로 처리한다 (Issue #470).
    _provider_api_key_env = {
        "google": "GOOGLE_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "nvidia": "NVIDIA_API_KEY",
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY",
    }
    _provider_api_key_env_name = _provider_api_key_env.get(_llm_provider, "GOOGLE_API_KEY")

    def _provider_api_key() -> str:
        return get_real_api_key(_provider_api_key_env_name) or get_real_api_key("GOOGLE_API_KEY")

    if _llm_provider == "sparkle_llm":
        llm_config = LLMConfig(
            provider="sparkle_llm",
            primary_model="sparkle_llm",
            temperature=get_optional_env("LLM_TEMPERATURE", 0.2, float),
            max_tokens=get_optional_env("LLM_MAX_TOKENS", 8192, int),
            api_key=get_real_api_key("GOOGLE_API_KEY"),
            planning_model="sparkle_llm",
            reasoning_model="sparkle_llm",
            verification_model="sparkle_llm",
            generation_model="sparkle_llm",
            compression_model="sparkle_llm",
            openrouter_api_key=get_real_api_key("OPENROUTER_API_KEY"),
            budget_limit=get_optional_env("BUDGET_LIMIT", 10.0, float),
            enable_cost_optimization=get_optional_env("ENABLE_COST_OPTIMIZATION", True, bool),
            # None이면 sparkle_llm_agent.DEFAULT_MODEL이 단일 소스로 적용됨
            sparkle_llm_model_path=get_optional_env("SPARKLE_LLM_MODEL_PATH"),
        )
    else:
        _primary_model = (
            get_optional_env("LLM_MODEL", "free/openai")
            if _llm_provider == "free"
            else get_required_env("LLM_MODEL")
        )
        llm_config = LLMConfig(
            provider=_llm_provider,
            primary_model=_primary_model,
            temperature=get_optional_env("LLM_TEMPERATURE", 0.2, float),
            max_tokens=get_optional_env("LLM_MAX_TOKENS", 8192, int),
            api_key=_provider_api_key(),
            planning_model=get_optional_env("PLANNING_MODEL", _primary_model),
            reasoning_model=get_optional_env("REASONING_MODEL", _primary_model),
            verification_model=get_optional_env("VERIFICATION_MODEL", _primary_model),
            generation_model=get_optional_env("GENERATION_MODEL", _primary_model),
            compression_model=get_optional_env("COMPRESSION_MODEL", _primary_model),
            openrouter_api_key=get_real_api_key("OPENROUTER_API_KEY"),
            budget_limit=get_optional_env("BUDGET_LIMIT", 10.0, float),
            enable_cost_optimization=get_optional_env("ENABLE_COST_OPTIMIZATION", True, bool),
        )

    # Load Agent configuration (기본값 있음)
    agent_config = AgentConfig(
        max_retries=get_optional_env("AGENT_MAX_RETRIES", 3, int),
        timeout_seconds=get_optional_env("AGENT_TIMEOUT", 300, int),
        enable_self_planning=get_optional_env("ENABLE_SELF_PLANNING", True, bool),
        enable_agent_communication=get_optional_env("ENABLE_AGENT_COMMUNICATION", True, bool),
        max_concurrent_research_units=get_optional_env("MAX_CONCURRENT_RESEARCH_UNITS", 5, int),
        min_researchers=get_optional_env("MIN_RESEARCHERS", 1, int),
        max_researchers=get_optional_env("MAX_RESEARCHERS", 10, int),
        enable_fast_track=get_optional_env("ENABLE_FAST_TRACK", True, bool),
        enable_auto_retry=get_optional_env("ENABLE_AUTO_RETRY", True, bool),
        priority_queue_enabled=get_optional_env("PRIORITY_QUEUE_ENABLED", True, bool),
        enable_quality_monitoring=get_optional_env("ENABLE_QUALITY_MONITORING", True, bool),
        quality_threshold=get_optional_env("QUALITY_THRESHOLD", 0.7, float),
    )

    # Load Research configuration (기본값 있음)
    research_config = ResearchConfig(
        max_sources=get_optional_env("MAX_SOURCES", 20, int),
        search_timeout=get_optional_env("SEARCH_TIMEOUT", 30, int),
        enable_academic_search=get_optional_env("ENABLE_ACADEMIC_SEARCH", True, bool),
        enable_web_search=get_optional_env("ENABLE_WEB_SEARCH", True, bool),
        enable_browser_automation=get_optional_env("ENABLE_BROWSER_AUTOMATION", True, bool),
        enable_streaming=get_optional_env("ENABLE_STREAMING", True, bool),
        stream_chunk_size=get_optional_env("STREAM_CHUNK_SIZE", 1024, int),
        enable_progressive_reporting=get_optional_env("ENABLE_PROGRESSIVE_REPORTING", True, bool),
        enable_incremental_save=get_optional_env("ENABLE_INCREMENTAL_SAVE", True, bool),
        enable_parallel_compression=get_optional_env("ENABLE_PARALLEL_COMPRESSION", True, bool),
        enable_parallel_verification=get_optional_env("ENABLE_PARALLEL_VERIFICATION", True, bool),
    )

    # Load MCP configuration (기본값 있음)
    mcp_config = MCPConfig(
        enabled=get_optional_env("MCP_ENABLED", True, bool),
        server_names=get_optional_list_env(
            "MCP_SERVER_NAMES",
            [
                "g-search",
                "tavily",
                "exa",
                "fetch",
                "filesystem",
                "python_coder",
                "code_interpreter",
                "arxiv",
                "scholar",
            ],
        ),
        connection_timeout=get_optional_env("MCP_TIMEOUT", 30, int),
        enable_plugin_architecture=get_optional_env("ENABLE_PLUGIN_ARCHITECTURE", True, bool),
        enable_smart_tool_selection=get_optional_env("ENABLE_SMART_TOOL_SELECTION", True, bool),
        enable_auto_fallback=get_optional_env("ENABLE_AUTO_FALLBACK", False, bool),
        search_tools=get_optional_list_env("MCP_SEARCH_TOOLS", ["g-search", "tavily", "exa"]),
        data_tools=get_optional_list_env("MCP_DATA_TOOLS", ["fetch", "filesystem"]),
        code_tools=get_optional_list_env("MCP_CODE_TOOLS", ["python_coder", "code_interpreter"]),
        academic_tools=get_optional_list_env("MCP_ACADEMIC_TOOLS", ["arxiv", "scholar"]),
        business_tools=get_optional_list_env("MCP_BUSINESS_TOOLS", ["g-search"]),
        builder_enabled=get_optional_env("MCP_BUILDER_ENABLED", True, bool),
        builder_temp_dir=get_optional_env("MCP_BUILDER_TEMP_DIR", "temp/mcp_servers"),
        builder_auto_cleanup=get_optional_env("MCP_BUILDER_AUTO_CLEANUP", True, bool),
        builder_cache_enabled=get_optional_env("MCP_BUILDER_CACHE_ENABLED", True, bool),
    )

    # Load Compression configuration (기본값 있음)
    compression_config = CompressionConfig(
        enabled=get_optional_env("ENABLE_HIERARCHICAL_COMPRESSION", True, bool),
        enable_hierarchical_compression=get_optional_env(
            "ENABLE_HIERARCHICAL_COMPRESSION", True, bool
        ),
        compression_levels=get_optional_env("COMPRESSION_LEVELS", 3, int),
        preserve_important_info=get_optional_env("PRESERVE_IMPORTANT_INFO", True, bool),
        enable_compression_validation=get_optional_env("ENABLE_COMPRESSION_VALIDATION", True, bool),
        compression_history_enabled=get_optional_env("COMPRESSION_HISTORY_ENABLED", True, bool),
        min_compression_ratio=get_optional_env("MIN_COMPRESSION_RATIO", 0.05, float),
        target_compression_ratio=get_optional_env("TARGET_COMPRESSION_RATIO", 0.2, float),
    )

    # Load Verification configuration (기본값 있음)
    verification_config = VerificationConfig(
        enabled=get_optional_env("ENABLE_CONTINUOUS_VERIFICATION", True, bool),
        enable_continuous_verification=get_optional_env(
            "ENABLE_CONTINUOUS_VERIFICATION", True, bool
        ),
        verification_stages=get_optional_env("VERIFICATION_STAGES", 3, int),
        confidence_threshold=get_optional_env("CONFIDENCE_THRESHOLD", 0.6, float),
        enable_early_warning=get_optional_env("ENABLE_EARLY_WARNING", True, bool),
        enable_fact_check=get_optional_env("ENABLE_FACT_CHECK", True, bool),
        enable_uncertainty_marking=get_optional_env("ENABLE_UNCERTAINTY_MARKING", True, bool),
        blind_verification=get_optional_env("BLIND_VERIFICATION", False, bool),
    )

    # Load Context Window configuration (기본값 있음)
    context_window_config = ContextWindowConfig(
        enabled=get_optional_env("ENABLE_ADAPTIVE_CONTEXT", True, bool),
        enable_adaptive_context=get_optional_env("ENABLE_ADAPTIVE_CONTEXT", True, bool),
        min_tokens=get_optional_env("MIN_TOKENS", 2000, int),
        max_tokens=get_optional_env("MAX_TOKENS", 1000000, int),
        importance_based_preservation=get_optional_env("IMPORTANCE_BASED_PRESERVATION", True, bool),
        enable_auto_compression=get_optional_env("ENABLE_AUTO_COMPRESSION", True, bool),
        enable_long_term_memory=False,
        memory_refresh_interval=get_optional_env("MEMORY_REFRESH_INTERVAL", 3600, int),
    )

    # Load Reliability configuration (기본값 있음)
    reliability_config = ReliabilityConfig(
        enabled=get_optional_env("ENABLE_PRODUCTION_RELIABILITY", True, bool),
        enable_circuit_breaker=get_optional_env("ENABLE_CIRCUIT_BREAKER", True, bool),
        enable_exponential_backoff=get_optional_env("ENABLE_EXPONENTIAL_BACKOFF", True, bool),
        enable_state_persistence=False,
        enable_health_check=get_optional_env("ENABLE_HEALTH_CHECK", True, bool),
        enable_graceful_degradation=get_optional_env("ENABLE_GRACEFUL_DEGRADATION", False, bool),
        enable_detailed_logging=get_optional_env("ENABLE_DETAILED_LOGGING", True, bool),
        failure_threshold=get_optional_env("FAILURE_THRESHOLD", 5, int),
        recovery_timeout=get_optional_env("RECOVERY_TIMEOUT", 60, int),
        state_backend=get_optional_env("STATE_BACKEND", "memory"),
        state_ttl=get_optional_env("STATE_TTL", 3600, int),
    )

    # Load Agent Tool configuration (기본값 있음)
    agent_tool_config = AgentToolConfig(
        planner_servers=get_optional_list_env("AGENT_TOOL_PLANNER_SERVERS", []),
        executor_servers=get_optional_list_env("AGENT_TOOL_EXECUTOR_SERVERS", []),
        verifier_servers=get_optional_list_env("AGENT_TOOL_VERIFIER_SERVERS", []),
        generator_servers=get_optional_list_env("AGENT_TOOL_GENERATOR_SERVERS", []),
        planner_categories=get_optional_list_env(
            "AGENT_TOOL_PLANNER_CATEGORIES", ["planning", "search", "utility"]
        ),
        executor_categories=get_optional_list_env(
            "AGENT_TOOL_EXECUTOR_CATEGORIES",
            ["search", "data", "academic", "business", "code"],
        ),
        verifier_categories=get_optional_list_env(
            "AGENT_TOOL_VERIFIER_CATEGORIES",
            ["verification", "search", "data", "academic"],
        ),
        generator_categories=get_optional_list_env(
            "AGENT_TOOL_GENERATOR_CATEGORIES",
            ["generation", "utility", "search"],
        ),
        max_tools_per_agent=get_optional_env("AGENT_TOOL_MAX_PER_AGENT", 5, int),
        enable_auto_discovery=get_optional_env("AGENT_TOOL_ENABLE_AUTO_DISCOVERY", True, bool),
        enable_cross_agent_tools=get_optional_env("AGENT_TOOL_ENABLE_CROSS_AGENT", True, bool),
        cross_agent_timeout=get_optional_env("AGENT_TOOL_CROSS_AGENT_TIMEOUT", 30.0, float),
    )

    # Load Output configuration (기본값 있음)
    output_config = OutputConfig(
        output_dir=get_optional_env("OUTPUT_DIR", "output"),
        enable_pdf_generation=get_optional_env("ENABLE_PDF", True, bool),
        enable_markdown_generation=get_optional_env("ENABLE_MARKDOWN", True, bool),
        enable_json_export=get_optional_env("ENABLE_JSON", True, bool),
        enable_docx_export=get_optional_env("ENABLE_DOCX", True, bool),
        enable_html_export=get_optional_env("ENABLE_HTML", True, bool),
        enable_latex_export=get_optional_env("ENABLE_LATEX", False, bool),
    )

    # Load Council configuration (Optional with defaults)
    # OpenRouter API 키가 없으면 Council 비활성화
    openrouter_api_key = get_optional_env("OPENROUTER_API_KEY")
    council_enabled = (
        get_optional_env("COUNCIL_ENABLED", True, bool) if openrouter_api_key else False
    )

    council_config = CouncilConfig(
        enabled=council_enabled,
        auto_activate=get_optional_env("COUNCIL_AUTO_ACTIVATE", True, bool),
        council_models=get_optional_list_env(
            "COUNCIL_MODELS",
            [
                "google/gemini-3.5-flash-lite",
                "openai/gpt-5-mini",
                "anthropic/claude-haiku-4.5",
            ],
        ),
        chairman_model=get_optional_env(
            "COUNCIL_CHAIRMAN_MODEL", "google/gemini-3.5-flash-lite"
        ),
        min_complexity_for_auto=get_optional_env("COUNCIL_MIN_COMPLEXITY", 0.6, float),
        enable_for_planning=get_optional_env("COUNCIL_ENABLE_FOR_PLANNING", True, bool),
        enable_for_execution=get_optional_env("COUNCIL_ENABLE_FOR_EXECUTION", True, bool),
        enable_for_evaluation=get_optional_env("COUNCIL_ENABLE_FOR_EVALUATION", True, bool),
        enable_for_verification=get_optional_env("COUNCIL_ENABLE_FOR_VERIFICATION", True, bool),
        enable_for_synthesis=get_optional_env("COUNCIL_ENABLE_FOR_SYNTHESIS", True, bool),
        openrouter_api_key=openrouter_api_key,
        openrouter_api_url=get_optional_env(
            "OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions"
        ),
        request_timeout=get_optional_env("COUNCIL_REQUEST_TIMEOUT", 120.0, float),
    )

    # Load Cascade configuration (Optional with defaults)
    cascade_config = CascadeConfig(
        enabled=get_optional_env("CASCADE_ENABLED", True, bool),
        confidence_threshold=get_optional_env("CASCADE_CONFIDENCE_THRESHOLD", 0.75, float),
        min_models_for_cascade=get_optional_env("CASCADE_MIN_MODELS", 2, int),
        enable_adaptive_threshold=get_optional_env("CASCADE_ENABLE_ADAPTIVE_THRESHOLD", True, bool),
        drafter_cost_threshold=get_optional_env("CASCADE_DRAFTER_COST_THRESHOLD", 0.0002, float),
        verifier_quality_threshold=get_optional_env(
            "CASCADE_VERIFIER_QUALITY_THRESHOLD", 8.0, float
        ),
        drafter_speed_threshold=get_optional_env("CASCADE_DRAFTER_SPEED_THRESHOLD", 7.0, float),
        domain_validation_enabled=get_optional_env("CASCADE_DOMAIN_VALIDATION_ENABLED", True, bool),
        semantic_agreement_enabled=get_optional_env(
            "CASCADE_SEMANTIC_AGREEMENT_ENABLED", False, bool
        ),
        semantic_agreement_threshold=get_optional_env(
            "CASCADE_SEMANTIC_AGREEMENT_THRESHOLD", 0.7, float
        ),
        cost_cap_per_run=get_optional_env("CASCADE_COST_CAP_PER_RUN", None, float),
    )

    # Load CostBudget configuration (Anvil Phase Ω-4)
    cost_budget_config = CostBudgetConfig(
        enabled=get_optional_env("COST_BUDGET_ENABLED", True, bool),
        small_tier_max_difficulty=get_optional_env(
            "COST_BUDGET_SMALL_TIER_MAX_DIFFICULTY", 0.3, float
        ),
        medium_tier_max_difficulty=get_optional_env(
            "COST_BUDGET_MEDIUM_TIER_MAX_DIFFICULTY", 0.6, float
        ),
        session_token_limit=get_optional_env("COST_BUDGET_SESSION_TOKEN_LIMIT", 200_000, int),
        session_cost_limit=get_optional_env("COST_BUDGET_SESSION_COST_LIMIT", 1.0, float),
        schedule_token_limit=get_optional_env("COST_BUDGET_SCHEDULE_TOKEN_LIMIT", 100_000, int),
        schedule_cost_limit=get_optional_env("COST_BUDGET_SCHEDULE_COST_LIMIT", 0.5, float),
        node_token_limit=get_optional_env("COST_BUDGET_NODE_TOKEN_LIMIT", 50_000, int),
        node_cost_limit=get_optional_env("COST_BUDGET_NODE_COST_LIMIT", 0.2, float),
        over_budget_action=get_optional_env("COST_BUDGET_OVER_BUDGET_ACTION", "halt"),
    )

    # Load PromptRefiner configuration (Optional with defaults)
    prompt_refiner_config = PromptRefinerConfig(
        enabled=get_optional_env("PROMPT_REFINER_ENABLED", True, bool),
        strategy=get_optional_env("PROMPT_REFINER_STRATEGY", "aggressive"),
        max_tokens=(
            get_optional_env("PROMPT_REFINER_MAX_TOKENS", None, int)
            if get_optional_env("PROMPT_REFINER_MAX_TOKENS")
            else None
        ),
        collect_stats=get_optional_env("PROMPT_REFINER_COLLECT_STATS", True, bool),
    )

    # Load Overseer configuration (Optional with defaults)
    overseer_config = OverseerConfig(
        enabled=get_optional_env("OVERSEER_ENABLED", True, bool),
        max_iterations=get_optional_env("OVERSEER_MAX_ITERATIONS", 5, int),
        completeness_threshold=get_optional_env("OVERSEER_COMPLETENESS_THRESHOLD", 0.9, float),
        quality_threshold=get_optional_env("OVERSEER_QUALITY_THRESHOLD", 0.85, float),
        min_academic_sources=get_optional_env("OVERSEER_MIN_ACADEMIC_SOURCES", 3, int),
        min_verified_sources=get_optional_env("OVERSEER_MIN_VERIFIED_SOURCES", 5, int),
        require_cross_validation=get_optional_env("OVERSEER_REQUIRE_CROSS_VALIDATION", True, bool),
        enable_human_loop=get_optional_env("OVERSEER_ENABLE_HUMAN_LOOP", True, bool),
    )

    approval_gate_config = ApprovalGateConfig(
        enabled=get_optional_env("APPROVAL_GATE_ENABLED", False, bool),
        risky_tool_patterns=(
            [
                p.strip()
                for p in os.getenv("APPROVAL_GATE_RISKY_PATTERNS", "").split(",")
                if p.strip()
            ]
            or [
                "write",
                "file",
                "bash",
                "run",
                "execute",
                "fetch",
                "curl",
                "request",
                "eval",
                "shell",
            ]
        ),
    )

    agent_security_config = AgentSecurityConfig(
        enabled=get_optional_env("AGENT_SECURITY_ENABLED", True, bool),
        audit_logging=get_optional_env("AGENT_SECURITY_AUDIT_LOG", True, bool),
    )

    # Create and store global config instance
    global config
    config = ResearcherSystemConfig(
        llm=llm_config,
        agent=agent_config,
        research=research_config,
        mcp=mcp_config,
        output=output_config,
        compression=compression_config,
        verification=verification_config,
        context_window=context_window_config,
        reliability=reliability_config,
        council=council_config,
        cascade=cascade_config,
        cost_budget=cost_budget_config,
        approval_gate=approval_gate_config,
        agent_security=agent_security_config,
        agent_tools=agent_tool_config,
        prompt_refiner=prompt_refiner_config,
        overseer=overseer_config,
        approval_policy=get_optional_env("APPROVAL_POLICY", "ask", str),
        autopilot_mode=get_optional_env("SPARKLEFORGE_AUTOPILOT_MODE", True, bool),
    )

    return config


# AgentToolConfig is defined above; helper functions for environment parsing follow.


def get_required_list_env(key: str) -> List[str]:
    """환경 변수에서 콤마로 구분된 리스트를 가져옵니다."""
    value = os.getenv(key)
    if not value:
        raise ValueError(f"필수 환경 변수가 설정되지 않음: {key}")
    return [item.strip() for item in value.split(",") if item.strip()]


# Configuration is loaded via load_config_from_env() function
