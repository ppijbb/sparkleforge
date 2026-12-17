import logging

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph

from src.core.langgraph_checkpointer import build_sqlite_checkpointer
from src.core.orchestrator.analysis import AnalysisNode
from src.core.orchestrator.compression import CompressionNode
from src.core.orchestrator.execution import ExecutionNode
from src.core.orchestrator.planning import PlanningNode
from src.core.orchestrator.state import ResearchState
from src.core.orchestrator.synthesis import SynthesisNode
from src.core.orchestrator.verification import VerificationNode

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_DB_PATH = "data/orchestrator_checkpoints.db"


def route_after_verify_plan(state: ResearchState) -> str:
    """Edge label for verify_plan — "aborted"/"approved"/"planning_agent" are
    this edge's own routing labels, independent of the descriptive value
    verify_plan wrote to state["current_step"] (see
    verification.py:_run_human_plan_checkpoint for why should_continue,
    not current_step, is the abort signal).
    """
    if not state.get("should_continue", True):
        return "aborted"
    if state.get("plan_approved", False):
        return "approved"
    return "planning_agent"


async def run_slm_dag_pipeline(state: ResearchState) -> ResearchState:
    """Deterministic 4-stage SLM DAG micro-harness pipeline for flash-lite / small models:
    AST_LOCALIZE -> REPRODUCE_TEST -> SURGICAL_PATCH -> HARD_VERIFY.
    Enforces strict turn counts (<= 8 LLM calls) and search-replace edit grammar.
    """
    import os
    import subprocess
    from src.core.llm_manager import get_llm_orchestrator, TaskType

    logger.info("[SLM_DAG] Starting deterministic 4-stage micro-harness pipeline")
    orchestrator = get_llm_orchestrator()
    query = state.get("user_query") or state.get("workflow", {}).get("user_query", "")
    
    stages = ["AST_LOCALIZE", "REPRODUCE_TEST", "SURGICAL_PATCH", "HARD_VERIFY"]
    state["slm_dag_history"] = []
    total_llm_calls = 0

    stage_context = f"User Request / Issue: {query}\n"

    for stage in stages:
        if total_llm_calls >= 8:
            logger.warning("[SLM_DAG] Bounded turn limit (8 LLM calls) reached. Terminating pipeline.")
            break

        logger.info(f"[SLM_DAG] Entering stage: {stage}")
        stage_prompt = (
            f"You are executing stage '{stage}' in a deterministic 4-stage coding harness.\n"
            f"Context so far:\n{stage_context}\n\n"
            f"Provide precise output or actions for this stage. If performing edits, use SEARCH/REPLACE blocks."
        )

        try:
            response = await orchestrator.generate(
                prompt=stage_prompt,
                task_type=TaskType.GENERATION,
                max_tokens=1024,
            )
            total_llm_calls += 1
            content = response.get("content", "") if isinstance(response, dict) else str(response)
        except Exception as e:
            logger.error(f"[SLM_DAG] Stage {stage} LLM call failed: {e}")
            content = f"Error in {stage}: {e}"

        state["slm_dag_history"].append({"stage": stage, "output": content})
        stage_context += f"\n--- Stage {stage} Output ---\n{content}\n"

        # Deterministic validation / side-effects per stage
        if stage == "REPRODUCE_TEST":
            # Run pytest or check test runner
            try:
                proc = subprocess.run(["pytest", "-v"], capture_output=True, text=True, timeout=30)
                stage_context += f"\n[Test Run Output]:\n{proc.stdout[-1000:]}\n"
            except Exception as ex:
                logger.debug(f"[SLM_DAG] Test execution skipped or failed: {ex}")

        elif stage == "SURGICAL_PATCH":
            # Parse search-replace blocks and apply to files if present
            import re
            pattern = r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE"
            matches = re.findall(pattern, content, re.DOTALL)
            for search_block, replace_block in matches:
                # Find files or attempt direct patching in workspace
                for root, dirs, files in os.walk("."):
                    for file in files:
                        if file.endswith((".py", ".js", ".md", ".yaml", ".json")):
                            fpath = os.path.join(root, file)
                            try:
                                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                                    text = f.read()
                                if search_block in text:
                                    new_text = text.replace(search_block, replace_block, 1)
                                    with open(fpath, "w", encoding="utf-8") as f:
                                        f.write(new_text)
                                    logger.info(f"[SLM_DAG] Applied patch to {fpath}")
                                    break
                            except Exception:
                                pass

        elif stage == "HARD_VERIFY":
            # Final verification pass
            try:
                proc = subprocess.run(["pytest"], capture_output=True, text=True, timeout=60)
                success = (proc.returncode == 0)
                state["slm_dag_verified"] = success
                logger.info(f"[SLM_DAG] Hard verify test result exit code: {proc.returncode}")
            except Exception as ex:
                logger.warning(f"[SLM_DAG] Hard verify check failed: {ex}")
                state["slm_dag_verified"] = False

    state["final_output"] = stage_context
    state["should_continue"] = False
    return state


def create_slm_dag_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Creates a deterministic 4-stage SLM DAG graph for flash-lite / small models."""
    workflow = StateGraph(ResearchState)

    async def analyze_node(state: ResearchState) -> ResearchState:
        state["current_step"] = "ast_localize"
        return state

    async def reproduce_node(state: ResearchState) -> ResearchState:
        state["current_step"] = "reproduce_test"
        return state

    async def patch_node(state: ResearchState) -> ResearchState:
        state["current_step"] = "surgical_patch"
        return state

    async def verify_node(state: ResearchState) -> ResearchState:
        state["current_step"] = "hard_verify"
        return state

    async def full_pipeline_node(state: ResearchState) -> ResearchState:
        return await run_slm_dag_pipeline(state)

    workflow.add_node("ast_localize", analyze_node)
    workflow.add_node("reproduce_test", reproduce_node)
    workflow.add_node("surgical_patch", patch_node)
    workflow.add_node("hard_verify", verify_node)
    workflow.add_node("slm_dag_runner", full_pipeline_node)

    workflow.set_entry_point("slm_dag_runner")
    workflow.add_edge("slm_dag_runner", END)

    return workflow.compile(
        checkpointer=checkpointer or build_sqlite_checkpointer(DEFAULT_CHECKPOINT_DB_PATH)
    )


def create_orchestrator_graph(
    creativity_agent,
    context_manager,
    streaming_manager,
    hybrid_storage,
    context_loader,
    research_depth,
    llm_config,
    agent_config,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Orchestrator LangGraph 워크플로우 구축."""
    # 노드 초기화
    import os
    model_name = os.environ.get("SPARKLEFORGE_MODEL", os.environ.get("LLM_MODEL", "")).lower()
    if any(kw in model_name for kw in ["flash-lite", "small-oss", "free", "8b", "14b", "32b"]):
        return create_slm_dag_graph(checkpointer)

    analysis = AnalysisNode(creativity_agent, context_manager, streaming_manager, hybrid_storage)
    planning = PlanningNode(
        context_manager, context_loader, research_depth, hybrid_storage, streaming_manager
    )
    execution = ExecutionNode(llm_config, agent_config, research_depth, streaming_manager)
    verification = VerificationNode(agent_config)
    compression = CompressionNode(context_manager)
    synthesis = SynthesisNode(context_manager, creativity_agent, hybrid_storage)

    workflow = StateGraph(ResearchState)

    # 노드 등록
    workflow.add_node("analyze_objectives", analysis.analyze_objectives)
    workflow.add_node("planning_agent", planning.planning_agent)
    workflow.add_node("verify_plan", verification.verify_plan)
    workflow.add_node("overseer_initial_review", verification.overseer_initial_review)
    workflow.add_node("adaptive_supervisor", execution.adaptive_supervisor)
    workflow.add_node("execute_research", execution.execute_research)
    workflow.add_node("hierarchical_compression", compression.hierarchical_compression)
    workflow.add_node("continuous_verification", verification.continuous_verification)
    workflow.add_node("overseer_evaluation", verification.overseer_evaluation)
    workflow.add_node("evaluate_results", synthesis.evaluate_results)
    workflow.add_node("validate_results", synthesis.validate_results)
    workflow.add_node("synthesize_deliverable", synthesis.synthesize_deliverable)

    # 엣지 정의
    workflow.set_entry_point("analyze_objectives")
    workflow.add_edge("analyze_objectives", "planning_agent")

    workflow.add_conditional_edges(
        "planning_agent",
        lambda state: (
            "waiting_for_clarification" if state.get("waiting_for_user", False) else "verify_plan"
        ),
        {
            "waiting_for_clarification": "planning_agent",
            "verify_plan": "verify_plan",
        },
    )

    workflow.add_conditional_edges(
        "verify_plan",
        route_after_verify_plan,
        {
            "approved": "overseer_initial_review",
            "planning_agent": "planning_agent",
            "aborted": END,
        },
    )

    workflow.add_edge("overseer_initial_review", "adaptive_supervisor")
    workflow.add_edge("adaptive_supervisor", "execute_research")

    workflow.add_conditional_edges(
        "execute_research",
        execution.decide_next_step_based_on_context,
        {
            "continue_research": "execute_research",
            "compress": "hierarchical_compression",
            "verify": "continuous_verification",
        },
    )

    workflow.add_edge("hierarchical_compression", "continuous_verification")
    workflow.add_edge("continuous_verification", "overseer_evaluation")

    workflow.add_conditional_edges(
        "overseer_evaluation",
        verification.overseer_decision_router,
        {
            "retry": "execute_research",
            "waiting_for_clarification": "planning_agent",
            "proceed": "evaluate_results",
        },
    )

    workflow.add_edge("evaluate_results", "validate_results")
    workflow.add_edge("validate_results", "synthesize_deliverable")
    workflow.add_edge("synthesize_deliverable", END)

    # Add categorical dual-space mapping node for symmetry optimization
    # (Placeholder for future integration with category-theoretic mapping tool)
    # workflow.add_node("categorical_dual_space_mapping", ...)
    # workflow.add_edge("analyze_objectives", "categorical_dual_space_mapping")
    # workflow.add_edge("categorical_dual_space_mapping", "planning_agent")

    return workflow.compile(
        checkpointer=checkpointer or build_sqlite_checkpointer(DEFAULT_CHECKPOINT_DB_PATH)
    )
