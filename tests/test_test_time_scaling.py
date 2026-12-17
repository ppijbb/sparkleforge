import pytest
import asyncio
from src.core.test_time_scaling import BestOfNRunner, RolloutConfig

@pytest.mark.asyncio
async def test_best_of_n_and_pdr_synthesis():
    """Acceptance criteria test:
    Given 3 mock candidates where #1 fails lint, #2 passes test A only, and #3 passes test B only,
    the engine deterministically rejects #1 and synthesizes a passing patch via PDR.
    """
    candidates_outputs = {
        "candidate_1": "invalid syntax lint error",
        "candidate_2": "def test_a(): pass # passes test A",
        "candidate_3": "def test_b(): pass # passes test B",
    }

    def mock_verifier(output: str) -> bool:
        # Passes only if both test_a and test_b concepts/snippets are present and no lint error
        if "lint error" in output:
            return False
        if "test_a" in output and "test_b" in output:
            return True
        return False

    def mock_pdr_synthesizer(results):
        # PDR combines candidate 2 and 3
        return {
            "content": "def test_a(): pass # passes test A\ndef test_b(): pass # passes test B"
        }

    runner = BestOfNRunner(
        num_rollouts=3,
        verifier_fn=mock_verifier,
        pdr_synthesizer=mock_pdr_synthesizer,
    )

    async def generator_fn(idx: int, config: RolloutConfig):
        cid = config.rollout_id
        return {"content": candidates_outputs.get(cid, "")}

    configs = [
        RolloutConfig(rollout_id="candidate_1"),
        RolloutConfig(rollout_id="candidate_2"),
        RolloutConfig(rollout_id="candidate_3"),
    ]

    result = await runner.run_candidates(prompt="Fix issue and pass tests", generator_fn=generator_fn, configs=configs)

    assert result["success"] is True
    assert result["method"] == "parallel_distill_refine"
    assert "test_a" in result["selected_output"]
    assert "test_b" in result["selected_output"]
