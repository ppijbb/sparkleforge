import pytest
from src.core.llm_manager.model_registry import ModelRegistryMixin
from src.core.llm_manager.types import TaskType

def test_create_model_config_token_limit():
    class DummyRegistry(ModelRegistryMixin):
        def _determine_capabilities(self, model_id):
            return [TaskType.GENERATION]
        def _estimate_speed_rating(self, model_id):
            return 8.0
        def _estimate_quality_rating(self, model_id):
            return 8.0

    reg = DummyRegistry()
    model_data = {"id": "test/model:free", "context_length": 16384}
    config = reg._create_model_config(model_data, "test-model-free")
    # max_tokens ceiling raised to 8192 for free models with sufficient context
    assert config.max_tokens == 8192

