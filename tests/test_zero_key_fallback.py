import os
import pytest
from src.core.llm_manager.model_registry import has_real_api_key, has_any_real_api_key
from src.core.llm_manager.entry import MultiModelOrchestrator
from src.core.llm_manager.types import TaskType

def test_placeholder_key_filtering(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")
    monkeypatch.setenv("OPENROUTER_API_KEY", "<your-key>")
    monkeypatch.setenv("OPENAI_API_KEY", "changeme")
    
    assert not has_real_api_key("GOOGLE_API_KEY")
    assert not has_real_api_key("OPENROUTER_API_KEY")
    assert not has_real_api_key("OPENAI_API_KEY")
    assert not has_any_real_api_key()

def test_valid_key_recognition(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-realapikey1234567890")
    assert has_real_api_key("OPENAI_API_KEY")
    assert has_any_real_api_key()

def test_zero_key_orchestrator_initialization(monkeypatch):
    # Clear all real api keys and set placeholders
    for k in ["OPENROUTER_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "NVIDIA_API_KEY", "CEREBRAS_API_KEY"]:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "your_google_api_key_here")

    orchestrator = MultiModelOrchestrator()
    # Should successfully register free fallback model (gemini-flash-lite mapped to pollinations openai endpoint)
    model_name = orchestrator.select_model(TaskType.PLANNING)
    assert model_name in orchestrator.models
    assert orchestrator.models[model_name].provider == "openai"

def test_get_openrouter_fallback_models_clean():
    from src.core.llm_manager.model_registry import ModelRegistryMixin
    class DummyRegistry(ModelRegistryMixin):
        def __init__(self):
            self.models = {}
    reg = DummyRegistry()
    fallbacks = reg.get_openrouter_fallback_models()
    assert "openrouter/free" in fallbacks
