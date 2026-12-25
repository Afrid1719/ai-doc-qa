import pytest
from pydantic import ValidationError

from ai_doc_qa.config import load_settings


def test_valid_ollama_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("LOG_DB_PATH", "")

    settings = load_settings()

    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "qwen3:4b"
    assert settings.log_db_path == "data/doc_qa.db"


def test_missing_gemini_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("CLOUD_API_KEY", "")

    with pytest.raises(ValidationError, match="Cloud API Key missing for gemini"):
        load_settings()


def test_negative_input_cost_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("INPUT_COST_PER_1M_USD", "-1.0")

    with pytest.raises(ValidationError, match="input_cost_per_1m_usd"):
        load_settings()
