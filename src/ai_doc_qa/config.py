import os
from typing import Literal, Self

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    llm_provider: Literal["ollama", "gemini"] = "ollama"
    ollama_base_url: str = Field(default="http://localhost:11434", min_length=1)
    ollama_model: str = ""
    cloud_api_key: str | None = None
    input_cost_per_1m_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    output_cost_per_1m_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    log_db_path: str = Field(default="data/doc_qa.db", min_length=1)

    @model_validator(mode="after")
    def validate_provider_settings(self) -> Self:
        if self.llm_provider == "gemini" and not self.cloud_api_key:
            raise ValueError("Cloud API Key missing for gemini")

        if self.llm_provider == "ollama" and not self.ollama_model:
            raise ValueError("Ollama model missing for Ollama Provider")

        return self


def _get_env(key: str) -> str | None:
    return (os.getenv(key) or "").strip() or None


def load_settings() -> Settings:
    load_dotenv()

    provider = _get_env("LLM_PROVIDER")
    values = {
        "llm_provider": provider.lower() if provider is not None else None,
        "ollama_base_url": _get_env("OLLAMA_BASE_URL"),
        "ollama_model": _get_env("OLLAMA_MODEL"),
        "input_cost_per_1m_usd": _get_env("INPUT_COST_PER_1M_USD"),
        "output_cost_per_1m_usd": _get_env("OUTPUT_COST_PER_1M_USD"),
        "cloud_api_key": _get_env("CLOUD_API_KEY"),
        "log_db_path": _get_env("LOG_DB_PATH"),
    }

    settings = {k: v for k, v in values.items() if v is not None}
    return Settings.model_validate(settings)
