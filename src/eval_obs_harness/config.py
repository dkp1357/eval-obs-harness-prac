"""Runtime settings, sourced from ``HARNESS_*`` env vars or ``.env``."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HARNESS_", env_file=".env", extra="ignore"
    )

    database_url: str = "sqlite+aiosqlite:///./data/harness.db"
    data_dir: Path = Field(default=Path("data"))
    service_name: str = "eval-harness"
    agent_timeout_seconds: float = 120.0
    max_429_retries: int = 5
    retry_base_seconds: float = 0.5
    retry_max_seconds: float = 20.0
    default_agent_endpoint: str = "http://localhost:8001/invoke"
    grafana_url: str = "http://localhost:3000"
    tempo_datasource_uid: str = "tempo"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # LLM judge / demo-agent generation (OpenAI-compatible provider, Groq default).
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"
    judge_model: str | None = None
    llm_timeout_seconds: float = 45.0

    @property
    def otlp_endpoint(self) -> str | None:
        return os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or None

    @property
    def runs_dir(self) -> Path:
        return self.data_dir / "runs"

    @property
    def repo_root(self) -> Path:
        return REPO_ROOT

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.llm_api_key is None:
        settings.llm_api_key = os.environ.get("GROQ_API_KEY")
    settings.ensure_dirs()
    return settings
