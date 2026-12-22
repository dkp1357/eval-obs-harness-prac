"""Demo-agent configuration from ``DEMO_AGENT_*`` env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from eval_obs_harness.config import REPO_ROOT


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AgentSettings:
    kb_dir: Path = field(default_factory=lambda: Path(os.environ.get("DEMO_AGENT_KB_DIR", "data/kb")))
    fixtures_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DEMO_AGENT_FIXTURES", "data/fixtures/sre/services.yaml")
        )
    )
    profiles_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("DEMO_AGENT_PROFILES", "config/profiles.yaml")
        )
    )
    service_name: str = "demo-agent"
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "llama-3.3-70b-versatile"
    llm_timeout_seconds: float = 45.0
    fake_llm: bool | None = None
    use_dense: bool = True
    use_rerank: bool = False
    dense_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    default_top_k: int = 4

    def __post_init__(self) -> None:
        self.llm_api_key = self.llm_api_key or os.environ.get("GROQ_API_KEY")
        self.llm_base_url = os.environ.get("DEMO_AGENT_LLM_BASE_URL", self.llm_base_url)
        self.llm_model = os.environ.get("DEMO_AGENT_LLM_MODEL", self.llm_model)
        if os.environ.get("DEMO_AGENT_FAKE_LLM") is not None:
            self.fake_llm = _bool("DEMO_AGENT_FAKE_LLM", False)
        elif self.fake_llm is None:
            self.fake_llm = not bool(self.llm_api_key)
        self.fake_llm = bool(self.fake_llm)
        self.use_dense = _bool("DEMO_AGENT_USE_DENSE", self.use_dense)
        self.use_rerank = _bool("DEMO_AGENT_USE_RERANK", self.use_rerank)
        if not self.kb_dir.is_absolute():
            self.kb_dir = REPO_ROOT / self.kb_dir
        if not self.fixtures_path.is_absolute():
            self.fixtures_path = REPO_ROOT / self.fixtures_path
        if not self.profiles_path.is_absolute():
            self.profiles_path = REPO_ROOT / self.profiles_path
