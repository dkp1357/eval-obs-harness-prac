"""Profile loading for the demo agent (``config/profiles.yaml``)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Profile(BaseModel):
    domain: str
    tools: list[str] = Field(default_factory=list)
    top_k: int = 4
    rerank: bool = False
    temperature: float = 0.0
    system_prompt: str = ""


class Profiles(BaseModel):
    default_profile: str = "techqa"
    profiles: dict[str, Profile]

    def get(self, name: str | None) -> tuple[str, Profile]:
        key = name or self.default_profile
        if key not in self.profiles:
            raise KeyError(f"unknown profile {key!r}; available: {sorted(self.profiles)}")
        return key, self.profiles[key]


def load_profiles(path: Path) -> Profiles:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Profiles.model_validate(payload)
