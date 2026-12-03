"""Environment-driven configuration (PLAN.md §8).

Reads provider/model settings and free-tier API keys from environment variables
(loaded from ``.env`` via python-dotenv). Nothing secret lives in source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

_VALID_PROVIDERS = {"groq", "gemini", "ollama"}


def _get(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration."""

    judge_provider: str
    judge_model: str
    judge_temperature: float
    padder_provider: str
    padder_model: str
    max_calls_per_day: int
    groq_api_key: str
    gemini_api_key: str

    def key_for(self, provider: str) -> str:
        """Return the API key for a provider (empty string for local ollama)."""
        provider = provider.lower()
        if provider == "groq":
            return self.groq_api_key
        if provider == "gemini":
            return self.gemini_api_key
        if provider == "ollama":
            return ""
        raise ValueError(f"Unknown provider: {provider!r}")


def get_settings() -> Settings:
    """Build :class:`Settings` from the current environment."""
    settings = Settings(
        judge_provider=_get("JUDGE_PROVIDER", "groq").lower(),
        judge_model=_get("JUDGE_MODEL", "openai/gpt-oss-120b"),
        judge_temperature=float(_get("JUDGE_TEMPERATURE", "0")),
        padder_provider=_get("PADDER_PROVIDER", "gemini").lower(),
        padder_model=_get("PADDER_MODEL", "gemini-3.5-flash-lite"),
        max_calls_per_day=int(_get("MAX_CALLS_PER_DAY", "900")),
        groq_api_key=_get("GROQ_API_KEY"),
        gemini_api_key=_get("GEMINI_API_KEY"),
    )
    if settings.judge_provider not in _VALID_PROVIDERS:
        raise ValueError(
            f"JUDGE_PROVIDER must be one of {sorted(_VALID_PROVIDERS)}, "
            f"got {settings.judge_provider!r}"
        )
    if settings.padder_provider not in _VALID_PROVIDERS:
        raise ValueError(
            f"PADDER_PROVIDER must be one of {sorted(_VALID_PROVIDERS)}, "
            f"got {settings.padder_provider!r}"
        )
    return settings
