"""Phase 2 harness behavior tests (no live API calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from judge_bias import harness
from judge_bias.config import Settings
from judge_bias.harness import (
    JudgeError,
    cache_jsonl_path,
    cache_key,
    cache_path,
    judge_pair,
)
from judge_bias.prompt import PROMPT_VERSION


def _settings() -> Settings:
    return Settings(
        judge_provider="groq",
        judge_model="test-model",
        judge_temperature=0.0,
        padder_provider="gemini",
        padder_model="test-padder",
        max_calls_per_day=0,
        groq_api_key="test-key",
        gemini_api_key="",
    )


def test_malformed_json_retries_with_corrective_nudge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[dict[str, str]]] = []

    def fake_provider(
        provider: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        settings: Settings,
    ) -> str:
        calls.append([dict(message) for message in messages])
        return "not json" if len(calls) == 1 else '{"winner": "A"}'

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    result = judge_pair(
        "question",
        "answer a",
        "answer b",
        settings=_settings(),
        cache_dir=tmp_path,
        max_attempts=1,
        backoff_seconds=0,
    )

    assert len(calls) == 2
    assert calls[1][-1] == {"role": "user", "content": harness.CORRECTIVE_NUDGE}
    assert result.winner == "A"
    assert result.cached is False
    assert cache_jsonl_path(tmp_path).exists()


def test_two_malformed_responses_raise_after_one_nudge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0

    def fake_provider(
        provider: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        settings: Settings,
    ) -> str:
        nonlocal calls
        calls += 1
        return "still not json"

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    with pytest.raises(JudgeError, match="invalid JSON"):
        judge_pair(
            "question",
            "answer a",
            "answer b",
            settings=_settings(),
            cache_dir=tmp_path,
            max_attempts=1,
            backoff_seconds=0,
        )
    assert calls == 2


def test_provider_invalid_json_retries_with_corrective_nudge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[dict[str, str]]] = []

    def fake_provider(
        provider: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        settings: Settings,
    ) -> str:
        calls.append([dict(message) for message in messages])
        if len(calls) == 1:
            raise harness.ProviderError(
                "Groq call failed: json_validate_failed",
                retryable=True,
                invalid_output=True,
            )
        return '{"winner": "B"}'

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    result = judge_pair(
        "question",
        "answer a",
        "answer b",
        settings=_settings(),
        cache_dir=tmp_path,
        max_attempts=1,
        backoff_seconds=0,
    )

    assert len(calls) == 2
    assert calls[1][-1] == {"role": "user", "content": harness.CORRECTIVE_NUDGE}
    assert result.winner == "B"
    assert result.cached is False


def test_provider_invalid_json_twice_raises_after_one_nudge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0

    def fake_provider(
        provider: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        settings: Settings,
    ) -> str:
        nonlocal calls
        calls += 1
        raise harness.ProviderError(
            "Groq call failed: json_validate_failed",
            retryable=True,
            invalid_output=True,
        )

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    with pytest.raises(JudgeError, match="invalid JSON"):
        judge_pair(
            "question",
            "answer a",
            "answer b",
            settings=_settings(),
            cache_dir=tmp_path,
            max_attempts=1,
            backoff_seconds=0,
        )
    assert calls == 2


def test_jsonl_cache_hit_skips_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0

    def fake_provider(
        provider: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        settings: Settings,
    ) -> str:
        nonlocal calls
        calls += 1
        return '{"winner": "B"}'

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    first = judge_pair(
        "question",
        "answer a",
        "answer b",
        settings=_settings(),
        cache_dir=tmp_path,
        backoff_seconds=0,
    )
    second = judge_pair(
        "question",
        "answer a",
        "answer b",
        settings=_settings(),
        cache_dir=tmp_path,
        backoff_seconds=0,
    )

    assert calls == 1
    assert first.cached is False
    assert second.cached is True
    assert second.winner == "B"
    line = cache_jsonl_path(tmp_path).read_text(encoding="utf-8").strip()
    assert json.loads(line)["winner"] == "B"


def test_legacy_json_cache_is_read_without_provider_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key = cache_key(
        "groq",
        "test-model",
        0.0,
        PROMPT_VERSION,
        "question",
        "answer a",
        "answer b",
    )
    legacy_path = cache_path(key, tmp_path)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        json.dumps({"winner": "A", "raw": '{"winner": "A"}'}),
        encoding="utf-8",
    )

    def fake_provider(*args: object, **kwargs: object) -> str:
        raise AssertionError("provider should not be called on a legacy cache hit")

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    result = judge_pair(
        "question",
        "answer a",
        "answer b",
        settings=_settings(),
        cache_dir=tmp_path,
    )

    assert result.cached is True
    assert result.winner == "A"
