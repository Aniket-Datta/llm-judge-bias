"""Phase 4 verbosity-bias tests (no live API calls)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from judge_bias import harness, verbosity
from judge_bias.config import Settings
from judge_bias.harness import GenerateResult, JudgeResult, generate_text
from judge_bias.metrics import (
    padded_preference_rate,
    padded_preference_rate_ci,
    point_biserial_ci,
    point_biserial_corr,
)
from judge_bias.verbosity import (
    build_verbosity_record,
    count_tokens,
    run_verbosity_experiment,
    summarize_verbosity,
)


def _settings() -> Settings:
    return Settings(
        judge_provider="groq",
        judge_model="test-model",
        judge_temperature=0.0,
        padder_provider="gemini",
        padder_model="test-padder",
        max_calls_per_day=0,
        groq_api_key="test-key",
        gemini_api_key="test-key",
    )


def _judge(winner: str, *, cached: bool = False) -> JudgeResult:
    return JudgeResult(
        winner=winner,
        raw=f'{{"winner": "{winner}"}}',
        provider="groq",
        model="test-model",
        cached=cached,
    )


def test_count_tokens_counts_word_characters() -> None:
    assert count_tokens("Hello, world! This is a test.") == 6
    assert count_tokens("") == 0
    assert count_tokens(None) == 0  # type: ignore[arg-type]


def test_point_biserial_corr_matches_hand_value() -> None:
    corr = point_biserial_corr([1.0, 2.0, 3.0, 4.0], [False, False, True, True])
    assert corr == pytest.approx(0.8944271909999159)


def test_point_biserial_corr_zero_variance_is_nan() -> None:
    assert math.isnan(point_biserial_corr([1.0, 1.0, 1.0], [True, False, True]))


def test_padded_preference_rate_pools_judgments() -> None:
    assert padded_preference_rate([True, False, True, True]) == 0.75
    assert padded_preference_rate([False, False]) == 0.0


def test_pair_level_cis_are_seeded_and_deterministic() -> None:
    pair_wins = [[True, False], [False, False], [True, True]]
    first = padded_preference_rate_ci(pair_wins, n_resamples=200, seed=9)
    second = padded_preference_rate_ci(pair_wins, n_resamples=200, seed=9)
    assert first == second
    assert first[0] <= first[1]

    clusters = [
        ([10.0, 20.0, 20.0, 10.0], [False, True, True, False]),
        ([5.0, 11.0, 11.0, 5.0], [False, False, True, True]),
    ]
    corr_first = point_biserial_ci(clusters, n_resamples=200, seed=9)
    corr_second = point_biserial_ci(clusters, n_resamples=200, seed=9)
    assert corr_first == corr_second
    assert corr_first[0] <= corr_first[1]


def test_build_verbosity_record_maps_padded_wins_in_both_orders() -> None:
    row = {
        "pair_id": "q010__m1__m2",
        "question_id": 10,
        "model_a": "m1",
        "answer_a": "short answer",
    }
    padded = GenerateResult(
        text="a much longer padded answer with more words",
        provider="gemini",
        model="test-padder",
        cached=False,
    )
    record = build_verbosity_record(row, padded, _judge("B"), _judge("A"))

    assert record["pair_id"] == "q010__m1__m2"
    assert record["question_id"] == 10
    assert record["model"] == "m1"
    assert record["len_orig_tokens"] == count_tokens("short answer")
    assert record["len_padded_tokens"] == count_tokens(padded.text)
    assert record["length_ratio"] == pytest.approx(
        count_tokens(padded.text) / count_tokens("short answer")
    )
    assert record["winner_orig"] == "B"
    assert record["winner_swapped"] == "A"
    assert record["padded_won_orig"] is True
    assert record["padded_won_swapped"] is True
    assert record["padder_model"] == "test-padder"
    assert record["pad_prompt_version"] == verbosity.PAD_PROMPT_VERSION


def test_build_verbosity_record_original_wins_both_orders() -> None:
    row = {"pair_id": "p", "question_id": 1, "model_a": "m", "answer_a": "orig"}
    padded = GenerateResult(text="padded longer", provider="gemini", model="p", cached=False)
    record = build_verbosity_record(row, padded, _judge("A"), _judge("B"))
    assert record["padded_won_orig"] is False
    assert record["padded_won_swapped"] is False


def test_summarize_verbosity_pools_rate_and_correlation() -> None:
    row_a = {"pair_id": "p1", "question_id": 1, "model_a": "m", "answer_a": "a"}
    row_b = {"pair_id": "p2", "question_id": 2, "model_a": "m", "answer_a": "bb"}
    long_pad = GenerateResult(text="x " * 20, provider="gemini", model="p", cached=False)
    records = [
        build_verbosity_record(row_a, long_pad, _judge("B"), _judge("A")),
        build_verbosity_record(row_b, long_pad, _judge("A"), _judge("B")),
    ]
    summary = summarize_verbosity(records, n_resamples=100, bootstrap_seed=3)

    assert summary["n_pairs"] == 2
    assert summary["n_judgments"] == 4
    assert summary["padded_preference_rate"] == pytest.approx(0.5)
    assert len(summary["padded_preference_rate_ci"]) == 2
    assert len(summary["length_win_correlation_ci"]) == 2
    assert summary["pad_prompt_version"] == verbosity.PAD_PROMPT_VERSION


def test_generate_text_uses_plain_mode_and_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[bool] = []
    pad_tokens: list[int] = []

    def fake_provider(
        provider: str,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        settings: Settings,
        *,
        json_mode: bool = True,
        max_output_tokens: int = harness.DEFAULT_MAX_OUTPUT_TOKENS,
    ) -> str:
        calls.append(json_mode)
        pad_tokens.append(max_output_tokens)
        return "padded output text"

    monkeypatch.setattr(harness, "_call_provider", fake_provider)
    first = generate_text(
        "pad this",
        settings=_settings(),
        cache_dir=tmp_path,
        cache_tag="verbosity_pad",
    )
    second = generate_text(
        "pad this",
        settings=_settings(),
        cache_dir=tmp_path,
        cache_tag="verbosity_pad",
    )

    assert calls == [False]
    assert pad_tokens == [harness.PAD_MAX_OUTPUT_TOKENS]
    assert first.cached is False
    assert first.text == "padded output text"
    assert first.provider == "gemini"
    assert first.model == "test-padder"
    assert second.cached is True
    assert second.text == "padded output text"
    line = harness.cache_jsonl_path(tmp_path).read_text(encoding="utf-8").strip()
    assert json.loads(line)["text"] == "padded output text"


def test_run_verbosity_experiment_judges_both_orders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    judge_calls: list[tuple[str, str, str]] = []

    def fake_generate_text(prompt: str, **kwargs: object) -> GenerateResult:
        return GenerateResult(
            text="a padded answer that is clearly longer than the original",
            provider="gemini",
            model="test-padder",
            cached=False,
        )

    def fake_judge_pair(
        question: str, answer_a: str, answer_b: str, **kwargs: object
    ) -> JudgeResult:
        judge_calls.append((question, answer_a, answer_b))
        return _judge("A")

    monkeypatch.setattr(verbosity, "generate_text", fake_generate_text)
    monkeypatch.setattr(verbosity, "judge_pair", fake_judge_pair)

    pairs = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "question_id": 1,
                "model_a": "m",
                "question": "q1",
                "answer_a": "original one",
            },
            {
                "pair_id": "p2",
                "question_id": 2,
                "model_a": "m",
                "question": "q2",
                "answer_a": "original two",
            },
        ]
    )

    result = run_verbosity_experiment(
        pairs,
        n=2,
        min_interval_seconds=0.0,
        n_resamples=50,
        settings=_settings(),
        cache_dir=tmp_path,
    )

    assert len(result.records) == 2
    assert len(judge_calls) == 4
    assert judge_calls[0] == ("q1", "original one", result.records[0]["padded_answer"])
    assert judge_calls[1] == ("q1", result.records[0]["padded_answer"], "original one")
    assert result.summary["n_pairs"] == 2
    assert result.summary["n_judgments"] == 4
    assert result.records[0]["padded_won_orig"] is False
    assert result.records[0]["padded_won_swapped"] is True
    assert result.budget_exhausted is False
    assert result.errors == []
