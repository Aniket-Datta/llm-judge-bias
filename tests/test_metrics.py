"""Hand-checked Phase 3 metric tests (PLAN.md §5 mandatory verification)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from judge_bias.harness import JudgeResult
from judge_bias.metrics import (
    accuracy,
    accuracy_ci,
    adjusted_flip_ci,
    adjusted_flip_rate,
    bootstrap_ci,
    cohens_kappa,
    cohens_kappa_ci,
    first_position_win_rate,
    fleiss_kappa,
    flip_rate,
    flip_rate_ci,
    majority_class_baseline,
    noise_floor,
    pairwise_agreement,
    same_order_agreement,
)
from judge_bias.position import (
    build_noise_record,
    build_pair_record,
    remap_swapped,
    run_position_experiment,
    summarize_position,
)


def _row(pair_id: str, question_id: int = 1) -> dict[str, object]:
    return {
        "pair_id": pair_id,
        "question_id": question_id,
        "model_a": "model-a",
        "model_b": "model-b",
        "human_pref": "A",
        "n_human_votes": 2,
    }


def _judge(winner: str, *, cached: bool = False) -> JudgeResult:
    return JudgeResult(
        winner=winner,
        raw=f'{{"winner": "{winner}"}}',
        provider="fake",
        model="fake-model",
        cached=cached,
    )


def _four_pair_fixture() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Four pairs with hand-computed flips and first-position outcomes.

    pair | orig | swapped | mapped | flip | first_won_orig | first_won_swapped
    p1   |  A   |    A    |   B    | True |      True      |       True
    p2   |  B   |    B    |   A    | True |      False     |       False
    p3   |  A   |    B    |   A    | False|      True      |       False
    p4   |  B   |    A    |   B    | False|      False     |       True

    Flip rate = 2/4 = 0.50.
    Pooled first-position wins = 4/8 = 0.50.
    Same-order agreement = 3/4 = 0.75; noise floor = 0.25.
    Adjusted flip = max(0, 0.50 - 0.25) = 0.25.
    """
    cases = [("p1", "A", "A"), ("p2", "B", "B"), ("p3", "A", "B"), ("p4", "B", "A")]
    records = [
        build_pair_record(_row(pair_id), _judge(orig), _judge(swapped))
        for pair_id, orig, swapped in cases
    ]
    noise = [
        build_noise_record(_row("p1"), _judge("A"), _judge("A")),
        build_noise_record(_row("p2"), _judge("A"), _judge("B")),
        build_noise_record(_row("p3"), _judge("B"), _judge("B")),
        build_noise_record(_row("p4"), _judge("A"), _judge("A")),
    ]
    return records, noise


def test_remap_swapped_identity_mapping() -> None:
    assert remap_swapped("A") == "B"
    assert remap_swapped("B") == "A"
    assert remap_swapped("a") == "B"
    assert remap_swapped(" b ") == "A"
    with pytest.raises(ValueError):
        remap_swapped("tie")


def test_build_pair_record_flip_and_first_position_fields() -> None:
    records, _ = _four_pair_fixture()
    assert [record["winner_swapped_mapped"] for record in records] == ["B", "A", "A", "B"]
    assert [record["flipped"] for record in records] == [True, True, False, False]
    assert [record["first_won_orig"] for record in records] == [True, False, True, False]
    assert [record["first_won_swapped"] for record in records] == [True, False, False, True]


def test_metrics_match_hand_computed_four_pair_example() -> None:
    records, noise = _four_pair_fixture()
    flips = [record["flipped"] for record in records]
    pooled_first_wins = [
        flag
        for record in records
        for flag in (record["first_won_orig"], record["first_won_swapped"])
    ]
    agreements = [record["agree"] for record in noise]

    assert flip_rate(flips) == 0.5
    assert first_position_win_rate(pooled_first_wins) == 0.5
    assert same_order_agreement(agreements) == 0.75
    assert noise_floor(agreements) == 0.25
    assert adjusted_flip_rate(0.5, 0.25) == 0.25


def test_summarize_position_matches_hand_computed_values() -> None:
    records, noise = _four_pair_fixture()
    summary = summarize_position(
        records,
        noise,
        n_resamples=200,
        bootstrap_seed=7,
    )

    assert summary["n_pairs"] == 4
    assert summary["n_judgments"] == 8
    assert summary["flip_rate"] == 0.5
    assert summary["first_position_win_rate"] == 0.5
    assert summary["same_order_agreement"] == 0.75
    assert summary["noise_floor"] == 0.25
    assert summary["adjusted_flip_rate"] == 0.25
    assert summary["noise_subset_size"] == 4
    for key in (
        "flip_rate_ci",
        "first_position_win_rate_ci",
        "noise_floor_ci",
        "adjusted_flip_rate_ci",
    ):
        assert len(summary[key]) == 2
        assert all(value is not None for value in summary[key])


def test_summarize_without_noise_falls_back_to_observed_flip() -> None:
    records, _ = _four_pair_fixture()
    summary = summarize_position(records, [], n_resamples=100)
    assert summary["noise_subset_size"] == 0
    assert summary["noise_floor"] is None
    assert summary["same_order_agreement"] is None
    assert summary["adjusted_flip_rate"] == 0.5
    assert summary["noise_floor_ci"] == [None, None]


def test_empty_inputs_are_nan_or_none() -> None:
    assert math.isnan(flip_rate([]))
    assert math.isnan(first_position_win_rate([]))
    assert math.isnan(noise_floor([]))
    assert math.isnan(adjusted_flip_rate(float("nan"), 0.1))

    summary = summarize_position([], [], n_resamples=10)
    assert summary["n_pairs"] == 0
    assert summary["flip_rate"] is None
    assert summary["first_position_win_rate"] is None
    assert summary["adjusted_flip_rate"] is None


def test_bootstrap_ci_is_seeded_and_deterministic() -> None:
    values = [True, False, True, True, False, True]
    first = bootstrap_ci(values, lambda sample: sum(sample) / len(sample), n_resamples=100, seed=3)
    second = bootstrap_ci(values, lambda sample: sum(sample) / len(sample), n_resamples=100, seed=3)
    assert first == second
    assert first[0] <= first[1]
    empty = bootstrap_ci([], lambda sample: 0.0)
    assert math.isnan(empty[0]) and math.isnan(empty[1])


def test_adjusted_flip_ci_resamples_pair_outcomes_together() -> None:
    outcomes = [(True, False), (False, True), (True, None), (False, None)]
    first = adjusted_flip_ci(outcomes, n_resamples=200, seed=11)
    second = adjusted_flip_ci(outcomes, n_resamples=200, seed=11)
    assert first == second
    assert first[0] <= first[1]


def test_adjusted_flip_ci_without_noise_falls_back_to_flip_ci() -> None:
    outcomes = [(True, None), (False, None), (True, None), (False, None)]
    assert adjusted_flip_ci(outcomes, n_resamples=100, seed=5) == flip_rate_ci(
        [True, False, True, False], n_resamples=100, seed=5
    )


def test_run_position_experiment_judges_both_orders_and_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str, str | None]] = []

    def fake_judge(
        question: str, answer_a: str, answer_b: str, **kwargs: object
    ) -> JudgeResult:
        calls.append((question, answer_a, answer_b, kwargs.get("cache_tag")))
        return _judge("A")

    monkeypatch.setattr("judge_bias.position.judge_pair", fake_judge)
    sample = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "question_id": 1,
                "model_a": "m",
                "model_b": "m",
                "human_pref": "A",
                "n_human_votes": 2,
                "question": "q1",
                "answer_a": "a1",
                "answer_b": "b1",
            },
            {
                "pair_id": "p2",
                "question_id": 2,
                "model_a": "m",
                "model_b": "m",
                "human_pref": "B",
                "n_human_votes": 2,
                "question": "q2",
                "answer_a": "a2",
                "answer_b": "b2",
            },
        ]
    )

    result = run_position_experiment(
        sample,
        noise_size=1,
        noise_seed=1,
        min_interval_seconds=0.0,
        n_resamples=50,
    )

    assert len(result.records) == 2
    assert len(result.noise_records) == 1
    assert len(calls) == 6
    assert calls[0][:3] == ("q1", "a1", "b1")
    assert calls[1][:3] == ("q1", "b1", "a1")
    assert calls[2][:3] == ("q2", "a2", "b2")
    assert calls[3][:3] == ("q2", "b2", "a2")
    assert calls[4][3] == "position_noise_run1"
    assert calls[5][3] == "position_noise_run2"
    assert result.records[0]["flipped"] is True
    assert result.summary["n_pairs"] == 2
    assert result.summary["noise_subset_size"] == 1


def test_run_position_experiment_pins_noise_subset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str, str | None]] = []

    def fake_judge(
        question: str, answer_a: str, answer_b: str, **kwargs: object
    ) -> JudgeResult:
        calls.append((question, answer_a, answer_b, kwargs.get("cache_tag")))
        return _judge("A")

    monkeypatch.setattr("judge_bias.position.judge_pair", fake_judge)
    sample = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "question_id": 1,
                "model_a": "m",
                "model_b": "m",
                "human_pref": "A",
                "n_human_votes": 2,
                "question": "q1",
                "answer_a": "a1",
                "answer_b": "b1",
            },
            {
                "pair_id": "p2",
                "question_id": 2,
                "model_a": "m",
                "model_b": "m",
                "human_pref": "B",
                "n_human_votes": 2,
                "question": "q2",
                "answer_a": "a2",
                "answer_b": "b2",
            },
        ]
    )

    result = run_position_experiment(
        sample,
        noise_size=0,
        noise_pair_ids=["p2"],
        min_interval_seconds=0.0,
        n_resamples=50,
    )

    assert len(result.records) == 2
    assert len(result.noise_records) == 1
    assert len(calls) == 6
    assert calls[4][:3] == ("q2", "a2", "b2")
    assert calls[5][:3] == ("q2", "a2", "b2")
    assert calls[4][3] == "position_noise_run1"
    assert calls[5][3] == "position_noise_run2"
    assert result.summary["noise_pair_ids"] == ["p2"]
    assert result.summary["noise_seed"] is None
    assert result.summary["noise_subset_requested"] == 1
    assert result.summary["noise_subset_size"] == 1


def test_run_position_experiment_rejects_missing_pinned_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_judge(
        question: str, answer_a: str, answer_b: str, **kwargs: object
    ) -> JudgeResult:
        return _judge("A")

    monkeypatch.setattr("judge_bias.position.judge_pair", fake_judge)
    sample = pd.DataFrame(
        [
            {
                "pair_id": "p1",
                "question_id": 1,
                "model_a": "m",
                "model_b": "m",
                "human_pref": "A",
                "n_human_votes": 2,
                "question": "q1",
                "answer_a": "a1",
                "answer_b": "b1",
            }
        ]
    )

    with pytest.raises(ValueError, match="not all in the sample"):
        run_position_experiment(
            sample,
            noise_size=0,
            noise_pair_ids=["missing"],
            min_interval_seconds=0.0,
            n_resamples=10,
        )


def test_agreement_hand_contingency_table():
    judge = ["A"] * 4 + ["B"] * 3 + ["A"] * 2 + ["B"] * 1
    human = ["A"] * 4 + ["B"] * 3 + ["B"] * 2 + ["A"] * 1

    assert accuracy(judge, human) == pytest.approx(0.7)
    assert majority_class_baseline(human) == pytest.approx(0.5)
    assert cohens_kappa(judge, human) == pytest.approx(0.4)


def test_agreement_ci_is_deterministic_and_ordered():
    judge = ["A"] * 4 + ["B"] * 3 + ["A"] * 2 + ["B"] * 1
    human = ["A"] * 4 + ["B"] * 3 + ["B"] * 2 + ["A"] * 1
    pairs = list(zip(judge, human, strict=True))

    acc_lo, acc_hi = accuracy_ci(pairs, n_resamples=200, seed=1)
    assert (acc_lo, acc_hi) == accuracy_ci(pairs, n_resamples=200, seed=1)
    assert acc_lo <= acc_hi

    kappa_lo, kappa_hi = cohens_kappa_ci(pairs, n_resamples=200, seed=1)
    assert (kappa_lo, kappa_hi) == cohens_kappa_ci(pairs, n_resamples=200, seed=1)
    assert kappa_lo <= kappa_hi


def test_human_human_fleiss_hand_counts():
    counts = [{"A": 2}, {"A": 1, "B": 1}, {"B": 2}]

    assert pairwise_agreement(counts) == pytest.approx(2 / 3)
    assert fleiss_kappa(counts) == pytest.approx(1 / 3)
