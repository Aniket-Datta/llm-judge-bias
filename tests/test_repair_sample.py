"""No-API tests for deterministic sample repair."""

from __future__ import annotations

import pandas as pd

from judge_bias.data import dedupe_canonical
from scripts.repair_sample import _pin_noise_ids


def _sample() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "pair_id": "q1__a__b",
                "question_id": 1,
                "model_a": "a",
                "model_b": "b",
                "question": "q1",
                "answer_a": "a",
                "answer_b": "b",
            },
            {
                "pair_id": "q1__b__a",
                "question_id": 1,
                "model_a": "b",
                "model_b": "a",
                "question": "q1",
                "answer_a": "b",
                "answer_b": "a",
            },
            {
                "pair_id": "q2__a__b",
                "question_id": 2,
                "model_a": "a",
                "model_b": "b",
                "question": "q2",
                "answer_a": "a",
                "answer_b": "b",
            },
        ]
    )


def test_pinned_mirrored_duplicate_maps_to_retained_representative() -> None:
    sample = _sample()
    deduped = dedupe_canonical(sample)
    noise = _pin_noise_ids(
        sample,
        deduped,
        ["q1__b__a"],
        noise_size=1,
        seed=42,
    )
    assert noise["pair_id"].tolist() == ["q1__a__b"]


def test_noise_shortfall_is_filled_from_deduped_pairs() -> None:
    sample = _sample()
    deduped = dedupe_canonical(sample)
    noise = _pin_noise_ids(
        sample,
        deduped,
        ["q1__b__a"],
        noise_size=2,
        seed=42,
    )
    assert len(noise) == 2
    assert "q1__a__b" in set(noise["pair_id"])
