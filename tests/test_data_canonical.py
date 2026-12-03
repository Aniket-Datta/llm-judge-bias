"""Canonical-pair tests for the repaired Phase 3 sample."""

from __future__ import annotations

import pandas as pd

from judge_bias.data import (
    canonical_group_count,
    canonical_pair_key,
    dedupe_canonical,
    sample_pairs,
)


def _pair(pair_id: str, question_id: int, model_a: str, model_b: str) -> dict[str, object]:
    return {
        "pair_id": pair_id,
        "question_id": question_id,
        "model_a": model_a,
        "model_b": model_b,
    }


def test_canonical_key_ignores_model_order() -> None:
    assert canonical_pair_key(1, "gpt-4", "llama-13b") == (1, "gpt-4", "llama-13b")
    assert canonical_pair_key(1, "llama-13b", "gpt-4") == (1, "gpt-4", "llama-13b")
    assert canonical_pair_key(1, "gpt-4", "llama-13b") != canonical_pair_key(
        2, "gpt-4", "llama-13b"
    )


def test_dedupe_canonical_keeps_smallest_pair_id_per_group() -> None:
    frame = pd.DataFrame(
        [
            _pair("q1__a__b", 1, "a", "b"),
            _pair("q1__b__a", 1, "b", "a"),  # mirrored duplicate; dropped
            _pair("q1__a__c", 1, "a", "c"),
            _pair("q2__a__b", 2, "a", "b"),
        ]
    )

    deduped = dedupe_canonical(frame)

    assert list(deduped["pair_id"]) == ["q1__a__b", "q1__a__c", "q2__a__b"]
    assert canonical_group_count(deduped) == 3
    assert len(deduped) == canonical_group_count(deduped)


def test_canonical_sampling_has_no_mirrored_duplicates() -> None:
    frame = pd.DataFrame(
        [
            _pair("q1__a__b", 1, "a", "b"),
            _pair("q1__b__a", 1, "b", "a"),
            _pair("q2__a__b", 2, "a", "b"),
            _pair("q2__b__a", 2, "b", "a"),
            _pair("q3__a__b", 3, "a", "b"),
        ]
    )

    sampled = sample_pairs(frame, n=3, seed=42, canonical=True)

    assert len(sampled) == 3
    assert canonical_group_count(sampled) == 3
    assert sampled["pair_id"].is_unique
