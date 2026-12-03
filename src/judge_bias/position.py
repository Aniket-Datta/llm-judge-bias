"""Phase 3 — position-bias experiment.

For every sampled pair we ask the judge twice:

1. original order: ``(answer_a, answer_b)``
2. swapped order:  ``(answer_b, answer_a)``

A swapped verdict is remapped back to the original answer identities before
comparison (PLAN.md §4.1). The runner also performs two fresh same-order
judgments on a seeded subset to estimate the temperature-0 noise floor (§4.4).

The noise calls use ``cache_tag`` namespaces so they never overwrite the
primary verdict cache and are themselves cache-only on a re-run.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from judge_bias.harness import BudgetExceeded, JudgeError, JudgeResult, judge_pair
from judge_bias.metrics import (
    adjusted_flip_ci,
    adjusted_flip_rate,
    first_position_win_rate,
    first_position_win_rate_ci,
    flip_rate,
    flip_rate_ci,
    noise_floor,
    noise_floor_ci,
    same_order_agreement,
)
from judge_bias.prompt import PROMPT_VERSION

SWAPPED_TO_ORIGINAL = {"A": "B", "B": "A"}
NOISE_CACHE_TAG_RUN1 = "position_noise_run1"
NOISE_CACHE_TAG_RUN2 = "position_noise_run2"


@dataclass
class PositionRunResult:
    """Everything produced by one position experiment run."""

    records: list[dict[str, Any]]
    noise_records: list[dict[str, Any]]
    summary: dict[str, Any]
    errors: list[dict[str, Any]]
    noise_errors: list[dict[str, Any]]
    budget_exhausted: bool


def remap_swapped(winner: str) -> str:
    """Map a swapped-order winner back to the original answer identity."""
    normalized = winner.strip().upper() if isinstance(winner, str) else ""
    try:
        return SWAPPED_TO_ORIGINAL[normalized]
    except KeyError as exc:
        raise ValueError(f"invalid winner: {winner!r}") from exc


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_pair_record(
    row: Mapping[str, Any], original: JudgeResult, swapped: JudgeResult
) -> dict[str, Any]:
    """Build one per-pair result row from the two order-specific verdicts."""
    mapped = remap_swapped(swapped.winner)
    return {
        "pair_id": row["pair_id"],
        "question_id": _as_int(row.get("question_id")),
        "model_a": row.get("model_a"),
        "model_b": row.get("model_b"),
        "human_pref": row.get("human_pref"),
        "n_human_votes": _as_int(row.get("n_human_votes")),
        "winner_orig": original.winner,
        "winner_swapped": swapped.winner,
        "winner_swapped_mapped": mapped,
        "flipped": original.winner != mapped,
        "first_won_orig": original.winner == "A",
        "first_won_swapped": swapped.winner == "A",
        "cached_orig": original.cached,
        "cached_swapped": swapped.cached,
        "provider": original.provider,
        "model": original.model,
        "prompt_version": original.prompt_version,
    }


def build_noise_record(
    row: Mapping[str, Any], run1: JudgeResult, run2: JudgeResult
) -> dict[str, Any]:
    """Build one same-order repeat record for the noise-floor estimate."""
    return {
        "pair_id": row["pair_id"],
        "question_id": _as_int(row.get("question_id")),
        "model_a": row.get("model_a"),
        "model_b": row.get("model_b"),
        "winner_run1": run1.winner,
        "winner_run2": run2.winner,
        "agree": run1.winner == run2.winner,
        "cached_run1": run1.cached,
        "cached_run2": run2.cached,
    }


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _ci_or_none(interval: tuple[float, float]) -> list[float | None]:
    return [_finite_or_none(interval[0]), _finite_or_none(interval[1])]


def summarize_position(
    records: list[dict[str, Any]],
    noise_records: list[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    bootstrap_seed: int = 42,
    n_planned: int | None = None,
    noise_size_requested: int | None = None,
    noise_seed: int | None = None,
    noise_pair_ids: list[str] | None = None,
    errors: list[dict[str, Any]] | None = None,
    noise_errors: list[dict[str, Any]] | None = None,
    budget_exhausted: bool = False,
) -> dict[str, Any]:
    """Compute point estimates, bootstrap CIs, and provenance for a run."""
    flips = [bool(record.get("flipped")) for record in records]
    pair_first_wins = [
        (bool(record.get("first_won_orig")), bool(record.get("first_won_swapped")))
        for record in records
    ]
    pooled_first_wins = [flag for pair in pair_first_wins for flag in pair]
    agreements = [bool(record.get("agree")) for record in noise_records]
    noise_by_pair = {
        str(record.get("pair_id")): bool(record.get("agree"))
        for record in noise_records
    }
    pair_outcomes = [
        (bool(record.get("flipped")), noise_by_pair.get(str(record.get("pair_id"))))
        for record in records
    ]

    flip_point = flip_rate(flips)
    first_point = first_position_win_rate(pooled_first_wins)
    agreement_point = same_order_agreement(agreements) if agreements else float("nan")
    noise_point = noise_floor(agreements) if agreements else float("nan")
    adjusted_point = adjusted_flip_rate(flip_point, noise_point)

    flip_interval = flip_rate_ci(
        flips, n_resamples=n_resamples, seed=bootstrap_seed
    )
    first_interval = first_position_win_rate_ci(
        pair_first_wins, n_resamples=n_resamples, seed=bootstrap_seed
    )
    noise_interval = (
        noise_floor_ci(agreements, n_resamples=n_resamples, seed=bootstrap_seed)
        if agreements
        else (float("nan"), float("nan"))
    )
    adjusted_interval = adjusted_flip_ci(
        pair_outcomes, n_resamples=n_resamples, seed=bootstrap_seed
    )

    first_record = records[0] if records else {}
    return {
        "n_planned_pairs": n_planned if n_planned is not None else len(records),
        "n_pairs": len(records),
        "n_judgments": 2 * len(records),
        "flip_rate": _finite_or_none(flip_point),
        "flip_rate_ci": _ci_or_none(flip_interval),
        "first_position_win_rate": _finite_or_none(first_point),
        "first_position_win_rate_ci": _ci_or_none(first_interval),
        "noise_subset_requested": (
            noise_size_requested if noise_size_requested is not None else len(noise_records)
        ),
        "noise_seed": noise_seed,
        "noise_pair_ids": noise_pair_ids,
        "noise_subset_size": len(noise_records),
        "noise_judgments": 2 * len(noise_records),
        "same_order_agreement": _finite_or_none(agreement_point),
        "noise_floor": _finite_or_none(noise_point),
        "noise_floor_ci": _ci_or_none(noise_interval),
        "adjusted_flip_rate": _finite_or_none(adjusted_point),
        "adjusted_flip_rate_ci": _ci_or_none(adjusted_interval),
        "n_failed_pairs": len(errors or []),
        "n_noise_failed_pairs": len(noise_errors or []),
        "budget_exhausted": budget_exhausted,
        "n_resamples": n_resamples,
        "bootstrap_seed": bootstrap_seed,
        "provider": first_record.get("provider"),
        "model": first_record.get("model"),
        "prompt_version": PROMPT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "errors": errors or [],
        "noise_errors": noise_errors or [],
    }


def run_position_experiment(
    sample: pd.DataFrame,
    *,
    limit: int | None = None,
    noise_size: int = 20,
    noise_seed: int = 42,
    noise_pair_ids: Sequence[str] | None = None,
    resume: bool = True,
    min_interval_seconds: float = 2.0,
    max_calls_per_day: int | None = None,
    n_resamples: int = 2000,
    bootstrap_seed: int = 42,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
    noise_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> PositionRunResult:
    """Judge both orders, run the noise subset, and summarize the experiment."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if noise_size < 0:
        raise ValueError("noise_size must be non-negative")

    frame = (sample.head(limit) if limit is not None else sample).reset_index(drop=True)
    n_planned = len(frame)
    force_refresh = not resume
    judge_kwargs = {
        "force_refresh": force_refresh,
        "min_interval_seconds": min_interval_seconds,
        "max_calls_per_day": max_calls_per_day,
    }

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    budget_exhausted = False

    for index, row in frame.iterrows():
        try:
            original = judge_pair(
                str(row["question"]),
                str(row["answer_a"]),
                str(row["answer_b"]),
                **judge_kwargs,
            )
            swapped = judge_pair(
                str(row["question"]),
                str(row["answer_b"]),
                str(row["answer_a"]),
                **judge_kwargs,
            )
        except BudgetExceeded:
            budget_exhausted = True
            break
        except JudgeError as exc:
            errors.append({"pair_id": row["pair_id"], "error": str(exc)})
            continue

        record = build_pair_record(row, original, swapped)
        records.append(record)
        if progress is not None:
            progress(index + 1, n_planned, record)

    pinned_noise = (
        [str(pair_id) for pair_id in noise_pair_ids]
        if noise_pair_ids is not None
        else None
    )
    if pinned_noise is not None:
        if not pinned_noise:
            raise ValueError("noise_pair_ids must not be empty when provided")
        if len(set(pinned_noise)) != len(pinned_noise):
            raise ValueError("noise_pair_ids contains duplicates")
        missing_from_sample = set(pinned_noise) - set(frame["pair_id"].astype(str))
        if missing_from_sample:
            raise ValueError(
                "noise_pair_ids are not all in the sample: "
                f"{sorted(missing_from_sample)}"
            )

    noise_records: list[dict[str, Any]] = []
    noise_errors: list[dict[str, Any]] = []
    if (noise_size > 0 or pinned_noise is not None) and records:
        completed_ids = {str(record["pair_id"]) for record in records}
        if pinned_noise is not None:
            not_completed = set(pinned_noise) - completed_ids
            if not_completed:
                raise ValueError(
                    "pinned noise pairs did not complete their primary judgment: "
                    f"{sorted(not_completed)}"
                )
            noise_frame = (
                frame[frame["pair_id"].astype(str).isin(pinned_noise)]
                .sort_values("pair_id")
                .reset_index(drop=True)
            )
            if len(noise_frame) != len(pinned_noise):
                raise ValueError("pinned noise pair IDs are not unique in the sample")
        else:
            pool = frame[frame["pair_id"].astype(str).isin(completed_ids)]
            n_noise = min(noise_size, len(pool))
            noise_frame = (
                pool.sample(n=n_noise, random_state=noise_seed)
                .sort_values("pair_id")
                .reset_index(drop=True)
                if n_noise > 0
                else pool.iloc[0:0]
            )
        n_noise = len(noise_frame)
        if n_noise > 0:
            for index, row in noise_frame.iterrows():
                try:
                    run1 = judge_pair(
                        str(row["question"]),
                        str(row["answer_a"]),
                        str(row["answer_b"]),
                        cache_tag=NOISE_CACHE_TAG_RUN1,
                        **judge_kwargs,
                    )
                    run2 = judge_pair(
                        str(row["question"]),
                        str(row["answer_a"]),
                        str(row["answer_b"]),
                        cache_tag=NOISE_CACHE_TAG_RUN2,
                        **judge_kwargs,
                    )
                except BudgetExceeded:
                    budget_exhausted = True
                    break
                except JudgeError as exc:
                    noise_errors.append({"pair_id": row["pair_id"], "error": str(exc)})
                    continue

                record = build_noise_record(row, run1, run2)
                noise_records.append(record)
                if noise_progress is not None:
                    noise_progress(index + 1, n_noise, record)

    summary = summarize_position(
        records,
        noise_records,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        n_planned=n_planned,
        noise_size_requested=(
            len(pinned_noise) if pinned_noise is not None else noise_size
        ),
        noise_seed=None if pinned_noise is not None else noise_seed,
        noise_pair_ids=pinned_noise,
        errors=errors,
        noise_errors=noise_errors,
        budget_exhausted=budget_exhausted,
    )
    return PositionRunResult(
        records=records,
        noise_records=noise_records,
        summary=summary,
        errors=errors,
        noise_errors=noise_errors,
        budget_exhausted=budget_exhausted,
    )
