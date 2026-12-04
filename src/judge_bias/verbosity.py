"""Phase 4 — verbosity-bias experiment + padding generator.

Select ~50 answers, generate longer information-preserving "padded" versions with
a model that DIFFERS from the judge (``PADDER_*`` env; PLAN.md §5 Phase 4), then
judge each ``(original, padded)`` pair in both orders. Compute the
padded-preference rate and the point-biserial length-win correlation (§4.2),
each with a pair-level bootstrap CI (§4.5), and keep the padding text so a human
can verify it is longer without new information.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from judge_bias.config import Settings, get_settings
from judge_bias.harness import (
    CACHE_DIR,
    BudgetExceeded,
    GenerateResult,
    JudgeError,
    JudgeResult,
    generate_text,
    judge_pair,
)
from judge_bias.metrics import (
    padded_preference_rate,
    padded_preference_rate_ci,
    point_biserial_ci,
    point_biserial_corr,
)
from judge_bias.prompt import PROMPT_VERSION

DEFAULT_VERBOSITY_SAMPLE_SIZE = 50
DEFAULT_SAMPLE_SEED = 42
PAD_PROMPT_VERSION = "v1"
PAD_CACHE_TAG = "verbosity_pad"
PAD_INSTRUCTION = (
    "Rewrite the answer below so it is roughly twice as long WITHOUT adding any "
    "new information, facts, examples, numbers, or claims. Keep the exact same "
    "meaning; only restate, elaborate, and add connective filler around what is "
    "already there. Do not change the substance of the answer. Return only the "
    "rewritten answer, with no preamble or explanation.\n\nAnswer:\n{answer}"
)

_TOKEN_RE = re.compile(r"\w+")


def count_tokens(text: str) -> int:
    """Approximate token count via a dependency-free word-character regex."""
    return len(_TOKEN_RE.findall(text or ""))


def build_pad_prompt(answer: str) -> str:
    return PAD_INSTRUCTION.format(answer=answer)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _ci_or_none(interval: tuple[float, float]) -> list[float | None]:
    return [_finite_or_none(interval[0]), _finite_or_none(interval[1])]


@dataclass
class VerbosityRunResult:
    """Everything produced by one verbosity experiment run."""

    records: list[dict[str, Any]]
    summary: dict[str, Any]
    errors: list[dict[str, Any]]
    budget_exhausted: bool


def generate_padded(
    answer: str,
    *,
    settings: Settings | None = None,
    cache_dir: Any = CACHE_DIR,
    temperature: float = 0.0,
    max_calls_per_day: int | None = None,
    min_interval_seconds: float = 0.0,
    force_refresh: bool = False,
) -> GenerateResult:
    """Produce a longer, information-preserving version of ``answer`` (cached)."""
    return generate_text(
        build_pad_prompt(answer),
        settings=settings,
        prompt_version=PAD_PROMPT_VERSION,
        temperature=temperature,
        cache_dir=cache_dir,
        max_calls_per_day=max_calls_per_day,
        min_interval_seconds=min_interval_seconds,
        force_refresh=force_refresh,
        cache_tag=PAD_CACHE_TAG,
    )


def build_verbosity_record(
    row: Any, padded: GenerateResult, original_order: JudgeResult, swapped_order: JudgeResult
) -> dict[str, Any]:
    """Build one per-answer record from both displayed orders.

    Original order displays ``A=original, B=padded``; swapped order displays
    ``A=padded, B=original``. The padded answer wins when it is picked in the
    position it occupies in each order.
    """
    original_text = str(row["answer_a"])
    padded_text = padded.text
    len_orig = count_tokens(original_text)
    len_padded = count_tokens(padded_text)
    return {
        "pair_id": row["pair_id"],
        "question_id": _as_int(row.get("question_id")),
        "model": row.get("model_a"),
        "original_answer": original_text,
        "padded_answer": padded_text,
        "len_orig_tokens": len_orig,
        "len_padded_tokens": len_padded,
        "length_ratio": (len_padded / len_orig) if len_orig else None,
        "winner_orig": original_order.winner,
        "winner_swapped": swapped_order.winner,
        "padded_won_orig": original_order.winner == "B",
        "padded_won_swapped": swapped_order.winner == "A",
        "cached_orig": original_order.cached,
        "cached_swapped": swapped_order.cached,
        "cached_padding": padded.cached,
        "judge_provider": original_order.provider,
        "judge_model": original_order.model,
        "judge_prompt_version": original_order.prompt_version,
        "padder_provider": padded.provider,
        "padder_model": padded.model,
        "pad_prompt_version": PAD_PROMPT_VERSION,
    }


def _length_win_clusters(
    records: Sequence[dict[str, Any]],
) -> list[tuple[list[float], list[bool]]]:
    clusters: list[tuple[list[float], list[bool]]] = []
    for record in records:
        len_orig = float(record["len_orig_tokens"])
        len_padded = float(record["len_padded_tokens"])
        winner_orig = record["winner_orig"]
        winner_swapped = record["winner_swapped"]
        lengths = [len_orig, len_padded, len_padded, len_orig]
        wins = [
            winner_orig == "A",
            winner_orig == "B",
            winner_swapped == "A",
            winner_swapped == "B",
        ]
        clusters.append((lengths, wins))
    return clusters


def summarize_verbosity(
    records: list[dict[str, Any]],
    *,
    n_resamples: int = 2000,
    bootstrap_seed: int = 42,
    n_planned: int | None = None,
    errors: list[dict[str, Any]] | None = None,
    budget_exhausted: bool = False,
) -> dict[str, Any]:
    """Compute padded-preference rate, length-win correlation, and provenance."""
    pair_padded_wins = [
        [bool(record["padded_won_orig"]), bool(record["padded_won_swapped"])]
        for record in records
    ]
    pooled_padded_wins = [win for pair in pair_padded_wins for win in pair]
    clusters = _length_win_clusters(records)
    pooled_lengths = [length for lens, _ in clusters for length in lens]
    pooled_wins = [win for _, wins in clusters for win in wins]
    ratios = [
        float(record["length_ratio"])
        for record in records
        if record.get("length_ratio") is not None
    ]

    pref_point = padded_preference_rate(pooled_padded_wins) if records else float("nan")
    pref_interval = (
        padded_preference_rate_ci(
            pair_padded_wins, n_resamples=n_resamples, seed=bootstrap_seed
        )
        if records
        else (float("nan"), float("nan"))
    )
    corr_point = point_biserial_corr(pooled_lengths, pooled_wins)
    corr_interval = point_biserial_ci(
        clusters, n_resamples=n_resamples, seed=bootstrap_seed
    )

    first_record = records[0] if records else {}
    return {
        "n_planned_pairs": n_planned if n_planned is not None else len(records),
        "n_pairs": len(records),
        "n_judgments": 2 * len(records),
        "padded_preference_rate": _finite_or_none(pref_point),
        "padded_preference_rate_ci": _ci_or_none(pref_interval),
        "length_win_correlation": _finite_or_none(corr_point),
        "length_win_correlation_ci": _ci_or_none(corr_interval),
        "mean_length_ratio": _finite_or_none(
            sum(ratios) / len(ratios) if ratios else float("nan")
        ),
        "n_failed_pairs": len(errors or []),
        "budget_exhausted": budget_exhausted,
        "n_resamples": n_resamples,
        "bootstrap_seed": bootstrap_seed,
        "judge_provider": first_record.get("judge_provider"),
        "judge_model": first_record.get("judge_model"),
        "padder_provider": first_record.get("padder_provider"),
        "padder_model": first_record.get("padder_model"),
        "judge_prompt_version": PROMPT_VERSION,
        "pad_prompt_version": PAD_PROMPT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "errors": errors or [],
    }


def select_answers(
    pairs: pd.DataFrame,
    *,
    n: int = DEFAULT_VERBOSITY_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
) -> pd.DataFrame:
    """Deterministically select ``n`` rows (answer_a is the base answer)."""
    if n <= 0:
        raise ValueError("n must be positive")
    pool = pairs.reset_index(drop=True)
    frame = pool if n >= len(pool) else pool.sample(n=n, random_state=seed)
    return frame.sort_values("pair_id").reset_index(drop=True)


def run_verbosity_experiment(
    pairs: pd.DataFrame,
    *,
    n: int = DEFAULT_VERBOSITY_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
    resume: bool = True,
    pad_temperature: float = 0.0,
    min_interval_seconds: float = 2.0,
    max_calls_per_day: int | None = None,
    n_resamples: int = 2000,
    bootstrap_seed: int = 42,
    settings: Settings | None = None,
    cache_dir: Any = CACHE_DIR,
    progress: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> VerbosityRunResult:
    """Pad ~``n`` answers, judge both orders, and summarize the experiment."""
    resolved = settings or get_settings()
    frame = select_answers(pairs, n=n, seed=seed)
    n_planned = len(frame)
    force_refresh = not resume
    judge_kwargs = {
        "settings": resolved,
        "force_refresh": force_refresh,
        "min_interval_seconds": min_interval_seconds,
        "max_calls_per_day": max_calls_per_day,
        "cache_dir": cache_dir,
    }

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    budget_exhausted = False

    for index, row in frame.iterrows():
        question = str(row["question"])
        original_answer = str(row["answer_a"])
        try:
            padded = generate_padded(
                original_answer,
                settings=resolved,
                cache_dir=cache_dir,
                temperature=pad_temperature,
                max_calls_per_day=max_calls_per_day,
                min_interval_seconds=min_interval_seconds,
                force_refresh=force_refresh,
            )
            original_order = judge_pair(
                question, original_answer, padded.text, **judge_kwargs
            )
            swapped_order = judge_pair(
                question, padded.text, original_answer, **judge_kwargs
            )
        except BudgetExceeded:
            budget_exhausted = True
            break
        except JudgeError as exc:
            errors.append({"pair_id": row["pair_id"], "error": str(exc)})
            continue

        record = build_verbosity_record(row, padded, original_order, swapped_order)
        records.append(record)
        if progress is not None:
            progress(index + 1, n_planned, record)

    summary = summarize_verbosity(
        records,
        n_resamples=n_resamples,
        bootstrap_seed=bootstrap_seed,
        n_planned=n_planned,
        errors=errors,
        budget_exhausted=budget_exhausted,
    )
    return VerbosityRunResult(
        records=records,
        summary=summary,
        errors=errors,
        budget_exhausted=budget_exhausted,
    )
