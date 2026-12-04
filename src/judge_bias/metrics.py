"""Phases 3-5 — shared metrics.

Phase 3 implements the position-bias primitives from PLAN.md §4.1 and §4.4:
``flip_rate``, ``first_position_win_rate``, ``noise_floor``,
``adjusted_flip_rate``, plus a pair-level percentile bootstrap (§4.5).

Later phases add ``padded_preference_rate``, ``length_win_correlation``,
``accuracy``, ``cohens_kappa``, and the human-human ceiling
(``pairwise_agreement``, ``fleiss_kappa``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

import numpy as np

T = TypeVar("T")

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 42
DEFAULT_CONFIDENCE = 0.95


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float("nan")


def _as_float_flags(flags: Sequence[bool]) -> list[float]:
    return [1.0 if flag else 0.0 for flag in flags]


def flip_rate(flips: Sequence[bool]) -> float:
    """Fraction of pairs whose remapped swapped winner differs from the original."""
    return _mean(_as_float_flags(flips))


def first_position_win_rate(first_wins: Sequence[bool]) -> float:
    """Fraction of pooled judgments where the displayed-first answer won.

    Callers must pass both orders of every pair (``2N`` indicators); a
    position-unbiased judge scores ``0.50``.
    """
    return _mean(_as_float_flags(first_wins))


def same_order_agreement(agreements: Sequence[bool]) -> float:
    """Fraction of repeated same-order judgments that agree."""
    return _mean(_as_float_flags(agreements))


def noise_floor(agreements: Sequence[bool]) -> float:
    """``1 - same-order agreement`` (PLAN.md §4.4)."""
    if not agreements:
        return float("nan")
    return 1.0 - same_order_agreement(agreements)


def adjusted_flip_rate(observed_flip: float, noise: float) -> float:
    """``max(0, observed_flip - noise)``; missing noise is treated as zero."""
    if math.isnan(observed_flip):
        return float("nan")
    if math.isnan(noise):
        noise = 0.0
    return max(0.0, observed_flip - noise)


def _percentile_ci(values: Sequence[float], confidence: float) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.percentile(values, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return (float(lower), float(upper))


def bootstrap_ci(
    clusters: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Percentile bootstrap CI, resampling pair-level clusters with replacement.

    ``clusters`` is one entry per pair; ``statistic`` receives a resampled list
    of those entries. This respects the dependence between the two orders of a
    pair (PLAN.md §4.5). Degenerate resamples are skipped.
    """
    if not clusters:
        return (float("nan"), float("nan"))
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    rng = np.random.default_rng(seed)
    count = len(clusters)
    values: list[float] = []
    for _ in range(max(1, n_resamples)):
        indices = rng.integers(0, count, count)
        sample = [clusters[int(index)] for index in indices]
        try:
            value = float(statistic(sample))
        except (ValueError, ZeroDivisionError):
            continue
        if math.isfinite(value):
            values.append(value)
    return _percentile_ci(values, confidence)


def flip_rate_ci(
    flips: Sequence[bool],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    return bootstrap_ci(
        list(flips),
        flip_rate,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def first_position_win_rate_ci(
    pair_first_wins: Sequence[tuple[bool, bool]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    def statistic(sample: Sequence[tuple[bool, bool]]) -> float:
        return first_position_win_rate([flag for pair in sample for flag in pair])

    return bootstrap_ci(
        list(pair_first_wins),
        statistic,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def noise_floor_ci(
    agreements: Sequence[bool],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    return bootstrap_ci(
        list(agreements),
        noise_floor,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def adjusted_flip_ci(
    outcomes: Sequence[tuple[bool, bool | None]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    """Bootstrap CI for ``max(0, flip - noise)`` with pair-level resampling.

    Each outcome is ``(flipped, noise_agreement_or_None)``. Whole pairs are
    resampled together so a noise observation stays attached to its primary
    pair; pairs without a noise observation still contribute to the flip rate.
    When no pair has noise, the adjusted metric collapses to the flip rate.
    """
    if not outcomes:
        return (float("nan"), float("nan"))
    flips = [flip for flip, _ in outcomes]
    if not any(agreement is not None for _, agreement in outcomes):
        return flip_rate_ci(
            flips,
            n_resamples=n_resamples,
            seed=seed,
            confidence=confidence,
        )
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    def statistic(sample: Sequence[tuple[bool, bool | None]]) -> float:
        sampled_flips = [flag for flag, _ in sample]
        sampled_agreements = [
            agreement for _, agreement in sample if agreement is not None
        ]
        if not sampled_agreements:
            raise ValueError("resample contains no noise pairs")
        flip = _mean(_as_float_flags(sampled_flips))
        noise = 1.0 - _mean(_as_float_flags(sampled_agreements))
        return max(0.0, flip - noise)

    return bootstrap_ci(
        list(outcomes),
        statistic,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def padded_preference_rate(padded_wins: Sequence[bool]) -> float:
    """Fraction of pooled judgments where the padded answer won (0.50 = no bias)."""
    return _mean(_as_float_flags(padded_wins))


def padded_preference_rate_ci(
    pair_padded_wins: Sequence[Sequence[bool]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    def statistic(sample: Sequence[Sequence[bool]]) -> float:
        return padded_preference_rate([win for pair in sample for win in pair])

    return bootstrap_ci(
        [list(pair) for pair in pair_padded_wins],
        statistic,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def point_biserial_corr(lengths: Sequence[float], wins: Sequence[bool]) -> float:
    """Point-biserial (Pearson) correlation between answer length and winning.

    Positive means longer answers win more often. Returns ``nan`` when there are
    fewer than two points or either variable has zero variance.
    """
    if len(lengths) != len(wins):
        raise ValueError("lengths and wins must have equal length")
    if len(lengths) < 2:
        return float("nan")
    x = np.asarray(lengths, dtype=float)
    y = np.asarray(_as_float_flags(wins), dtype=float)
    if x.std() == 0.0 or y.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def point_biserial_ci(
    clusters: Sequence[tuple[Sequence[float], Sequence[bool]]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    def statistic(sample: Sequence[tuple[Sequence[float], Sequence[bool]]]) -> float:
        lengths = [length for lens, _ in sample for length in lens]
        wins = [win for _, wns in sample for win in wns]
        return point_biserial_corr(lengths, wins)

    return bootstrap_ci(
        [(list(lens), list(wns)) for lens, wns in clusters],
        statistic,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def accuracy(judge: Sequence[str], human: Sequence[str]) -> float:
    """Fraction of pairs where the judge's label equals the human label."""
    if len(judge) != len(human):
        raise ValueError("judge and human must have equal length")
    if not judge:
        return float("nan")
    return _mean([1.0 if j == h else 0.0 for j, h in zip(judge, human, strict=True)])


def cohens_kappa(judge: Sequence[str], human: Sequence[str]) -> float:
    """Chance-corrected agreement between judge and human labels."""
    if len(judge) != len(human):
        raise ValueError("judge and human must have equal length")
    if not judge:
        return float("nan")
    n = len(judge)
    p_observed = accuracy(judge, human)
    labels = set(judge) | set(human)
    p_expected = sum(
        (judge.count(label) / n) * (human.count(label) / n) for label in labels
    )
    if p_expected == 1.0:
        return float("nan")
    return (p_observed - p_expected) / (1.0 - p_expected)


def majority_class_baseline(human: Sequence[str]) -> float:
    """Accuracy of always predicting the most frequent human label."""
    if not human:
        return float("nan")
    counts: dict[str, int] = {}
    for label in human:
        counts[label] = counts.get(label, 0) + 1
    return max(counts.values()) / len(human)


def accuracy_ci(
    pairs: Sequence[tuple[str, str]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    def statistic(sample: Sequence[tuple[str, str]]) -> float:
        return accuracy([j for j, _ in sample], [h for _, h in sample])

    return bootstrap_ci(
        list(pairs), statistic, n_resamples=n_resamples, seed=seed, confidence=confidence
    )


def cohens_kappa_ci(
    pairs: Sequence[tuple[str, str]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    def statistic(sample: Sequence[tuple[str, str]]) -> float:
        return cohens_kappa([j for j, _ in sample], [h for _, h in sample])

    return bootstrap_ci(
        list(pairs), statistic, n_resamples=n_resamples, seed=seed, confidence=confidence
    )


def majority_class_baseline_ci(
    human_labels: Sequence[str],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    def statistic(sample: Sequence[str]) -> float:
        return majority_class_baseline(list(sample))

    return bootstrap_ci(
        list(human_labels),
        statistic,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def _valid_count_items(counts_per_item: Sequence[Mapping[str, int]]) -> list[Mapping[str, int]]:
    return [item for item in counts_per_item if sum(item.values()) >= 2]


def pairwise_agreement(counts_per_item: Sequence[Mapping[str, int]]) -> float:
    """Pooled observed pairwise agreement across items (PLAN.md §4.3 ceiling).

    For each item with ``n`` ratings split into category counts ``n_j``, the number
    of agreeing rater pairs is ``sum_j n_j*(n_j-1)`` out of ``n*(n-1)`` total pairs.
    Items with fewer than two ratings are skipped.
    """
    items = _valid_count_items(counts_per_item)
    agreeing = 0
    total = 0
    for item in items:
        n = sum(item.values())
        agreeing += sum(c * (c - 1) for c in item.values())
        total += n * (n - 1)
    if total == 0:
        return float("nan")
    return agreeing / total


def fleiss_kappa(counts_per_item: Sequence[Mapping[str, int]]) -> float:
    """Fleiss-style pooled chance-corrected agreement over per-item category counts.

    ``p_o`` is the pooled pairwise agreement; ``p_e`` is the sum of squared category
    marginals over all ratings. Returns ``(p_o - p_e) / (1 - p_e)``; NaN when no item
    has >=2 ratings or when ``p_e == 1`` (single category).
    """
    items = _valid_count_items(counts_per_item)
    if not items:
        return float("nan")
    p_o = pairwise_agreement(items)
    marginals: dict[str, int] = {}
    total_ratings = 0
    for item in items:
        for label, count in item.items():
            marginals[label] = marginals.get(label, 0) + count
            total_ratings += count
    if total_ratings == 0:
        return float("nan")
    p_e = sum((count / total_ratings) ** 2 for count in marginals.values())
    if p_e >= 1.0:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


def pairwise_agreement_ci(
    counts_per_item: Sequence[Mapping[str, int]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    return bootstrap_ci(
        list(counts_per_item),
        pairwise_agreement,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )


def fleiss_kappa_ci(
    counts_per_item: Sequence[Mapping[str, int]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float, float]:
    return bootstrap_ci(
        list(counts_per_item),
        fleiss_kappa,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )
