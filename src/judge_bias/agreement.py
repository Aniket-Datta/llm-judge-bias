"""Phase 5 - human-agreement experiment.

Using original-order verdicts only (PLAN.md 4.3), compute accuracy, Cohen's
kappa vs. the human preference label, and the majority-class baseline - each
with a bootstrap 95% CI (4.5). Consumes the cached order-1 verdicts in
``data/results/position.jsonl``; no API calls.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from judge_bias.metrics import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    accuracy,
    accuracy_ci,
    cohens_kappa,
    cohens_kappa_ci,
    fleiss_kappa,
    fleiss_kappa_ci,
    majority_class_baseline,
    majority_class_baseline_ci,
    pairwise_agreement,
    pairwise_agreement_ci,
)

_VALID_LABELS = {"A", "B"}
_VOTE_TO_LABEL = {"model_a": "A", "model_b": "B", "tie": "tie"}


def _finite_or_none(value: float) -> float | None:
    return value if isinstance(value, float) and math.isfinite(value) else None


def _ci_or_none(ci: tuple[float, float]) -> list[float] | None:
    lo, hi = ci
    if math.isfinite(lo) and math.isfinite(hi):
        return [lo, hi]
    return None


def extract_labels(
    records: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Return (judge_order1, human) label pairs for usable records.

    The judge's original-order verdict is ``winner_orig`` and the human label is
    ``human_pref``; both must be in {A, B} (ties were dropped upstream).
    """
    pairs: list[tuple[str, str]] = []
    for record in records:
        judge = str(record.get("winner_orig", "")).upper()
        human = str(record.get("human_pref", "")).upper()
        if judge in _VALID_LABELS and human in _VALID_LABELS:
            pairs.append((judge, human))
    return pairs


def _provenance(records: Sequence[Mapping[str, Any]]) -> dict[str, str | None]:
    first = records[0] if records else {}
    return {
        "judge_provider": first.get("provider"),
        "judge_model": first.get("model"),
        "judge_prompt_version": first.get("prompt_version"),
    }


def summarize_agreement(
    records: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    bootstrap_seed: int = DEFAULT_SEED,
    source: str | None = None,
    human_votes: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    label_pairs = extract_labels(records)
    judge = [j for j, _ in label_pairs]
    human = [h for _, h in label_pairs]

    acc = accuracy(judge, human)
    kappa = cohens_kappa(judge, human)
    baseline = majority_class_baseline(human)
    majority_label = _majority_label(human)

    acc_ci = accuracy_ci(label_pairs, n_resamples=n_resamples, seed=bootstrap_seed)
    kappa_ci = cohens_kappa_ci(label_pairs, n_resamples=n_resamples, seed=bootstrap_seed)
    baseline_ci = majority_class_baseline_ci(
        human, n_resamples=n_resamples, seed=bootstrap_seed
    )

    summary: dict[str, Any] = {
        "n_pairs": len(label_pairs),
        "accuracy": _finite_or_none(acc),
        "accuracy_ci": _ci_or_none(acc_ci),
        "cohens_kappa": _finite_or_none(kappa),
        "cohens_kappa_ci": _ci_or_none(kappa_ci),
        "majority_class_baseline": _finite_or_none(baseline),
        "majority_class_baseline_ci": _ci_or_none(baseline_ci),
        "majority_class_label": majority_label,
        "human_human_kappa": None,
        "n_resamples": n_resamples,
        "bootstrap_seed": bootstrap_seed,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    summary.update(_provenance(records))

    if human_votes is not None:
        ceiling = _human_human(
            records, human_votes, n_resamples=n_resamples, bootstrap_seed=bootstrap_seed
        )
        if ceiling is not None:
            summary["human_human_kappa"] = ceiling["binary_drop_tie"]["kappa"]
            summary["human_human_kappa_ci"] = ceiling["binary_drop_tie"]["kappa_ci"]
            summary["human_human_pairwise_agreement"] = ceiling["binary_drop_tie"][
                "pairwise_agreement"
            ]
            summary["human_human"] = ceiling

    if source is not None:
        summary["source"] = source
    return summary


def _vote_counts(
    records: Sequence[Mapping[str, Any]],
    human_votes: Mapping[str, Mapping[str, int]],
) -> list[dict[str, int]]:
    counts: list[dict[str, int]] = []
    for record in records:
        pair_id = record.get("pair_id")
        raw = human_votes.get(pair_id) if pair_id is not None else None
        if not raw:
            continue
        mapped: dict[str, int] = {}
        for vote, n in raw.items():
            label = _VOTE_TO_LABEL.get(str(vote), str(vote))
            mapped[label] = mapped.get(label, 0) + int(n)
        counts.append(mapped)
    return counts


def _human_human(
    records: Sequence[Mapping[str, Any]],
    human_votes: Mapping[str, Mapping[str, int]],
    *,
    n_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any] | None:
    all_counts = _vote_counts(records, human_votes)
    if not all_counts:
        return None
    binary_counts = [
        {label: n for label, n in item.items() if label in _VALID_LABELS}
        for item in all_counts
    ]

    def block(counts: Sequence[Mapping[str, int]]) -> dict[str, Any]:
        return {
            "kappa": _finite_or_none(fleiss_kappa(counts)),
            "kappa_ci": _ci_or_none(
                fleiss_kappa_ci(counts, n_resamples=n_resamples, seed=bootstrap_seed)
            ),
            "pairwise_agreement": _finite_or_none(pairwise_agreement(counts)),
            "pairwise_agreement_ci": _ci_or_none(
                pairwise_agreement_ci(counts, n_resamples=n_resamples, seed=bootstrap_seed)
            ),
        }

    return {
        "method": (
            "Fleiss-style pooled chance-corrected agreement over committed per-item "
            "vote counts (pairs.csv votes_json); no stable annotator IDs in MT-Bench."
        ),
        "n_items": len(all_counts),
        "binary_drop_tie": block(binary_counts),
        "all_categories": block(all_counts),
    }


def _majority_label(human: Sequence[str]) -> str | None:
    if not human:
        return None
    counts: dict[str, int] = {}
    for label in human:
        counts[label] = counts.get(label, 0) + 1
    return max(counts, key=lambda label: counts[label])
