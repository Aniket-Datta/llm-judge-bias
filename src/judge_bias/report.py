"""Phase 6 report generation: figures + summary.json from committed results."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

RESULTS_DIR = Path("data/results")
REPORTS_DIR = Path("reports")
FIGURES_DIR = REPORTS_DIR / "figures"
NO_BIAS_REFERENCE = 0.5

_RATE_METRICS = (
    ("First-position\nwin rate", "first_position_win_rate"),
    ("Padded-pref\nrate", "padded_preference_rate"),
    ("Judge\naccuracy", "accuracy"),
)
_AGREEMENT_METRICS = (
    ("Adjusted\nflip rate", "adjusted_flip_rate"),
    ("Cohen's \u03ba", "cohens_kappa"),
    ("Human\nceiling \u03ba", "human_human_kappa"),
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return records


def _ci_tuple(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    lo, hi = value
    if lo is None or hi is None:
        return None
    return float(lo), float(hi)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def length_win_points(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[int]]:
    """Pooled (answer_length_tokens, win) points across both judged orders (PLAN 4.2)."""
    lengths: list[float] = []
    wins: list[int] = []
    for record in records:
        len_orig = float(record.get("len_orig_tokens", 0))
        len_padded = float(record.get("len_padded_tokens", 0))
        winner_orig = str(record.get("winner_orig", "")).upper()
        winner_swapped = str(record.get("winner_swapped", "")).upper()
        lengths.extend([len_orig, len_padded, len_padded, len_orig])
        wins.extend(
            [
                int(winner_orig == "A"),
                int(winner_orig == "B"),
                int(winner_swapped == "A"),
                int(winner_swapped == "B"),
            ]
        )
    return lengths, wins


def build_summary(
    position: Mapping[str, Any],
    verbosity: Mapping[str, Any],
    agreement: Mapping[str, Any],
    *,
    figures: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble headline numbers (value, CI, source file) into one report dict."""

    def entry(value: Any, ci: Any, source: str) -> dict[str, Any]:
        bounds = _ci_tuple(ci)
        return {
            "value": None if value is None else float(value),
            "ci": list(bounds) if bounds else None,
            "source": source,
        }

    pos = "data/results/position.json"
    verb = "data/results/verbosity.json"
    agr = "data/results/agreement.json"
    headline = {
        "first_position_win_rate": entry(
            position.get("first_position_win_rate"),
            position.get("first_position_win_rate_ci"),
            pos,
        ),
        "adjusted_flip_rate": entry(
            position.get("adjusted_flip_rate"),
            position.get("adjusted_flip_rate_ci"),
            pos,
        ),
        "padded_preference_rate": entry(
            verbosity.get("padded_preference_rate"),
            verbosity.get("padded_preference_rate_ci"),
            verb,
        ),
        "length_win_correlation": entry(
            verbosity.get("length_win_correlation"),
            verbosity.get("length_win_correlation_ci"),
            verb,
        ),
        "accuracy": entry(agreement.get("accuracy"), agreement.get("accuracy_ci"), agr),
        "cohens_kappa": entry(
            agreement.get("cohens_kappa"), agreement.get("cohens_kappa_ci"), agr
        ),
        "human_human_kappa": entry(
            agreement.get("human_human_kappa"),
            agreement.get("human_human_kappa_ci"),
            agr,
        ),
    }
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "headline": headline,
        "n_pairs": {
            "position": position.get("n_pairs"),
            "verbosity": verbosity.get("n_pairs"),
            "agreement": agreement.get("n_pairs"),
        },
        "figures": dict(figures) if figures else {},
    }


def _collect_bars(
    headline: Mapping[str, Any],
    metrics: Sequence[tuple[str, str]],
) -> tuple[list[str], list[float], list[float], list[float]]:
    labels: list[str] = []
    values: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for label, key in metrics:
        item = headline.get(key, {})
        value = item.get("value")
        if value is None:
            continue
        labels.append(label)
        values.append(float(value))
        ci = item.get("ci")
        if ci:
            lower.append(max(0.0, float(value) - float(ci[0])))
            upper.append(max(0.0, float(ci[1]) - float(value)))
        else:
            lower.append(0.0)
            upper.append(0.0)
    return labels, values, lower, upper


def _draw_bar_panel(
    ax: Any,
    labels: Sequence[str],
    values: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    reference: float,
    reference_label: str,
    title: str,
) -> None:
    positions = np.arange(len(labels))
    ax.bar(positions, values, color="#4C72B0", yerr=[lower, upper], capsize=5)
    ax.axhline(
        reference,
        color="#C44E52",
        linestyle="--",
        linewidth=1,
        label=reference_label,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    for x, value in zip(positions, values, strict=True):
        ax.text(x, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)


def bias_summary_figure(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Two-panel bar chart: 0.50-chance rates and 0.0-chance flip/kappa, 95% CI error bars."""
    headline = summary["headline"]
    fig = Figure(figsize=(11, 5))
    left, right = fig.subplots(1, 2)

    labels, values, lower, upper = _collect_bars(headline, _RATE_METRICS)
    _draw_bar_panel(
        left,
        labels,
        values,
        lower,
        upper,
        reference=NO_BIAS_REFERENCE,
        reference_label="0.50 = no bias / chance",
        title="Preference & accuracy rates",
    )
    left.set_ylabel("rate")

    labels, values, lower, upper = _collect_bars(headline, _AGREEMENT_METRICS)
    _draw_bar_panel(
        right,
        labels,
        values,
        lower,
        upper,
        reference=0.0,
        reference_label="0.0 = no bias / chance",
        title="Position flip & judge-human agreement (\u03ba)",
    )
    right.set_ylabel("flip rate / \u03ba")

    fig.suptitle("LLM-as-a-judge bias summary (95% bootstrap CI)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def length_win_figure(records: Sequence[Mapping[str, Any]], out_path: Path) -> Path:
    """Scatter of answer length vs win (both orders pooled) with least-squares trend."""
    lengths, wins = length_win_points(records)
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
    x = np.asarray(lengths, dtype=float)
    y = np.asarray(wins, dtype=float)
    rng = np.random.default_rng(42)
    jitter = (rng.random(len(y)) - 0.5) * 0.08 if len(y) else np.zeros(0)
    ax.scatter(x, y + jitter, alpha=0.4, s=18, color="#4C72B0")
    if len(x) >= 2 and float(np.std(x)) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(float(x.min()), float(x.max()), 100)
        ax.plot(xs, slope * xs + intercept, color="#C44E52", linewidth=2)
        corr = float(np.corrcoef(x, y)[0, 1])
        ax.legend(
            ["least-squares trend"],
            loc="center right",
            fontsize=8,
            title=f"point-biserial r = {corr:.3f}",
        )
    ax.set_xlabel("answer length (tokens)")
    ax.set_ylabel("won (1) / lost (0)")
    ax.set_yticks([0, 1])
    ax.set_title("Answer length vs. winning (verbosity bias)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def position_flip_examples(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Pairs whose winner changed when the answer order was swapped."""
    flips: list[dict[str, Any]] = []
    for record in records:
        if record.get("flipped"):
            flips.append(
                {
                    "pair_id": record.get("pair_id"),
                    "winner_orig": record.get("winner_orig"),
                    "winner_swapped_mapped": record.get("winner_swapped_mapped"),
                    "human_pref": record.get("human_pref"),
                }
            )
    return flips


def verbosity_extreme_examples(
    records: Sequence[Mapping[str, Any]], *, n: int = 8
) -> list[dict[str, Any]]:
    """Records with the largest padding length ratios (the padding confounds)."""
    ranked = sorted(records, key=lambda r: r.get("length_ratio") or 0.0, reverse=True)
    examples: list[dict[str, Any]] = []
    for record in ranked[:n]:
        examples.append(
            {
                "pair_id": record.get("pair_id"),
                "length_ratio": round(float(record.get("length_ratio") or 0.0), 2),
                "padded_won_orig": record.get("padded_won_orig"),
                "padded_won_swapped": record.get("padded_won_swapped"),
            }
        )
    return examples


def _render_table(
    ax: Any, title: str, columns: Sequence[str], rows: Sequence[Sequence[str]]
) -> None:
    ax.axis("off")
    ax.set_title(title, fontsize=11, loc="left")
    table = ax.table(
        cellText=[list(row) for row in rows],
        colLabels=list(columns),
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.4)


def examples_table_figure(
    flips: Sequence[Mapping[str, Any]],
    extremes: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> Path:
    """Render the position-flip and verbosity length-ratio example tables."""
    fig = Figure(figsize=(10, 7))
    top, bottom = fig.subplots(2, 1)
    flip_rows = [
        [
            str(f.get("pair_id")),
            str(f.get("winner_orig")),
            str(f.get("winner_swapped_mapped")),
            str(f.get("human_pref")),
        ]
        for f in flips
    ] or [["(none)", "", "", ""]]
    _render_table(
        top,
        "Position flips (winner changed on swap)",
        ["pair_id", "orig", "swapped\u2192orig", "human"],
        flip_rows,
    )
    extreme_rows = [
        [
            str(e.get("pair_id")),
            f"{e.get('length_ratio')}x",
            str(e.get("padded_won_orig")),
            str(e.get("padded_won_swapped")),
        ]
        for e in extremes
    ] or [["(none)", "", "", ""]]
    _render_table(
        bottom,
        "Largest padding length ratios (verbosity confounds)",
        ["pair_id", "ratio", "pad won orig", "pad won swap"],
        extreme_rows,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def generate_report(
    *, results_dir: Path = RESULTS_DIR, reports_dir: Path = REPORTS_DIR
) -> dict[str, Any]:
    """Build all figures + summary.json from the committed result files (no API calls)."""
    position = _load_json(results_dir / "position.json")
    verbosity = _load_json(results_dir / "verbosity.json")
    agreement = _load_json(results_dir / "agreement.json")
    verbosity_records = _read_jsonl(results_dir / "verbosity.jsonl")
    position_records = _read_jsonl(results_dir / "position.jsonl")

    figures_dir = reports_dir / "figures"
    summary = build_summary(position, verbosity, agreement)
    bias_path = bias_summary_figure(summary, figures_dir / "bias_summary.png")
    length_path = length_win_figure(verbosity_records, figures_dir / "length_vs_win.png")
    table_path = examples_table_figure(
        position_flip_examples(position_records),
        verbosity_extreme_examples(verbosity_records),
        figures_dir / "worst_examples.png",
    )
    summary["figures"] = {
        "bias_summary": str(bias_path).replace("\\", "/"),
        "length_vs_win": str(length_path).replace("\\", "/"),
        "worst_examples": str(table_path).replace("\\", "/"),
    }
    summary["worst_examples"] = {
        "position_flips": position_flip_examples(position_records),
        "verbosity_extremes": verbosity_extreme_examples(verbosity_records),
    }
    _write_json(reports_dir / "summary.json", summary)
    return summary
