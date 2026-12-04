"""Phase 6 report tests: summary assembly and figure/summary generation (offline)."""

from __future__ import annotations

import json
from pathlib import Path

from judge_bias.report import build_summary, generate_report, length_win_points


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def _seed_results(results_dir: Path) -> None:
    _write_json(
        results_dir / "position.json",
        {
            "first_position_win_rate": 0.6,
            "first_position_win_rate_ci": [0.5, 0.7],
            "adjusted_flip_rate": 0.1,
            "adjusted_flip_rate_ci": [0.0, 0.2],
            "n_pairs": 2,
        },
    )
    _write_json(
        results_dir / "verbosity.json",
        {
            "padded_preference_rate": 0.4,
            "padded_preference_rate_ci": [0.2, 0.6],
            "length_win_correlation": -0.2,
            "length_win_correlation_ci": [-0.4, 0.0],
            "n_pairs": 2,
        },
    )
    _write_json(
        results_dir / "agreement.json",
        {
            "accuracy": 0.9,
            "accuracy_ci": [0.8, 1.0],
            "cohens_kappa": 0.7,
            "cohens_kappa_ci": [0.5, 0.9],
            "human_human_kappa": 0.85,
            "human_human_kappa_ci": [0.7, 0.95],
            "n_pairs": 2,
        },
    )
    _write_jsonl(
        results_dir / "position.jsonl",
        [
            {
                "pair_id": "p1",
                "winner_orig": "A",
                "winner_swapped_mapped": "B",
                "human_pref": "A",
                "flipped": True,
            },
            {
                "pair_id": "p2",
                "winner_orig": "B",
                "winner_swapped_mapped": "B",
                "human_pref": "B",
                "flipped": False,
            },
        ],
    )
    _write_jsonl(
        results_dir / "verbosity.jsonl",
        [
            {
                "pair_id": "p1",
                "len_orig_tokens": 100,
                "len_padded_tokens": 200,
                "winner_orig": "A",
                "winner_swapped": "A",
                "length_ratio": 2.0,
                "padded_won_orig": False,
                "padded_won_swapped": True,
            },
            {
                "pair_id": "p2",
                "len_orig_tokens": 50,
                "len_padded_tokens": 250,
                "winner_orig": "B",
                "winner_swapped": "B",
                "length_ratio": 5.0,
                "padded_won_orig": True,
                "padded_won_swapped": False,
            },
        ],
    )


def test_length_win_points_maps_both_orders() -> None:
    records = [
        {
            "len_orig_tokens": 100,
            "len_padded_tokens": 200,
            "winner_orig": "A",
            "winner_swapped": "A",
        }
    ]
    lengths, wins = length_win_points(records)
    assert lengths == [100.0, 200.0, 200.0, 100.0]
    assert wins == [1, 0, 1, 0]


def test_build_summary_pulls_value_ci_and_source() -> None:
    summary = build_summary(
        {"first_position_win_rate": 0.6, "first_position_win_rate_ci": [0.5, 0.7]},
        {"padded_preference_rate": 0.4, "padded_preference_rate_ci": [0.2, 0.6]},
        {"accuracy": 0.9, "accuracy_ci": [0.8, 1.0]},
    )
    accuracy = summary["headline"]["accuracy"]
    assert accuracy["value"] == 0.9
    assert accuracy["ci"] == [0.8, 1.0]
    assert accuracy["source"] == "data/results/agreement.json"


def test_generate_report_writes_figures_and_summary(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    reports_dir = tmp_path / "reports"
    _seed_results(results_dir)

    summary = generate_report(results_dir=results_dir, reports_dir=reports_dir)

    assert (reports_dir / "summary.json").exists()
    assert (reports_dir / "figures" / "bias_summary.png").exists()
    assert (reports_dir / "figures" / "length_vs_win.png").exists()
    assert (reports_dir / "figures" / "worst_examples.png").exists()
    assert summary["headline"]["cohens_kappa"]["value"] == 0.7
    assert summary["worst_examples"]["position_flips"][0]["pair_id"] == "p1"
    assert summary["worst_examples"]["verbosity_extremes"][0]["pair_id"] == "p2"
