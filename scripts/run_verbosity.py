"""Run the verbosity-bias experiment (Phase 4).

Pads ~50 answers with a model that differs from the judge, judges every
``(original, padded)`` pair in both orders, writes per-answer records to
``data/results/verbosity.jsonl`` and the aggregate summary to
``data/results/verbosity.json``. Re-runs are cache-only by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from judge_bias.data import PROCESSED_DIR
from judge_bias.harness import daily_calls_used
from judge_bias.verbosity import run_verbosity_experiment

RESULTS_DIR = Path("data/results")
DEFAULT_OUT = RESULTS_DIR / "verbosity.jsonl"
DEFAULT_SUMMARY_OUT = RESULTS_DIR / "verbosity.json"


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _format(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _format_ci(interval: Any) -> str:
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        return "n/a"
    return f"[{_format(interval[0])}, {_format(interval[1])}]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        type=Path,
        default=PROCESSED_DIR / "pairs.csv",
        help="pairs CSV (default: data/processed/pairs.csv)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="per-answer JSONL output (default: data/results/verbosity.jsonl)",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=DEFAULT_SUMMARY_OUT,
        help="summary JSON output (default: data/results/verbosity.json)",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=50,
        help="number of answers to pad and judge (default 50)",
    )
    parser.add_argument("--seed", type=int, default=42, help="answer-sample seed")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use the cache when available (default); --no-resume forces live calls",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=2.0,
        help="seconds between live calls (default 2.0)",
    )
    parser.add_argument(
        "--max-calls-per-day",
        type=int,
        default=None,
        help="override MAX_CALLS_PER_DAY; 0 means unlimited",
    )
    parser.add_argument(
        "--pad-temperature",
        type=float,
        default=0.0,
        help="temperature for the padding generator (default 0.0)",
    )
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=2000, help="bootstrap iterations"
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="bootstrap seed")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.limit <= 0:
        print("[verbosity] FAILED: --limit must be positive", file=sys.stderr)
        return 1
    if args.min_interval < 0:
        print("[verbosity] FAILED: --min-interval must be non-negative", file=sys.stderr)
        return 1
    if args.bootstrap_resamples <= 0:
        print("[verbosity] FAILED: --bootstrap-resamples must be positive", file=sys.stderr)
        return 1
    if not args.pairs.exists():
        print(f"[verbosity] FAILED: pairs not found: {args.pairs}", file=sys.stderr)
        return 1

    try:
        pairs = pd.read_csv(args.pairs)
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        print(f"[verbosity] FAILED: could not read {args.pairs}: {exc}", file=sys.stderr)
        return 1

    required = {"pair_id", "question_id", "model_a", "question", "answer_a"}
    missing = required.difference(pairs.columns)
    if missing:
        print(f"[verbosity] FAILED: missing columns: {sorted(missing)}", file=sys.stderr)
        return 1

    try:
        result = run_verbosity_experiment(
            pairs,
            n=args.limit,
            seed=args.seed,
            resume=args.resume,
            pad_temperature=args.pad_temperature,
            min_interval_seconds=args.min_interval,
            max_calls_per_day=args.max_calls_per_day,
            n_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            progress=lambda done, total, record: print(
                f"[verbosity] {done}/{total} {record['pair_id']} "
                f"orig={record['winner_orig']} swapped={record['winner_swapped']} "
                f"ratio={_format(record['length_ratio'], 2)}"
            ),
        )
    except ValueError as exc:
        print(f"[verbosity] FAILED: {exc}", file=sys.stderr)
        return 1

    records = sorted(result.records, key=lambda record: str(record["pair_id"]))
    _write_jsonl(args.out, records)

    summary = dict(result.summary)
    summary["n_records_in_file"] = len(records)
    summary["out_path"] = str(args.out)
    summary["summary_path"] = str(args.summary_out)
    summary["resume"] = args.resume
    summary["daily_calls_used_after"] = daily_calls_used()
    _write_json(args.summary_out, summary)

    print(
        f"[verbosity] pairs={summary['n_pairs']}/{summary['n_planned_pairs']} "
        f"judgments={summary['n_judgments']}"
    )
    print(
        f"[verbosity] padded-preference rate={_format(summary['padded_preference_rate'])} "
        f"CI {_format_ci(summary['padded_preference_rate_ci'])}"
    )
    print(
        f"[verbosity] length-win correlation={_format(summary['length_win_correlation'])} "
        f"CI {_format_ci(summary['length_win_correlation_ci'])}"
    )
    print(f"[verbosity] mean length ratio={_format(summary['mean_length_ratio'])}")
    print(
        f"[verbosity] failures={summary['n_failed_pairs']} "
        f"budget_exhausted={summary['budget_exhausted']} "
        f"daily_calls={summary['daily_calls_used_after']}"
    )
    print(f"[write] {args.out}")
    print(f"[write] {args.summary_out}")

    if result.budget_exhausted:
        return 2
    if result.errors:
        print(
            "[verbosity] INCOMPLETE: some answers failed; re-run to resume cached work",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
