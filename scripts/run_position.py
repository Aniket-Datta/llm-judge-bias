"""Run the position-bias experiment (Phase 3).

Judges every sampled pair in both orders, runs the same-order noise subset,
writes per-pair verdicts to ``data/results/position.jsonl`` and the aggregate
summary to ``data/results/position.json``. Re-runs are cache-only by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from judge_bias.data import PROCESSED_DIR
from judge_bias.harness import daily_calls_used
from judge_bias.position import run_position_experiment

RESULTS_DIR = Path("data/results")
DEFAULT_OUT = RESULTS_DIR / "position.jsonl"
DEFAULT_SUMMARY_OUT = RESULTS_DIR / "position.json"
DEFAULT_NOISE_OUT = RESULTS_DIR / "position_noise.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("pair_id"):
            records.append(payload)
    return records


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


def _merge_records(
    existing: list[dict[str, Any]],
    new: list[dict[str, Any]],
    *,
    allowed_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Merge by ``pair_id``; new verdicts win, output is sorted by ``pair_id``."""
    allowed = {str(pair_id) for pair_id in allowed_ids} if allowed_ids is not None else None
    merged: dict[str, dict[str, Any]] = {
        record["pair_id"]: record
        for record in existing
        if record.get("pair_id") and (allowed is None or str(record["pair_id"]) in allowed)
    }
    for record in new:
        merged[record["pair_id"]] = record
    return [merged[pair_id] for pair_id in sorted(merged)]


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
        "--sample",
        type=Path,
        default=PROCESSED_DIR / "sample_100.csv",
        help="sample CSV (default: data/processed/sample_100.csv)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="per-pair JSONL output (default: data/results/position.jsonl)",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=DEFAULT_SUMMARY_OUT,
        help="summary JSON output (default: data/results/position.json)",
    )
    parser.add_argument(
        "--noise-out",
        type=Path,
        default=DEFAULT_NOISE_OUT,
        help="per-pair noise JSONL output (default: data/results/position_noise.jsonl)",
    )
    parser.add_argument("--limit", type=int, default=None, help="max pairs (smoke runs)")
    parser.add_argument(
        "--noise-size", type=int, default=20, help="pairs for the noise floor (default 20)"
    )
    parser.add_argument("--noise-seed", type=int, default=42, help="noise subset seed")
    parser.add_argument(
        "--noise-pairs",
        type=Path,
        default=None,
        help="CSV with a pair_id column pinning the noise subset (e.g. noise_20.csv)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use the verdict cache when available (default); --no-resume forces live calls",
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
        "--bootstrap-resamples", type=int, default=2000, help="bootstrap iterations"
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="bootstrap seed")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.limit is not None and args.limit <= 0:
        print("[position] FAILED: --limit must be positive", file=sys.stderr)
        return 1
    if args.noise_size < 0:
        print("[position] FAILED: --noise-size must be non-negative", file=sys.stderr)
        return 1
    if args.min_interval < 0:
        print("[position] FAILED: --min-interval must be non-negative", file=sys.stderr)
        return 1
    if args.bootstrap_resamples <= 0:
        print("[position] FAILED: --bootstrap-resamples must be positive", file=sys.stderr)
        return 1
    if not args.sample.exists():
        print(f"[position] FAILED: sample not found: {args.sample}", file=sys.stderr)
        return 1

    try:
        sample = pd.read_csv(args.sample)
    except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
        print(f"[position] FAILED: could not read {args.sample}: {exc}", file=sys.stderr)
        return 1

    required = {"pair_id", "question", "answer_a", "answer_b"}
    missing = required.difference(sample.columns)
    if missing:
        print(f"[position] FAILED: missing columns: {sorted(missing)}", file=sys.stderr)
        return 1

    noise_pair_ids: list[str] | None = None
    if args.noise_pairs is not None:
        if not args.noise_pairs.exists():
            print(
                f"[position] FAILED: noise pairs file not found: {args.noise_pairs}",
                file=sys.stderr,
            )
            return 1
        try:
            noise_pins = pd.read_csv(args.noise_pairs)
        except Exception as exc:  # noqa: BLE001 - surface a clean CLI error
            print(
                f"[position] FAILED: could not read {args.noise_pairs}: {exc}",
                file=sys.stderr,
            )
            return 1
        if "pair_id" not in noise_pins.columns:
            print(
                f"[position] FAILED: {args.noise_pairs} has no pair_id column",
                file=sys.stderr,
            )
            return 1
        noise_pair_ids = noise_pins["pair_id"].astype(str).tolist()
        if not noise_pair_ids:
            print(
                f"[position] FAILED: {args.noise_pairs} contains no pair_id values",
                file=sys.stderr,
            )
            return 1
        if len(set(noise_pair_ids)) != len(noise_pair_ids):
            print(
                f"[position] FAILED: {args.noise_pairs} contains duplicate pair_id values",
                file=sys.stderr,
            )
            return 1

    existing = _read_jsonl(args.out)
    allowed_ids = (
        sample.head(args.limit)["pair_id"].astype(str).tolist()
        if args.limit is not None
        else sample["pair_id"].astype(str).tolist()
    )

    try:
        result = run_position_experiment(
            sample,
            limit=args.limit,
            noise_size=args.noise_size,
            noise_seed=args.noise_seed,
            noise_pair_ids=noise_pair_ids,
            resume=args.resume,
            min_interval_seconds=args.min_interval,
            max_calls_per_day=args.max_calls_per_day,
            n_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.bootstrap_seed,
            progress=lambda done, total, record: print(
                f"[position] {done}/{total} {record['pair_id']} "
                f"orig={record['winner_orig']} swapped={record['winner_swapped']} "
                f"mapped={record['winner_swapped_mapped']} flip={record['flipped']}"
            ),
            noise_progress=lambda done, total, record: print(
                f"[noise] {done}/{total} {record['pair_id']} "
                f"run1={record['winner_run1']} run2={record['winner_run2']} "
                f"agree={record['agree']}"
            ),
        )
    except ValueError as exc:
        print(f"[position] FAILED: {exc}", file=sys.stderr)
        return 1

    merged = _merge_records(existing, result.records, allowed_ids=allowed_ids)
    _write_jsonl(args.out, merged)
    _write_jsonl(args.noise_out, result.noise_records)

    summary = dict(result.summary)
    summary["n_records_in_file"] = len(merged)
    summary["out_path"] = str(args.out)
    summary["summary_path"] = str(args.summary_out)
    summary["noise_records_path"] = str(args.noise_out)
    summary["n_noise_records_in_file"] = len(result.noise_records)
    summary["resume"] = args.resume
    summary["daily_calls_used_after"] = daily_calls_used()
    _write_json(args.summary_out, summary)

    print(
        f"[position] pairs={summary['n_pairs']}/{summary['n_planned_pairs']} "
        f"judgments={summary['n_judgments']}"
    )
    print(
        f"[position] flip rate={_format(summary['flip_rate'])} "
        f"CI {_format_ci(summary['flip_rate_ci'])}"
    )
    print(
        f"[position] first-position win rate={_format(summary['first_position_win_rate'])} "
        f"CI {_format_ci(summary['first_position_win_rate_ci'])}"
    )
    print(
        f"[position] noise floor={_format(summary['noise_floor'])} "
        f"(same-order agreement={_format(summary['same_order_agreement'])}) "
        f"CI {_format_ci(summary['noise_floor_ci'])}"
    )
    print(
        f"[position] adjusted flip={_format(summary['adjusted_flip_rate'])} "
        f"CI {_format_ci(summary['adjusted_flip_rate_ci'])}"
    )
    print(
        f"[position] failures={summary['n_failed_pairs']} "
        f"noise_failures={summary['n_noise_failed_pairs']} "
        f"budget_exhausted={summary['budget_exhausted']} "
        f"daily_calls={summary['daily_calls_used_after']}"
    )
    print(f"[write] {args.out}")
    print(f"[write] {args.summary_out}")
    print(f"[write] {args.noise_out}")

    if result.budget_exhausted:
        return 2
    if result.errors or result.noise_errors:
        print(
            "[position] INCOMPLETE: some pairs failed; re-run to resume cached pairs",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
