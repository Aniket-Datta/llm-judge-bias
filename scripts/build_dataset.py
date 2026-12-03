"""Build ``data/processed/pairs.csv`` from MT-Bench human judgments (Phase 1).

Pipeline:
1. Download the raw human-judgment parquet (cached in ``data/raw``).
2. Aggregate per-annotator votes into one label per turn-1 pair.
3. Apply the feasibility gate (>= 100 usable non-tie pairs).
4. Write the usable pairs and a full audit CSV (with ties/splits).
5. Draw the fixed, seeded experiment sample and write it.

Run from the repository root::

    python scripts/build_dataset.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from judge_bias.data import (
    DEFAULT_MIN_VOTES,
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    PROCESSED_DIR,
    aggregate_turn1,
    download_raw,
    feasibility_report,
    load_human,
    sample_pairs,
    select_usable,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-votes",
        type=int,
        default=DEFAULT_MIN_VOTES,
        help="Minimum annotator votes per pair (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROCESSED_DIR / "pairs.csv",
        help="Usable-pairs output CSV (default: %(default)s)",
    )
    parser.add_argument(
        "--audit-out",
        type=Path,
        default=PROCESSED_DIR / "all_turn1_pairs.csv",
        help="Full aggregated audit CSV, ties included (default: %(default)s)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Experiment sample size (default: %(default)s)",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Random seed for sampling (default: %(default)s)",
    )
    parser.add_argument(
        "--sample-out",
        type=Path,
        default=None,
        help="Sample output CSV (default: data/processed/sample_<size>.csv)",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download the raw parquet even if cached",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.sample_size <= 0:
        print("[sample] FAILED: --sample-size must be positive", file=sys.stderr)
        return 1

    raw_path = download_raw(force=args.force_download)
    print(f"[data] raw parquet: {raw_path} ({raw_path.stat().st_size:,} bytes)")

    raw = load_human(raw_path)
    print(f"[data] loaded {len(raw):,} human-judgment rows")

    aggregated = aggregate_turn1(raw)
    usable = select_usable(aggregated, min_votes=args.min_votes)
    report = feasibility_report(aggregated, usable, min_votes=args.min_votes)

    print(f"[feasibility] total turn-1 pairs: {report['total_turn1_pairs']}")
    print(f"[feasibility] label counts: {report['label_counts']}")
    print(f"[feasibility] non-tie (any vote count): {report['non_tie_all']}")
    print(
        f"[feasibility] usable (>={args.min_votes} votes, non-tie, non-empty): "
        f"{report['usable_pairs']}"
    )
    print(f"[feasibility] usable unique questions: {report['usable_questions']}")
    print(f"[feasibility] usable model pairs: {report['usable_model_pairs']}")

    if not report["passed"]:
        print(
            f"[feasibility] FAILED: need >= {report['min_required']} usable pairs; "
            f"got {report['usable_pairs']}",
            file=sys.stderr,
        )
        return 1

    sample_out = args.sample_out or PROCESSED_DIR / f"sample_{args.sample_size}.csv"
    try:
        sampled = sample_pairs(usable, n=args.sample_size, seed=args.sample_seed)
    except ValueError as exc:
        print(f"[sample] FAILED: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    sample_out.parent.mkdir(parents=True, exist_ok=True)
    usable.to_csv(args.out, index=False)
    aggregated.to_csv(args.audit_out, index=False)
    sampled.to_csv(sample_out, index=False)

    print(f"[write] {len(usable)} usable pairs -> {args.out}")
    print(f"[write] {len(aggregated)} aggregated turn-1 pairs (incl. ties) -> {args.audit_out}")
    print(f"[write] {len(sampled)} sample pairs (seed {args.sample_seed}) -> {sample_out}")
    print("[gate] PASSED - proceeding to Phase 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
