"""Repair the seeded experiment sample so it contains independent pairs only.

The MT-Bench human-judgment source contains both orientations for some model
pairs.  The original seeded sample accidentally included four such mirrored
rows, leaving only 96 independent canonical groups.  This script:

1. keeps the lexicographically smallest ``pair_id`` per canonical group;
2. fills the sample back up to ``--target`` with deterministic missing groups;
3. pins the existing noise subset to ``data/processed/noise_20.csv`` so the
   already-cached noise judgments can be reused;
4. writes the repaired sample in ``pair_id`` order.

It does not call any API.  Run ``scripts/run_position.py`` afterwards with
``--noise-pairs data/processed/noise_20.csv`` to make the eight missing primary
judgments and rebuild the results.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd

from judge_bias.data import (
    DEFAULT_SAMPLE_SEED,
    DEFAULT_SAMPLE_SIZE,
    PROCESSED_DIR,
    canonical_group_count,
    canonical_pair_key,
    dedupe_canonical,
)

REQUIRED_COLUMNS = {"pair_id", "question_id", "model_a", "model_b"}


def _canonical_keys(df: pd.DataFrame) -> list[tuple[int, str, str]]:
    return [
        canonical_pair_key(question_id, model_a, model_b)
        for question_id, model_a, model_b in zip(
            df["question_id"], df["model_a"], df["model_b"], strict=True
        )
    ]


def _validate_columns(df: pd.DataFrame, name: str) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _pin_noise_ids(
    sample: pd.DataFrame,
    deduped: pd.DataFrame,
    requested_ids: list[str],
    *,
    noise_size: int,
    seed: int,
) -> pd.DataFrame:
    sample_by_id = {
        str(pair_id): row
        for pair_id, row in zip(
            sample["pair_id"], sample.to_dict(orient="records"), strict=True
        )
    }
    deduped_by_id = {
        str(pair_id): row
        for pair_id, row in zip(
            deduped["pair_id"], deduped.to_dict(orient="records"), strict=True
        )
    }
    representative_by_key = {
        canonical_pair_key(row["question_id"], row["model_a"], row["model_b"]): pair_id
        for pair_id, row in deduped_by_id.items()
    }

    selected: list[str] = []
    for requested in requested_ids:
        pair_id = str(requested)
        if pair_id in deduped_by_id:
            selected.append(pair_id)
            continue
        row = sample_by_id.get(pair_id)
        if row is None:
            raise ValueError(f"pinned noise pair_id is absent from the sample: {pair_id}")
        key = canonical_pair_key(row["question_id"], row["model_a"], row["model_b"])
        representative = representative_by_key.get(key)
        if representative is None:
            raise ValueError(
                f"pinned noise pair_id has no retained canonical representative: {pair_id}"
            )
        selected.append(representative)

    selected = list(dict.fromkeys(selected))
    if len(selected) > noise_size:
        selected = sorted(selected)[:noise_size]
    remaining = [
        pair_id for pair_id in sorted(deduped_by_id) if pair_id not in set(selected)
    ]
    shortfall = noise_size - len(selected)
    if shortfall > 0:
        if shortfall > len(remaining):
            raise ValueError("not enough deduped pairs to fill the requested noise subset")
        selected.extend(random.Random(seed).sample(remaining, shortfall))

    selected = sorted(set(selected))
    noise = deduped[deduped["pair_id"].astype(str).isin(selected)]
    noise = noise.sort_values("pair_id").reset_index(drop=True)
    if len(noise) != noise_size:
        raise ValueError(
            f"pinned noise subset has {len(noise)} rows, expected {noise_size}"
        )
    return noise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, default=PROCESSED_DIR / "sample_100.csv")
    parser.add_argument("--pairs", type=Path, default=PROCESSED_DIR / "pairs.csv")
    parser.add_argument(
        "--noise-out", type=Path, default=PROCESSED_DIR / "noise_20.csv"
    )
    parser.add_argument("--target", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--noise-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    parser.add_argument(
        "--backup",
        type=Path,
        default=None,
        help="optional path to copy the pre-repair sample before overwriting",
    )
    args = parser.parse_args(argv)

    sample = pd.read_csv(args.sample)
    pairs = pd.read_csv(args.pairs)
    _validate_columns(sample, "sample")
    _validate_columns(pairs, "pairs")

    if sample["pair_id"].duplicated().any():
        raise ValueError("sample already contains duplicate pair_id values")
    if pairs["pair_id"].duplicated().any():
        raise ValueError("pairs.csv contains duplicate pair_id values")
    if args.target <= 0 or args.target > canonical_group_count(pairs):
        raise ValueError(
            f"target must be between 1 and {canonical_group_count(pairs)} "
            "independent canonical groups"
        )
    if args.noise_size <= 0 or args.noise_size > len(sample):
        raise ValueError("noise-size must be positive and no larger than the sample")

    requested_noise_ids: list[str] = []
    if args.noise_out.exists():
        existing_noise = pd.read_csv(args.noise_out)
        if "pair_id" not in existing_noise.columns:
            raise ValueError(f"{args.noise_out} has no pair_id column")
        requested_noise_ids = existing_noise["pair_id"].astype(str).tolist()
        if len(set(requested_noise_ids)) != len(requested_noise_ids):
            raise ValueError(f"{args.noise_out} contains duplicate pair_id values")
    if not requested_noise_ids:
        seeded_noise = sample.sample(n=args.noise_size, random_state=args.seed)
        requested_noise_ids = seeded_noise["pair_id"].astype(str).tolist()

    deduped = dedupe_canonical(sample)
    noise = _pin_noise_ids(
        sample,
        deduped,
        requested_noise_ids,
        noise_size=args.noise_size,
        seed=args.seed,
    )
    if noise["pair_id"].duplicated().any():
        raise ValueError("noise subset contains duplicate pair_id values")
    if len(set(_canonical_keys(noise))) != len(noise):
        raise ValueError("noise subset contains mirrored canonical duplicates")
    current_keys = set(_canonical_keys(deduped))
    pair_keys = set(_canonical_keys(pairs))
    missing_keys = sorted(pair_keys - current_keys)
    needed = args.target - len(deduped)
    if needed < 0:
        raise ValueError(
            f"sample has {len(deduped)} canonical groups, more than target {args.target}"
        )
    if needed > len(missing_keys):
        raise ValueError(
            f"need {needed} new groups but only {len(missing_keys)} are missing"
        )

    rng = random.Random(args.seed)
    selected_keys = rng.sample(missing_keys, needed)

    # Build a lookup once so each selected group contributes exactly one row.
    pairs_keyed = pairs.copy()
    pairs_keyed["_canonical_key"] = _canonical_keys(pairs_keyed)
    selected_rows = []
    for key in selected_keys:
        group = pairs_keyed[pairs_keyed["_canonical_key"] == key]
        if group.empty:
            raise ValueError(f"selected canonical group is absent from pairs.csv: {key}")
        selected_rows.append(
            group.sort_values("pair_id").iloc[0].drop(labels=["_canonical_key"])
        )

    repaired = pd.concat(
        [deduped, pd.DataFrame(selected_rows)], ignore_index=True
    ).sort_values("pair_id")
    repaired = repaired.reset_index(drop=True)

    if len(repaired) != args.target:
        raise ValueError(f"repaired sample has {len(repaired)} rows, expected {args.target}")
    if repaired["pair_id"].duplicated().any():
        raise ValueError("repaired sample contains duplicate pair_id values")
    if canonical_group_count(repaired) != args.target:
        raise ValueError("repaired sample does not contain one row per canonical group")

    noise_ids = set(noise["pair_id"])
    repaired_ids = set(repaired["pair_id"])
    missing_noise = noise_ids - repaired_ids
    if missing_noise:
        raise ValueError(
            "pinned noise pairs are not all in the repaired sample: "
            f"{sorted(missing_noise)}"
        )

    if args.backup is not None:
        args.backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.sample, args.backup)

    repaired.to_csv(args.sample, index=False)
    noise[["pair_id"]].to_csv(args.noise_out, index=False)

    report = {
        "sample": str(args.sample),
        "noise_out": str(args.noise_out),
        "before_rows": int(len(sample)),
        "before_canonical_groups": int(len(current_keys)),
        "duplicate_groups_removed": int(len(sample) - len(deduped)),
        "new_groups_added": int(needed),
        "new_pair_ids": [str(row["pair_id"]) for row in selected_rows],
        "after_rows": int(len(repaired)),
        "after_canonical_groups": int(canonical_group_count(repaired)),
        "noise_rows": int(len(noise)),
        "noise_pair_ids": [str(pair_id) for pair_id in noise["pair_id"]],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
