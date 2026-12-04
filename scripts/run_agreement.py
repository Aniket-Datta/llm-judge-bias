"""Run the human-agreement experiment -> data/results/agreement.json (Phase 5).

Recomputes accuracy, Cohen's kappa, and the majority-class baseline (each with a
bootstrap 95% CI) from the cached original-order verdicts in position.jsonl.
No API calls and no budget consumption.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from judge_bias.agreement import summarize_agreement
from judge_bias.harness import daily_calls_used

RESULTS_DIR = Path("data/results")
PROCESSED_DIR = Path("data/processed")
_REQUIRED_KEYS = ("winner_orig", "human_pref", "provider", "model", "prompt_version")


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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _format_ci(ci: Any) -> str:
    if not ci:
        return "n/a"
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _load_votes(path: Path, pair_ids: set[str]) -> dict[str, dict[str, int]]:
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if "pair_id" not in frame.columns or "votes_json" not in frame.columns:
        return {}
    votes: dict[str, dict[str, int]] = {}
    for pair_id, raw in zip(frame["pair_id"], frame["votes_json"], strict=True):
        key = str(pair_id)
        if key not in pair_ids or not isinstance(raw, str):
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            votes[key] = {str(k): int(v) for k, v in parsed.items()}
    return votes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--position", type=Path, default=RESULTS_DIR / "position.jsonl")
    parser.add_argument("--pairs", type=Path, default=PROCESSED_DIR / "pairs.csv")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "agreement.json")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()

    records = _read_jsonl(args.position)
    if not records:
        print(f"[error] no records found in {args.position}", file=sys.stderr)
        return 1

    first = records[0]
    missing = [key for key in _REQUIRED_KEYS if key not in first]
    if missing:
        print(
            f"[error] {args.position} records missing required keys: {missing}",
            file=sys.stderr,
        )
        return 1

    pair_ids = {str(record["pair_id"]) for record in records}
    human_votes = _load_votes(args.pairs, pair_ids)

    summary = summarize_agreement(
        records,
        n_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        source=str(args.position),
        human_votes=human_votes or None,
    )
    summary["out_path"] = str(args.out)
    summary["source"] = str(args.position)
    summary["n_records_in_file"] = len(records)

    _write_json(args.out, summary)

    print(f"[agreement] n_pairs={summary['n_pairs']}")
    print(
        f"[agreement] accuracy={summary['accuracy']} "
        f"CI {_format_ci(summary['accuracy_ci'])}"
    )
    print(
        f"[agreement] cohens_kappa={summary['cohens_kappa']} "
        f"CI {_format_ci(summary['cohens_kappa_ci'])}"
    )
    print(
        f"[agreement] majority_class_baseline={summary['majority_class_baseline']} "
        f"CI {_format_ci(summary['majority_class_baseline_ci'])} "
        f"(label={summary['majority_class_label']})"
    )
    if summary.get("human_human_kappa") is not None:
        print(
            f"[ceiling] human_human_kappa={summary['human_human_kappa']} "
            f"CI {_format_ci(summary.get('human_human_kappa_ci'))} "
            "(binary, tie-dropped)"
        )
    else:
        print("[ceiling] human_human_kappa=n/a (pairs.csv votes unavailable)")
    print(f"[write] {args.out}")
    print(f"[agreement] daily_calls={daily_calls_used()} (unchanged; no API calls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
