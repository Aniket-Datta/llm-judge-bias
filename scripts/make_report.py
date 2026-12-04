"""Generate report figures + summary.json -> reports/ (Phase 6). No API calls."""

from __future__ import annotations

import argparse
from pathlib import Path

from judge_bias.report import RESULTS_DIR, generate_report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Phase 6 report figures and summary.json from committed results."
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    summary = generate_report(results_dir=args.results_dir, reports_dir=args.reports_dir)

    for key, item in summary["headline"].items():
        ci = item.get("ci")
        ci_text = f" CI {ci}" if ci else ""
        print(f"{key}: {item.get('value')}{ci_text} ({item.get('source')})")
    print("figures:")
    for name, path in summary["figures"].items():
        print(f"  {name}: {path}")
    print(f"summary: {args.reports_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
