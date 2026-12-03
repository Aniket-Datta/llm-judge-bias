"""Phase 3 runner regression tests (no live API calls)."""

from __future__ import annotations

from scripts.run_position import _merge_records


def test_merge_records_drops_stale_pair_ids() -> None:
    existing = [
        {"pair_id": "old-a", "winner_orig": "A"},
        {"pair_id": "old-b", "winner_orig": "B"},
    ]
    new = [
        {"pair_id": "old-b", "winner_orig": "A"},
        {"pair_id": "new-c", "winner_orig": "B"},
    ]

    merged = _merge_records(existing, new, allowed_ids=["old-b", "new-c"])

    assert [record["pair_id"] for record in merged] == ["new-c", "old-b"]
    assert merged[1]["winner_orig"] == "A"


def test_merge_records_keeps_existing_when_no_allowlist() -> None:
    existing = [{"pair_id": "old-a", "winner_orig": "A"}]
    merged = _merge_records(existing, [])
    assert merged == existing
