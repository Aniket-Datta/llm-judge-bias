"""Phase 1 — MT-Bench human-judgment loading, aggregation, and feasibility gating.

The ``human`` split of ``lmsys/mt_bench_human_judgments`` holds *per-annotator*
pairwise votes with columns::

    question_id, model_a, model_b, winner, judge, conversation_a, conversation_b, turn

This module turns those raw votes into one label per ``(question_id, model_a,
model_b)`` pair (turn 1 only), then applies the feasibility gate from PLAN.md §5:

    >= 100 usable turn-1, non-tie pairs with a clear majority.

Conventions:
- ``model_a`` is displayed first => label ``"A"``; ``model_b`` displayed second
  => label ``"B"``. This is the *original* order used everywhere downstream.
- A pair is usable when it has a strict-majority winner (``A``/``B``), at least
  ``min_votes`` annotator votes, and both answers are non-empty.
- Ties and split votes are kept in the audit CSV but excluded from ``pairs.csv``.
"""

from __future__ import annotations

import json
import shutil
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

HUMAN_PARQUET_URL = (
    "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/main/"
    "data/human-00000-of-00001-25f4910818759289.parquet"
)
HUMAN_PARQUET_NAME = "human-00000-of-00001-25f4910818759289.parquet"

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

MIN_PAIRS = 100
DEFAULT_MIN_VOTES = 2
DEFAULT_SAMPLE_SIZE = 100
DEFAULT_SAMPLE_SEED = 42

VALID_LABELS = {"A", "B"}
WINNER_TO_LABEL = {"model_a": "A", "model_b": "B", "tie": "tie"}


def _slug(text: str) -> str:
    """Make a filesystem-friendly, collision-resistant token from a model name."""
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


def _non_empty_text(values: pd.Series) -> pd.Series:
    """True only for real strings with non-whitespace content (NaN/non-str excluded)."""
    return values.map(lambda value: isinstance(value, str) and bool(value.strip()))


def canonical_pair_key(question_id: int, model_a: str, model_b: str) -> tuple[int, str, str]:
    """Order-independent identity for a question/model pair.

    ``model_a``/``model_b`` are sorted so ``(gpt-4, llama-13b)`` and
    ``(llama-13b, gpt-4)`` map to the same key. This is the key used to prevent
    mirrored duplicate comparisons from entering an experiment sample.
    """
    return (int(question_id), *sorted((str(model_a), str(model_b))))


def _canonical_keys(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [
            canonical_pair_key(question_id, model_a, model_b)
            for question_id, model_a, model_b in zip(
                df["question_id"], df["model_a"], df["model_b"], strict=True
            )
        ],
        index=df.index,
    )


def canonical_group_count(df: pd.DataFrame) -> int:
    """Number of independent ``(question, unordered model pair)`` groups."""
    if df.empty:
        return 0
    return int(len(set(_canonical_keys(df))))


def dedupe_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the lexicographically smallest ``pair_id`` per canonical group.

    The human-judgment source contains both orientations for some model pairs.
    Those rows are not independent for a position-bias experiment (the same two
    displayed judgments are reused after swapping), so experiment samples must
    contain at most one row per canonical group.
    """
    if df.empty:
        return df.copy().reset_index(drop=True)
    keyed = df.copy()
    keyed["_canonical_key"] = _canonical_keys(keyed)
    deduped = (
        keyed.sort_values("pair_id")
        .drop_duplicates(subset=["_canonical_key"], keep="first")
        .drop(columns=["_canonical_key"])
        .reset_index(drop=True)
    )
    return deduped


def download_raw(
    dest_dir: Path = RAW_DIR,
    *,
    force: bool = False,
    url: str = HUMAN_PARQUET_URL,
) -> Path:
    """Download the human-judgment parquet unless it is already present.

    Uses only the standard library so no extra download tooling is required.
    Retries a few times because Hugging Face occasionally returns transient 5xx.
    Writes to a ``.part`` file and renames on success, so an interrupted transfer
    never leaves a corrupt file that would be mistaken for a valid cache.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / HUMAN_PARQUET_NAME
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest

    partial = dest.with_suffix(dest.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "judge-bias/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            partial.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001 - retry any network/transport failure
            last_error = exc
            partial.unlink(missing_ok=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to download {url}: {last_error}") from last_error


def load_human(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw human-judgment parquet (downloading it if necessary)."""
    resolved = Path(path) if path is not None else download_raw()
    return pd.read_parquet(resolved)


def _first_turn_texts(
    conversation_a: list[dict], conversation_b: list[dict]
) -> tuple[str, str, str]:
    """Extract ``(question, answer_a, answer_b)`` for the first turn.

    MT-Bench conversations are ``[user, assistant, user, assistant]``; the
    turn-1 judgment concerns the first user question and first assistant answer.
    """
    if len(conversation_a) < 2 or len(conversation_b) < 2:
        raise ValueError("Conversation has fewer than two messages; cannot extract turn 1")
    return (
        conversation_a[0]["content"],
        conversation_a[1]["content"],
        conversation_b[1]["content"],
    )


def _majority(votes: list[str]) -> tuple[str, Counter, bool]:
    """Return ``(top_label, counts, has_strict_majority)`` for a vote list."""
    counts: Counter = Counter(votes)
    top_label, top_count = counts.most_common(1)[0]
    has_majority = top_count * 2 > sum(counts.values())
    return top_label, counts, has_majority


def aggregate_turn1(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-annotator votes into one label per turn-1 pair.

    Returns one row per ``(question_id, model_a, model_b)`` including ties and
    split votes (``human_pref`` in ``{"A", "B", "tie", "no_majority"}``).
    """
    turn1 = df[df["turn"] == 1]
    records: list[dict] = []

    for (question_id, model_a, model_b), group in turn1.groupby(
        ["question_id", "model_a", "model_b"], sort=True
    ):
        votes = list(group["winner"])
        top_label, counts, has_majority = _majority(votes)
        if has_majority:
            human_pref = WINNER_TO_LABEL.get(top_label, "no_majority")
        else:
            human_pref = "no_majority"

        first = group.iloc[0]
        question, answer_a, answer_b = _first_turn_texts(
            first["conversation_a"], first["conversation_b"]
        )

        records.append(
            {
                "pair_id": f"q{int(question_id):03d}__{_slug(model_a)}__{_slug(model_b)}",
                "question_id": int(question_id),
                "model_a": model_a,
                "model_b": model_b,
                "question": question,
                "answer_a": answer_a,
                "answer_b": answer_b,
                "human_pref": human_pref,
                "n_human_votes": len(votes),
                "majority_count": counts.most_common(1)[0][1],
                "unanimous": len(counts) == 1 and len(votes) >= 2,
                "tie_votes": counts.get("tie", 0),
                "votes_json": json.dumps(dict(counts), sort_keys=True),
            }
        )

    aggregated = pd.DataFrame.from_records(records)
    if aggregated.empty:
        return aggregated
    return aggregated.sort_values(["question_id", "model_a", "model_b"]).reset_index(drop=True)


def select_usable(aggregated: pd.DataFrame, *, min_votes: int = DEFAULT_MIN_VOTES) -> pd.DataFrame:
    """Filter to the high-confidence non-tie pairs and add length features."""
    mask = aggregated["human_pref"].isin(VALID_LABELS)
    mask &= aggregated["n_human_votes"] >= min_votes
    mask &= _non_empty_text(aggregated["question"])
    mask &= _non_empty_text(aggregated["answer_a"])
    mask &= _non_empty_text(aggregated["answer_b"])

    usable = aggregated[mask].copy()
    usable["len_a_words"] = usable["answer_a"].map(lambda text: len(text.split()))
    usable["len_b_words"] = usable["answer_b"].map(lambda text: len(text.split()))
    usable["len_a_chars"] = usable["answer_a"].map(len)
    usable["len_b_chars"] = usable["answer_b"].map(len)
    return usable.reset_index(drop=True)


def sample_pairs(
    usable: pd.DataFrame,
    *,
    n: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SAMPLE_SEED,
    canonical: bool = False,
) -> pd.DataFrame:
    """Deterministically sample ``n`` pairs from a usable-pairs frame.

    When ``canonical=True``, the pool is first reduced to one row per
    ``(question, unordered model pair)`` group, so mirrored duplicates cannot
    enter the sample. Sampling is seeded so the experimental set is reproducible
    across machines. The result is sorted by ``pair_id`` for stable downstream
    joins.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    pool = dedupe_canonical(usable) if canonical else usable
    if n > len(pool):
        raise ValueError(f"Cannot sample {n} pairs from a pool of {len(pool)}")
    sampled = pool.sample(n=n, random_state=seed)
    return sampled.sort_values("pair_id").reset_index(drop=True)


def feasibility_report(
    aggregated: pd.DataFrame,
    usable: pd.DataFrame,
    *,
    min_votes: int = DEFAULT_MIN_VOTES,
    min_pairs: int = MIN_PAIRS,
) -> dict:
    """Summarize the data against the Phase 1 feasibility gate."""
    label_counts = aggregated["human_pref"].value_counts().to_dict()
    return {
        "total_turn1_pairs": int(len(aggregated)),
        "label_counts": label_counts,
        "non_tie_all": int(aggregated["human_pref"].isin(VALID_LABELS).sum()),
        "usable_pairs": int(len(usable)),
        "usable_questions": int(usable["question_id"].nunique()) if len(usable) else 0,
        "usable_model_pairs": (
            int(usable.groupby(["model_a", "model_b"]).ngroups) if len(usable) else 0
        ),
        "min_votes": min_votes,
        "min_required": min_pairs,
        "passed": len(usable) >= min_pairs,
    }
