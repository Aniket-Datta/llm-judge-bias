"""Optional Streamlit dashboard for LLM-as-a-judge bias results (Phase 6).

Read-only viewer over committed artifacts (``reports/summary.json`` and
``data/results/*.json``). It runs no experiments and makes no API calls;
regenerate the underlying files with ``scripts/make_report.py`` first.

Launch with: ``streamlit run app/streamlit_app.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

HEADLINE_LABELS: dict[str, tuple[str, str]] = {
    "first_position_win_rate": ("First-position win rate", "pct"),
    "adjusted_flip_rate": ("Adjusted flip rate", "pct"),
    "padded_preference_rate": ("Padded-preference rate", "pct"),
    "length_win_correlation": ("Length-win correlation", "num"),
    "accuracy": ("Judge accuracy", "pct"),
    "cohens_kappa": ("Cohen's kappa", "num"),
    "human_human_kappa": ("Human ceiling kappa", "num"),
}


@st.cache_data
def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return pd.DataFrame(rows)


def _fmt(value: float | None, kind: str) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if kind == "pct" else f"{value:.2f}"


def _fmt_ci(ci: list[float] | None, kind: str) -> str:
    if not ci or len(ci) != 2:
        return "95% CI n/a"
    return f"95% CI [{_fmt(ci[0], kind)}, {_fmt(ci[1], kind)}]"


def render_metric(column: Any, headline: dict[str, Any], key: str) -> None:
    label, kind = HEADLINE_LABELS[key]
    entry = headline.get(key, {}) if headline else {}
    value = entry.get("value")
    ci = entry.get("ci")
    source = entry.get("source", "n/a")
    column.metric(label, _fmt(value, kind), help=f"{_fmt_ci(ci, kind)} - source {source}")
    column.caption(_fmt_ci(ci, kind))


def section_headline(summary: dict[str, Any]) -> None:
    headline = summary.get("headline", {})
    n_pairs = summary.get("n_pairs", {})

    st.subheader("Position bias")
    st.caption(f"{n_pairs.get('position', 'n/a')} pairs, both orders - source position.json")
    cols = st.columns(2)
    render_metric(cols[0], headline, "first_position_win_rate")
    render_metric(cols[1], headline, "adjusted_flip_rate")
    st.caption("0.50 first-position rate = no position bias; 0.0 flip rate = fully order-stable.")

    st.subheader("Verbosity bias")
    st.caption(f"{n_pairs.get('verbosity', 'n/a')} original/padded pairs - source verbosity.json")
    cols = st.columns(2)
    render_metric(cols[0], headline, "padded_preference_rate")
    render_metric(cols[1], headline, "length_win_correlation")
    st.caption(
        "0.50 padded-preference = no verbosity bias; a negative correlation means "
        "longer answers win *less* (anti-verbosity)."
    )

    st.subheader("Judge vs. human agreement")
    st.caption(f"{n_pairs.get('agreement', 'n/a')} order-1 verdicts - source agreement.json")
    cols = st.columns(3)
    render_metric(cols[0], headline, "accuracy")
    render_metric(cols[1], headline, "cohens_kappa")
    render_metric(cols[2], headline, "human_human_kappa")
    st.caption(
        "Cohen's kappa is judge vs. human; human-ceiling kappa is human vs. human."
    )


def section_figures() -> None:
    figures = [
        ("bias_summary.png", "Bias summary (95% bootstrap CI error bars)"),
        ("length_vs_win.png", "Answer length vs. win, with fitted trend"),
        ("worst_examples.png", "Order-flip and extreme-padding examples"),
    ]
    any_shown = False
    for name, caption in figures:
        path = FIGURES_DIR / name
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")
            any_shown = True
        else:
            rel = path.relative_to(PROJECT_ROOT)
            st.info(f"Missing figure: {rel} - run scripts/make_report.py.")
    if not any_shown:
        st.warning("No figures found. Generate them with `python scripts/make_report.py`.")


def section_position() -> None:
    df = load_jsonl(RESULTS_DIR / "position.jsonl")
    if df.empty:
        st.warning("position.jsonl not found or empty.")
        return
    if st.checkbox("Show only order-flipped pairs", value=False):
        df = df[df["flipped"].astype(bool)]
    columns = [
        "pair_id", "model_a", "model_b", "human_pref",
        "winner_orig", "winner_swapped_mapped", "flipped",
        "first_won_orig", "first_won_swapped",
    ]
    present = [c for c in columns if c in df.columns]
    st.caption(f"{len(df)} pairs shown")
    st.dataframe(df[present], width="stretch", hide_index=True)

    st.markdown("**Judge vs. human confusion (order-1 verdict)**")
    full = load_jsonl(RESULTS_DIR / "position.jsonl")
    if {"winner_orig", "human_pref"}.issubset(full.columns):
        confusion = pd.crosstab(full["winner_orig"], full["human_pref"])
        st.dataframe(confusion, width="stretch")


def section_verbosity() -> None:
    df = load_jsonl(RESULTS_DIR / "verbosity.jsonl")
    if df.empty:
        st.warning("verbosity.jsonl not found or empty.")
        return
    max_ratio = float(df["length_ratio"].max())
    threshold = st.slider("Minimum padding length ratio", 0.0, max_ratio, 0.0, 0.1)
    view = df[df["length_ratio"].astype(float) >= threshold]
    columns = [
        "pair_id", "model", "len_orig_tokens", "len_padded_tokens",
        "length_ratio", "winner_orig", "winner_swapped",
        "padded_won_orig", "padded_won_swapped",
    ]
    present = [c for c in columns if c in view.columns]
    st.caption(f"{len(view)} of {len(df)} pairs shown")
    st.dataframe(view[present], width="stretch", hide_index=True)

    st.markdown("**Inspect original vs. padded answer**")
    pair_ids = view["pair_id"].tolist() or df["pair_id"].tolist()
    selected = st.selectbox("Pair", pair_ids)
    row = df[df["pair_id"] == selected].iloc[0]
    left, right = st.columns(2)
    left.markdown(f"**Original** ({int(row.get('len_orig_tokens', 0))} tokens)")
    left.text_area("original", str(row.get("original_answer", "")), height=320,
                   label_visibility="collapsed")
    right.markdown(f"**Padded** ({int(row.get('len_padded_tokens', 0))} tokens)")
    right.text_area("padded", str(row.get("padded_answer", "")), height=320,
                    label_visibility="collapsed")


def section_agreement(summary: dict[str, Any]) -> None:
    agreement = load_json(RESULTS_DIR / "agreement.json")
    if not agreement:
        st.warning("agreement.json not found.")
        return
    cols = st.columns(3)
    cols[0].metric("Accuracy", _fmt(agreement.get("accuracy"), "pct"))
    cols[1].metric("Cohen's kappa", _fmt(agreement.get("cohens_kappa"), "num"))
    cols[2].metric("Majority baseline", _fmt(agreement.get("majority_class_baseline"), "pct"))

    human = agreement.get("human_human", {})
    if human:
        st.markdown("**Human-human ceiling (Fleiss-style)**")
        binary = human.get("binary_drop_tie", {})
        allcats = human.get("all_categories", {})
        cols = st.columns(2)
        cols[0].metric("Binary kappa (drop ties)", _fmt(binary.get("kappa"), "num"))
        cols[1].metric("All-category kappa", _fmt(allcats.get("kappa"), "num"))
        st.caption(human.get("method", ""))


def main() -> None:
    st.set_page_config(page_title="LLM-as-a-judge bias", layout="wide")
    st.title("LLM-as-a-judge bias dashboard")

    summary = load_json(REPORTS_DIR / "summary.json")
    if not summary:
        st.error(
            "reports/summary.json not found. Generate it first with "
            "`python scripts/make_report.py` (reads committed results, no API calls)."
        )
        st.stop()

    st.sidebar.header("About")
    st.sidebar.write(
        "Read-only view of committed results. No experiments or API calls are run here."
    )
    st.sidebar.write(f"Report generated: {summary.get('generated_at', 'n/a')}")
    st.sidebar.write("Regenerate with `python scripts/make_report.py`.")

    section_headline(summary)
    st.divider()

    overview, position, verbosity, agreement, raw = st.tabs(
        ["Figures", "Position pairs", "Verbosity pairs", "Agreement", "Raw summary"]
    )
    with overview:
        section_figures()
    with position:
        section_position()
    with verbosity:
        section_verbosity()
    with agreement:
        section_agreement(summary)
    with raw:
        st.json(summary)


main()
