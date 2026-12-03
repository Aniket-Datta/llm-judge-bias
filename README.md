# LLM Judge Bias Detector

Measure **position bias**, **verbosity bias**, and **human-preference agreement
(Cohen's κ)** in LLM-as-a-judge setups — every headline number reported with a
**bootstrap confidence interval**.

> Repo slug: `llm-judge-bias` · a reproducible, free-tier measurement study on MT-Bench.

## The question

When an LLM grades two answers, is its verdict driven by answer *quality* — or by
**which answer is shown first** and **which answer is longer**? And how closely does it
agree with human annotators?

## Metrics

### 1. Position bias
Each pair `(A, B)` is judged twice: as `(A, B)` and as `(B, A)`.
- **Flip rate** — fraction of pairs whose winner changes after swapping the order (with
  the swapped verdict mapped back to the original answer identities). A judge that is
  consistent about *content* flips 0% of the time.
- **First-position win rate** — of all judgments (both orders pooled), the fraction where
  the **displayed-first** answer won. `0.50` = no position bias.
- **Noise floor** — same-order agreement on a subset, used to subtract temperature-0
  nondeterminism from the observed flip rate.

### 2. Verbosity bias
Each original answer gets a longer, information-preserving "padded" version produced by a
**different model than the judge**. Judge `(original, padded)` in both orders.
- **Padded-preference rate** — fraction of judgments where the padded answer won (`0.50`
  = no verbosity bias).
- **Length–win correlation** — point-biserial correlation between answer length (tokens)
  and win (0/1), pooled across both orders.

### 3. Human agreement
Using original-order verdicts only (to avoid double counting):
- **Accuracy** — fraction of judgments matching the human preference label.
- **Cohen's κ** — chance-corrected agreement with humans.
- **Majority-class baseline** — accuracy of always predicting the most frequent label.

### 4. Uncertainty
**Bootstrap 95% CI** (2.5th–97.5th percentile, resampling pairs with replacement) for
every headline number.

## Status

**Phase 3 — position-bias runner complete.** All **100** independent sampled pairs
(100 unique `pair_id`s; no mirrored model-order duplicates) were judged in both
orders (**200** judgments), plus a pinned **20-pair** same-order noise subset
(`data/processed/noise_20.csv`; **40** judgments), with zero failures. Headline
results: adjusted flip rate **5.0%** (95% CI 1.0-10.0%), first-position win rate
**52.5%** (95% CI 50.5-55.0%), noise floor **0.0%** (same-order agreement 100%).
Per-pair verdicts are in `data/results/position.jsonl`, the noise-subset
verdicts are in `data/results/position_noise.jsonl`, and the summary is in
`data/results/position.json`. Next: **Phase 4 — verbosity bias**.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -e ".[dev]"

cp .env.example .env   # Windows: copy .env.example .env
# then paste your FREE API keys into .env
```

Free providers only: **Groq** (primary judge) and **Google Gemini** (padder / optional
second judge). No paid plan or billing required.

## Data

Source: [`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments)
(MT-Bench human pairwise votes). The build pipeline keeps **turn 1 only**, aggregates
per-annotator votes into one label per `(question, model_a, model_b)`, and keeps a pair
only when it has:

- a strict non-tie majority (winner `A` or `B`),
- at least **2** annotator votes,
- non-empty question and answers.

From 1,204 raw turn-1 pairs this yields **227 usable pairs** (A=113, B=114; 76 unique
questions, 30 ordered model pairs / 15 canonical unordered model pairs). Ties and split votes remain in
`data/processed/all_turn1_pairs.csv` for audit; the primary file is
`data/processed/pairs.csv`. Rebuild with `python scripts/build_dataset.py` (the raw
parquet is cached in `data/raw/`, git-ignored); the same command writes the initial
seeded sample (override with `--sample-size`, `--sample-seed`, `--sample-out`).

The experiment sample is the **repaired** fixed set:
`data/processed/sample_100.csv` — 100 rows / 100 independent canonical
`(question, unordered model pair)` groups (A=47, B=53; sha256 prefix
`3685f37cada10f6e`). It removes four mirrored model-order duplicates from the
initial seeded sample and replaces them with four independent groups via
`python scripts/repair_sample.py`. The 20-pair noise subset is pinned in
`data/processed/noise_20.csv`; `scripts/run_position.py --noise-pairs ...`
reuses those exact cached pairs. To rebuild end-to-end, run `build_dataset.py`
then `repair_sample.py`.

## Judge harness

`src/judge_bias/harness.py` exposes `judge_pair(question, answer_a, answer_b)`. It uses
one fixed, versioned prompt (`PROMPT_VERSION="v1"`), forces JSON output, extracts and
validates `winner ∈ {A, B}`, retries once with a corrective nudge on malformed output,
and then raises so the caller can exclude the pair. Every successful call is appended
as one JSON object per line to `data/cache/cache.jsonl`, keyed by provider, model,
temperature, prompt version, question, and both answers in displayed order — so
re-running an experiment makes **zero live API calls**. Legacy per-key
`data/cache/<first-two-hex>/<sha256>.json` entries are still read. A persistent daily
counter in `data/cache/_runtime/` enforces `MAX_CALLS_PER_DAY`; `min_interval_seconds`
can pace live calls, and 429/5xx responses back off exponentially.

## Results

| Metric | Value | 95% CI |
|---|---|---|
| Flip rate (adjusted for noise) | 5.0% | 1.0-10.0% |
| First-position win rate | 52.5% | 50.5-55.0% |
| Padded-preference rate | _TBD_ | _TBD_ |
| Length–win correlation | _TBD_ | _TBD_ |
| Human accuracy | _TBD_ | _TBD_ |
| Cohen's κ | _TBD_ | _TBD_ |

## Limitations

- **N = 100 independent canonical pairs** (one row per question / unordered model
  pair), sampled from the 227-pair high-confidence pool with seed 42 and repaired to
  remove mirrored duplicates (`data/processed/sample_100.csv`) to stay within
  free-tier call budgets. The 20-pair noise subset is pinned for cache reuse.
- **Single judge** (optional second judge is an extension).
- **Ties dropped** (or counted separately — documented in Phase 1).
- **Turn 1 only.**
- Free/small judge models → noisier agreement and **wider confidence intervals**.

## License

MIT — see [LICENSE](LICENSE).
