"""Phase 4 — verbosity-bias runner + padding generator.

Select ~50 answers, generate longer information-preserving "padded" versions with
a model that DIFFERS from the judge (``PADDER_*`` env; PLAN.md §5 Phase 4), then
judge each (original, padded) pair in both orders. Compute the padded-preference
rate and the point-biserial length–win correlation (§4.2), each with a bootstrap
CI. Writes ``data/results/verbosity.jsonl``.

Scaffold placeholder — implemented in Phase 4.
"""
