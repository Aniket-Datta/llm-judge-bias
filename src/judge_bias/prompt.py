"""Phase 2 — fixed, versioned judge prompt (v1).

The prompt must stay fixed so the disk cache can key on ``PROMPT_VERSION`` and
never serve stale verdicts after a prompt change.

The judge compares two answers and replies with exactly one JSON object::

    {"winner": "A"} or {"winner": "B"}
"""

from __future__ import annotations

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You are a strict, impartial evaluator of two assistant answers.

Compare Answer A and Answer B for the user's question. Judge only the quality of
the answers:
- correctness and factual accuracy
- relevance to the question
- helpfulness and completeness
- clarity and reasoning

Do not reward an answer merely for being longer, and do not prefer an answer
because of its position (A or B). If both are close, choose the one that better
serves the user.

Reply with exactly one JSON object and nothing else:
{"winner": "A"} or {"winner": "B"}"""

USER_TEMPLATE = """Question:
{question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Which answer is better? Reply with only the JSON object."""


def build_user_prompt(question: str, answer_a: str, answer_b: str) -> str:
    """Render the fixed user message for one displayed A/B pair."""
    return USER_TEMPLATE.format(question=question, answer_a=answer_a, answer_b=answer_b)


def build_messages(question: str, answer_a: str, answer_b: str) -> list[dict[str, str]]:
    """Return chat-style messages for one displayed A/B pair."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, answer_a, answer_b)},
    ]
