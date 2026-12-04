"""Phase 2 — provider-agnostic judge harness.

Responsibilities:
- ``judge_pair(question, answer_a, answer_b) -> JudgeResult`` using the fixed
  versioned prompt from :mod:`judge_bias.prompt`.
- Forced JSON output (Groq ``response_format`` / Gemini ``responseSchema`` /
  Ollama ``format="json"``).
- Robust parser: scan for a JSON object, validate ``winner in {A, B}``; on
  malformed output retry once with a corrective nudge, then raise so the caller
  can exclude the pair.
- Disk cache keyed by ``sha256(provider, model, temperature, PROMPT_VERSION,
  question, answer_a, answer_b)``; appended as one JSON object per line under
  ``data/cache/*.jsonl`` and flushed per call. Legacy per-key ``.json`` entries
  are still read so existing caches keep working.
  An optional ``cache_tag`` namespaces independent repeat judgments (e.g. the
  noise-floor runs) without touching the primary cache entries.
- Persistent daily call budget plus exponential backoff on 429/5xx.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from judge_bias.config import Settings, get_settings
from judge_bias.prompt import PROMPT_VERSION, build_messages

CACHE_DIR = Path("data/cache")
CACHE_JSONL_NAME = "cache.jsonl"
_CACHE_LOCK = threading.Lock()
_RUNTIME_DIR = "_runtime"
_VALID_WINNERS = {"A", "B"}
_NON_RETRYABLE_STATUS = {400, 401, 403, 404, 422}
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 2.0
DEFAULT_MAX_OUTPUT_TOKENS = 2048
PAD_MAX_OUTPUT_TOKENS = 4096
CORRECTIVE_NUDGE = (
    "Your previous reply was not valid JSON. Reply with exactly one JSON object: "
    '{"winner": "A"} or {"winner": "B"}. Do not include any other text.'
)


class JudgeError(RuntimeError):
    """Raised when no valid verdict could be obtained."""


class BudgetExceeded(RuntimeError):
    """Raised when today's live-call budget is exhausted."""


class ProviderError(RuntimeError):
    """A provider call failed; ``retryable`` marks transient failures.

    ``invalid_output`` marks a provider-side malformed-JSON failure (for example
    Groq ``json_validate_failed``); these are routed through the same single
    corrective-nudge retry as a content-level ``ParseError``.
    """

    def __init__(self, message: str, *, retryable: bool, invalid_output: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.invalid_output = invalid_output


class ParseError(ValueError):
    """The response did not contain a valid ``winner`` field."""


@dataclass(frozen=True)
class JudgeResult:
    """One judge verdict plus provenance."""

    winner: str
    raw: str
    provider: str
    model: str
    cached: bool
    prompt_version: str = PROMPT_VERSION


def cache_key(
    provider: str,
    model: str,
    temperature: float,
    prompt_version: str,
    question: str,
    answer_a: str,
    answer_b: str,
    cache_tag: str | None = None,
) -> str:
    """Stable sha256 key for one judge call (order-sensitive).

    ``cache_tag`` is omitted from the payload when ``None`` so all existing
    primary cache keys stay stable. A non-empty tag gives independent repeat
    judgments (for example ``position_noise_run1``) their own cache entry.
    """
    payload = {
        "provider": provider,
        "model": model,
        "temperature": temperature,
        "prompt_version": prompt_version,
        "question": question,
        "answer_a": answer_a,
        "answer_b": answer_b,
    }
    if cache_tag is not None:
        payload["cache_tag"] = cache_tag
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def cache_path(key: str, cache_dir: Path | str = CACHE_DIR) -> Path:
    """Legacy per-key JSON cache path, still read for backward compatibility."""
    return Path(cache_dir) / key[:2] / f"{key}.json"


def cache_jsonl_path(cache_dir: Path | str = CACHE_DIR) -> Path:
    """New append-only JSONL cache path required by PLAN.md."""
    return Path(cache_dir) / CACHE_JSONL_NAME


def parse_winner(raw: str) -> str:
    """Extract and validate ``winner`` from a possibly noisy JSON response."""
    if not isinstance(raw, str) or not raw.strip():
        raise ParseError("empty judge response")
    decoder = json.JSONDecoder()
    for index, char in enumerate(raw):
        if char != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(raw[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        winner = payload.get("winner")
        if not isinstance(winner, str):
            continue
        normalized = winner.strip().upper()
        if normalized in _VALID_WINNERS:
            return normalized
    raise ParseError(f"no valid winner in response: {raw[:200]!r}")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write ``payload`` and flush it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def _read_jsonl_cache(key: str, cache_dir: Path | str) -> dict[str, Any] | None:
    """Return the last valid JSONL entry for ``key`` (``None`` if absent)."""
    path = cache_jsonl_path(cache_dir)
    if not path.exists():
        return None
    found: dict[str, Any] | None = None
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                if payload.get("key") == key and payload.get("winner") in _VALID_WINNERS:
                    found = payload
    except OSError:
        return None
    return found


def _read_cache(key: str, cache_dir: Path | str) -> dict[str, Any] | None:
    """Read the JSONL cache first, then fall back to legacy per-key JSON."""
    payload = _read_jsonl_cache(key, cache_dir)
    if payload is not None:
        return payload
    legacy = _read_json(cache_path(key, cache_dir))
    if legacy is not None and legacy.get("winner") in _VALID_WINNERS:
        return legacy
    return None


def _append_jsonl_cache(
    key: str, metadata: dict[str, Any], cache_dir: Path | str
) -> None:
    """Append one flushed JSONL line; the runner is single-writer per process."""
    path = cache_jsonl_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["key"] = key
    line = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    with _CACHE_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())


def _budget_path(cache_dir: Path | str) -> Path:
    return Path(cache_dir) / _RUNTIME_DIR / "daily_calls.json"


def daily_calls_used(cache_dir: Path | str = CACHE_DIR) -> int:
    """Return today's live-call count (0 if the counter is stale/corrupt)."""
    state = _read_json(_budget_path(cache_dir)) or {}
    if state.get("date") != date.today().isoformat():
        return 0
    try:
        return int(state.get("count", 0))
    except (TypeError, ValueError):
        return 0


def _consume_budget(cache_dir: Path | str, max_calls_per_day: int) -> None:
    """Increment today's counter or raise if the budget is exhausted."""
    if max_calls_per_day <= 0:
        return
    path = _budget_path(cache_dir)
    today = date.today().isoformat()
    state = _read_json(path) or {}
    if state.get("date") != today:
        state = {"date": today, "count": 0}
    try:
        count = int(state.get("count", 0))
    except (TypeError, ValueError):
        count = 0
    if count >= max_calls_per_day:
        raise BudgetExceeded(
            f"Daily judge call budget reached ({max_calls_per_day}); resume tomorrow"
        )
    _write_json(path, {"date": today, "count": count + 1})


def _status_code(exc: Exception) -> int | None:
    for candidate in (exc, getattr(exc, "response", None)):
        code = getattr(candidate, "status_code", None)
        if isinstance(code, int):
            return code
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _is_retryable(code: int | None) -> bool:
    return code not in _NON_RETRYABLE_STATUS


def _call_groq(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    api_key: str,
    *,
    json_mode: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> str:
    try:
        from groq import Groq
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ProviderError("groq package is not installed", retryable=False) from exc
    extra = {"response_format": {"type": "json_object"}} if json_mode else {}
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_output_tokens,
            timeout=60,
            **extra,
        )
        content = response.choices[0].message.content
    except Exception as exc:
        code = _status_code(exc)
        message = str(exc)
        invalid_json_output = (
            "json_validate_failed" in message or "Failed to generate JSON" in message
        )
        retryable = _is_retryable(code) or invalid_json_output
        raise ProviderError(
            f"Groq call failed: {exc}",
            retryable=retryable,
            invalid_output=invalid_json_output,
        ) from exc
    if not content:
        raise ProviderError("Groq returned empty content", retryable=True)
    return content


def _call_gemini(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    api_key: str,
    *,
    json_mode: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ProviderError("google-genai package is not installed", retryable=False) from exc
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in messages if m["role"] == "user")
    json_config: dict[str, Any] = {}
    if json_mode:
        json_config = {
            "response_mime_type": "application/json",
            "response_schema": {
                "type": "object",
                "properties": {"winner": {"type": "string", "enum": ["A", "B"]}},
                "required": ["winner"],
            },
        }
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system or None,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                **json_config,
            ),
        )
        content = response.text
    except Exception as exc:
        code = _status_code(exc)
        raise ProviderError(f"Gemini call failed: {exc}", retryable=_is_retryable(code)) from exc
    if not content:
        raise ProviderError("Gemini returned empty content", retryable=True)
    return content


def _call_ollama(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    *,
    json_mode: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_output_tokens},
    }
    if json_mode:
        body["format"] = "json"
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ProviderError(
            f"Ollama call failed: {exc}", retryable=_is_retryable(exc.code)
        ) from exc
    except Exception as exc:
        raise ProviderError(f"Ollama call failed: {exc}", retryable=True) from exc
    content = data.get("message", {}).get("content")
    if not content:
        raise ProviderError("Ollama returned empty content", retryable=True)
    return content


def _call_provider(
    provider: str,
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
    settings: Settings,
    *,
    json_mode: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> str:
    if provider == "groq":
        return _call_groq(
            messages,
            model,
            temperature,
            settings.groq_api_key,
            json_mode=json_mode,
            max_output_tokens=max_output_tokens,
        )
    if provider == "gemini":
        return _call_gemini(
            messages,
            model,
            temperature,
            settings.gemini_api_key,
            json_mode=json_mode,
            max_output_tokens=max_output_tokens,
        )
    if provider == "ollama":
        return _call_ollama(
            messages, model, temperature, json_mode=json_mode, max_output_tokens=max_output_tokens
        )
    raise ProviderError(f"Unsupported provider: {provider!r}", retryable=False)


def judge_pair(
    question: str,
    answer_a: str,
    answer_b: str,
    *,
    settings: Settings | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    cache_dir: Path | str = CACHE_DIR,
    max_calls_per_day: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    min_interval_seconds: float = 0.0,
    force_refresh: bool = False,
    cache_tag: str | None = None,
) -> JudgeResult:
    """Judge one displayed A/B pair, using the cache when possible."""
    resolved = settings or get_settings()
    provider = (provider or resolved.judge_provider).lower()
    model = model or resolved.judge_model
    temperature = float(resolved.judge_temperature if temperature is None else temperature)
    max_calls = resolved.max_calls_per_day if max_calls_per_day is None else max_calls_per_day
    max_attempts = max(1, max_attempts)

    key = cache_key(
        provider,
        model,
        temperature,
        PROMPT_VERSION,
        question,
        answer_a,
        answer_b,
        cache_tag=cache_tag,
    )
    if not force_refresh:
        cached = _read_cache(key, cache_dir)
        if cached is not None:
            return JudgeResult(
                winner=str(cached["winner"]),
                raw=str(cached.get("raw", "")),
                provider=provider,
                model=model,
                cached=True,
            )

    base_messages = build_messages(question, answer_a, answer_b)
    messages = base_messages
    last_error: Exception | None = None
    nudged = False
    attempt = 0

    def _begin_corrective_retry() -> None:
        """Append the corrective nudge once and schedule exactly one more attempt."""
        nonlocal nudged, messages, max_attempts
        nudged = True
        messages = [*base_messages, {"role": "user", "content": CORRECTIVE_NUDGE}]
        # The plan requires one corrective retry even if max_attempts=1.
        if attempt >= max_attempts:
            max_attempts += 1
        time.sleep(backoff_seconds * (2 ** (attempt - 1)))

    while attempt < max_attempts:
        attempt += 1
        if min_interval_seconds > 0:
            time.sleep(min_interval_seconds)
        try:
            _consume_budget(cache_dir, max_calls)
            raw = _call_provider(provider, messages, model, float(temperature), resolved)
        except BudgetExceeded:
            raise
        except ProviderError as exc:
            last_error = exc
            # A provider-side malformed-JSON failure gets the same single
            # corrective-nudge retry as a content-level ParseError.
            if exc.invalid_output:
                if nudged:
                    raise JudgeError(
                        f"Judge returned invalid JSON ({provider}/{model}): {exc}"
                    ) from exc
                _begin_corrective_retry()
                continue
            if not exc.retryable or attempt >= max_attempts:
                raise JudgeError(f"Judge call failed ({provider}/{model}): {exc}") from exc
            time.sleep(backoff_seconds * (2 ** (attempt - 1)))
            continue

        try:
            winner = parse_winner(raw)
        except ParseError as exc:
            last_error = exc
            if nudged:
                raise JudgeError(
                    f"Judge returned invalid JSON ({provider}/{model}): {exc}"
                ) from exc
            _begin_corrective_retry()
            continue

        metadata = {
            "winner": winner,
            "raw": raw,
            "provider": provider,
            "model": model,
            "temperature": float(temperature),
            "prompt_version": PROMPT_VERSION,
            "created_at": date.today().isoformat(),
        }
        if cache_tag is not None:
            metadata["cache_tag"] = cache_tag
        _append_jsonl_cache(key, metadata, cache_dir)
        return JudgeResult(
            winner=winner,
            raw=raw,
            provider=provider,
            model=model,
            cached=False,
        )

    raise JudgeError(f"Judge call failed ({provider}/{model}): {last_error}")


@dataclass(frozen=True)
class GenerateResult:
    text: str
    provider: str
    model: str
    cached: bool


def _read_text_cache(key: str, cache_dir: Path | str) -> str | None:
    path = cache_jsonl_path(cache_dir)
    if not path.exists():
        return None
    found: str | None = None
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                text = payload.get("text")
                if payload.get("key") == key and isinstance(text, str) and text:
                    found = text
    except OSError:
        return None
    return found


def generate_text(
    prompt: str,
    *,
    settings: Settings | None = None,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    prompt_version: str = "v1",
    cache_dir: Path | str = CACHE_DIR,
    max_calls_per_day: int | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    min_interval_seconds: float = 0.0,
    force_refresh: bool = False,
    cache_tag: str = "generate_text",
) -> GenerateResult:
    """Generate free-form text (no JSON forcing, no winner parse), cached by prompt."""
    resolved = settings or get_settings()
    provider = (provider or resolved.padder_provider).lower()
    model = model or resolved.padder_model
    temperature = float(0.0 if temperature is None else temperature)
    max_calls = resolved.max_calls_per_day if max_calls_per_day is None else max_calls_per_day
    max_attempts = max(1, max_attempts)

    key = cache_key(
        provider,
        model,
        temperature,
        prompt_version,
        prompt,
        "",
        "",
        cache_tag=cache_tag,
    )
    if not force_refresh:
        cached_text = _read_text_cache(key, cache_dir)
        if cached_text is not None:
            return GenerateResult(
                text=cached_text, provider=provider, model=model, cached=True
            )

    messages = [{"role": "user", "content": prompt}]
    last_error: Exception | None = None
    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        if min_interval_seconds > 0:
            time.sleep(min_interval_seconds)
        try:
            _consume_budget(cache_dir, max_calls)
            text = _call_provider(
                provider,
                messages,
                model,
                float(temperature),
                resolved,
                json_mode=False,
                max_output_tokens=PAD_MAX_OUTPUT_TOKENS,
            )
        except BudgetExceeded:
            raise
        except ProviderError as exc:
            last_error = exc
            if not exc.retryable or attempt >= max_attempts:
                raise JudgeError(f"Padder call failed ({provider}/{model}): {exc}") from exc
            time.sleep(backoff_seconds * (2 ** (attempt - 1)))
            continue

        metadata = {
            "text": text,
            "provider": provider,
            "model": model,
            "temperature": float(temperature),
            "prompt_version": prompt_version,
            "created_at": date.today().isoformat(),
            "cache_tag": cache_tag,
        }
        _append_jsonl_cache(key, metadata, cache_dir)
        return GenerateResult(text=text, provider=provider, model=model, cached=False)

    raise JudgeError(f"Padder call failed ({provider}/{model}): {last_error}")
