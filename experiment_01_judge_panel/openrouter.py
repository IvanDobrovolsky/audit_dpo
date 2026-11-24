"""OpenRouter calls for the judge panel: pinned request bodies, the verdict rule, reply codes, costs and raw logs."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

import config
from audit_dpo.hashspec import JSON, canonical_bytes, canonical_json

VALID, INVALID, REJECTED, HALT, API_ERROR = "VALID", "INVALID", "REJECTED", "HALT", "API_ERROR"
CODES = (VALID, INVALID, REJECTED, HALT, API_ERROR)
DONE = frozenset({VALID, INVALID, REJECTED})  # a request whose last final record has one of these is never resent
VERDICTS: dict[str, Literal["A", "B"]] = {"A": "A", "B": "B", "A.": "A", "B.": "B"}
# The request itself is refused, so sending it again would be refused the same way.
REJECTED_STATUSES = frozenset({400, 413, 422})
# A bad key, no credit or no endpoint for the pin: every later call would fail the same way.
HALT_STATUSES = frozenset({401, 402, 403, 404})
RETRIED_STATUSES = frozenset({408, 429})  # and every 5xx
LOGGED_HEADERS = frozenset({"content-type", "date", "x-generation-id", "x-request-id", "x-openrouter-metadata"})
SECRET_SHAPES = (re.compile(r"sk-or-v1-[A-Za-z0-9]{8,}"), re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"))


def utc_now() -> dt.datetime:
    """Return the current time in UTC."""
    return dt.datetime.now(dt.UTC)


def iso(t: dt.datetime) -> str:
    """Return a time as ISO 8601 with milliseconds."""
    return t.isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Reply:
    """One HTTP outcome: status (None after a transport error), allow-listed headers, parsed body and error name."""

    status: int | None
    headers: dict[str, str]
    body: JSON
    error: str | None = None


Transport = Callable[[bytes], Reply]


def request_body(judge: config.Judge, user: str) -> dict[str, JSON]:
    """Return the chat-completions body of one call: a single user message, the pinned endpoint and settings."""
    price = {"prompt": float(judge.price_prompt), "completion": float(judge.price_completion)}
    provider = {"only": [judge.endpoint], "allow_fallbacks": False, "require_parameters": True, "max_price": price}
    provider["data_collection"] = "deny"
    if judge.zdr:
        provider["zdr"] = True
    if judge.quantizations:
        provider["quantizations"] = list(judge.quantizations)
    body = {"model": judge.model, "messages": [{"role": "user", "content": user}], "max_tokens": judge.max_tokens}
    body |= {**judge.sampling, "provider": provider, "plugins": [{"id": "context-compression", "enabled": False}]}
    body["usage"] = {"include": True}
    if judge.reasoning is not None:
        body["reasoning"] = dict(judge.reasoning)
    if judge.logprobs:
        body |= {"logprobs": True, "top_logprobs": judge.top_logprobs}
    return body


def body_sha256(body: dict[str, JSON]) -> str:
    """Return the SHA-256 of the bytes sent for a body: its canonical JSON, as in the 2026-11-10 calls."""
    return hashlib.sha256(canonical_bytes(body)).hexdigest()


def price_usd(judge: config.Judge, prompt_tokens: float, completion_tokens: float) -> float:
    """Return a call's cost at the pinned prices, fee included."""
    usd = prompt_tokens * float(judge.price_prompt) + completion_tokens * float(judge.price_completion)
    return usd / 1e6 * (1 + float(config.OPENROUTER_FEE))


def reservation_usd(judge: config.Judge, user_bytes: int) -> float:
    """Return the ledger's reservation for one call: one token per byte plus overhead, and the full output limit."""
    return price_usd(judge, user_bytes + config.CHAT_OVERHEAD_TOKENS, judge.max_tokens)


def verdict_from_text(text: str | None) -> Literal["A", "B"] | None:
    """Return "A" or "B" only if the stripped text is exactly A, B, A. or B.; else None."""
    return VERDICTS.get(text.strip()) if isinstance(text, str) else None


def nonnegative_number(v: JSON) -> float | None:
    """Return ``v`` as a float if it is a finite number of at least 0, else None."""
    ok = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
    return float(v) if ok else None


def code_of_status(status: int) -> str:
    """Return the code of a non-200 HTTP status: REJECTED, API_ERROR (retried) or HALT."""
    if status in REJECTED_STATUSES:
        return REJECTED
    if status in RETRIED_STATUSES or 500 <= status <= 599:
        return API_ERROR
    return HALT  # 401-404, and any status with no rule, stop the run for a person to look


def code_answer(judge: config.Judge, body: JSON) -> dict[str, JSON]:
    """Return the coded fields of an HTTP 200 body, checking the served pin before the choices."""
    body = body if isinstance(body, dict) else {}
    model, provider = body.get("model"), body.get("provider")
    fields: dict[str, JSON] = {"served_model": model, "served_provider": provider, "usage": body.get("usage")}
    if model not in judge.returned_models or provider != judge.returned_provider:
        pin = f"{judge.returned_models[0]!r} from {judge.returned_provider!r}"
        return fields | {"code": HALT, "error": f"served {model!r} from {provider!r}, pinned {pin}"}
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return fields | {"code": API_ERROR, "error": "no choices in the reply"}
    message = choices[0].get("message")
    text = message.get("content") if isinstance(message, dict) else None
    letter = verdict_from_text(text if isinstance(text, str) else None)
    return fields | {"text": text, "verdict": letter, "code": VALID if letter else INVALID}


def code_reply(judge: config.Judge, reply: Reply) -> dict[str, JSON]:
    """Return the coded fields of one reply: served model and provider, usage, text, verdict, code and error."""
    out: dict[str, JSON] = {"served_model": None, "served_provider": None, "usage": None, "text": None}
    out |= {"verdict": None, "error": None}
    if reply.status is None:
        return out | {"code": API_ERROR, "error": reply.error}
    if reply.status != 200:
        return out | {"code": code_of_status(reply.status), "error": f"HTTP {reply.status}"}
    return out | code_answer(judge, reply.body)


def attempt_cost_usd(judge: config.Judge, reply: Reply, reserved_usd: float) -> float:
    """Return what one attempt may have cost, fee included: reported cost, else its tokens, else the reservation."""
    if reply.status not in (None, 200):
        return 0.0  # an HTTP error reply is not billed
    usage = reply.body.get("usage") if isinstance(reply.body, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    cost, prompt, completion = (
        nonnegative_number(usage.get(k)) for k in ("cost", "prompt_tokens", "completion_tokens")
    )
    if cost is not None:
        return cost * (1 + float(config.OPENROUTER_FEE))
    if prompt is None or completion is None:
        return reserved_usd  # a timeout or an unreadable reply may still have been billed
    return price_usd(judge, prompt, completion)


def reported_cost_usd(usage: JSON) -> float:
    """Return the cost OpenRouter reported in a usage object, or 0."""
    return (nonnegative_number(usage.get("cost")) or 0.0) if isinstance(usage, dict) else 0.0


class JsonlLog:
    """Append-only JSONL file: each line is checked for keys, flushed and fsynced before ``append`` returns."""

    def __init__(self, path: Path, secrets: Iterable[str] = ()):
        self.path, self._secrets, self._lock = Path(path), tuple(secrets), threading.Lock()

    def append(self, record: dict[str, JSON]) -> None:
        """Write one record as canonical JSON, with NaN and Infinity written as strings."""
        line = canonical_json(json.loads(json.dumps(record), parse_constant=str))
        if any(k and k in line for k in self._secrets) or any(p.search(line) for p in SECRET_SHAPES):
            raise RuntimeError("refusing to write a log line that holds a key")
        with self._lock, open(self.path, "a", encoding="utf-8", errors="backslashreplace") as f:
            f.write(line + "\n")  # a lone surrogate is written as a \\u escape, which keeps the line valid JSON
            f.flush()
            os.fsync(f.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, JSON]]:
    """Yield the rows of a JSONL file, skipping blank lines; nothing if the file is absent."""
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            yield from (json.loads(line) for line in f if line.strip())


def read_key() -> str:
    """Return the OpenRouter key from the environment or the secrets file; it is never printed or written."""
    path = Path(config.KEY_FILE)
    key = os.environ.get(config.KEY_ENV, "").strip() or (
        path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    )
    if not key:
        raise SystemExit(f"no OpenRouter key: set {config.KEY_ENV} or provide {config.KEY_FILE}")
    return key


def auth_headers(key: str) -> dict[str, str]:
    """Return the request headers, the key included; they are never logged."""
    return {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-OpenRouter-Metadata": "enabled"}


def http_transport(key: str, client: httpx.Client | None = None) -> Transport:
    """Return a transport that posts body bytes to the chat-completions endpoint."""
    http = client or httpx.Client(timeout=config.TIMEOUT_S, follow_redirects=False)
    headers = auth_headers(key)

    def post(data: bytes) -> Reply:
        try:
            r = http.post(config.API_URL, content=data, headers=headers)
        except httpx.RequestError as e:
            return Reply(None, {}, None, type(e).__name__)  # the name only: a message could quote the request
        try:
            body = r.json()
        except ValueError:
            body = r.text[:4000]
        return Reply(r.status_code, {k.lower(): v for k, v in r.headers.items() if k.lower() in LOGGED_HEADERS}, body)

    return post
