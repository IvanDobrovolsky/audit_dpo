"""OpenRouter calls for the judge panel: pinned request bodies, retries, reply codes and the verdict rule."""

from __future__ import annotations

import datetime
import math
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, NamedTuple

import httpx

from audit_dpo.config import JSON
from experiment_01_judge_panel import config

VALID, INVALID, REJECTED, HALT, API_ERROR = "VALID", "INVALID", "REJECTED", "HALT", "API_ERROR"
FINAL = frozenset({VALID, INVALID, REJECTED})  # a job whose last line has one of these is never sent again
VERDICTS: dict[str, Literal["A", "B"]] = {"A": "A", "B": "B", "A.": "A", "B.": "B"}
REJECTED_STATUSES = frozenset({400, 413, 422})  # the request itself is refused, so a resend would be refused too
RETRIED_STATUSES = frozenset({408, 429})  # and every 5xx


class Reply(NamedTuple):
    """One HTTP outcome: the status (None after a transport error), the parsed body and the error name."""

    status: int | None
    body: JSON
    error: str | None = None


Transport = Callable[[dict[str, JSON]], Reply]


def request_body(judge: config.Judge, user: str) -> dict[str, JSON]:
    """Return the chat-completions body of one call: a single user message, the pinned endpoint and settings."""
    provider = {
        "only": [judge.endpoint],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "zdr": True,
        "max_price": {"prompt": judge.price_prompt, "completion": judge.price_completion},
    }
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


def verdict_from_text(text: JSON) -> Literal["A", "B"] | None:
    """Return "A" or "B" only if the text, stripped, is exactly A, B, A. or B.; else None."""
    return VERDICTS.get(text.strip()) if isinstance(text, str) else None


def number(v: JSON) -> float | None:
    """Return ``v`` as a float if it is a finite number of at least 0, else None."""
    ok = isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
    return float(v) if ok else None


def cost_usd(judge: config.Judge, reply: Reply) -> float:
    """Return a call's cost: the cost OpenRouter reports, else its tokens at the pinned prices, else 0."""
    usage = reply.body.get("usage") if reply.status == 200 and isinstance(reply.body, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    cost, prompt, completion = (number(usage.get(k)) for k in ("cost", "prompt_tokens", "completion_tokens"))
    if cost is not None:
        return cost
    if prompt is None or completion is None:
        return 0.0
    return (prompt * float(judge.price_prompt) + completion * float(judge.price_completion)) / 1e6


def code_of_status(status: int) -> str:
    """Return the code of a non-200 HTTP status: REJECTED, API_ERROR (retried) or HALT."""
    if status in REJECTED_STATUSES:
        return REJECTED
    if status in RETRIED_STATUSES or 500 <= status <= 599:
        return API_ERROR
    return HALT  # a bad key, no credit, no endpoint (401-404) or any status with no rule: a person looks


def code_reply(judge: config.Judge, reply: Reply) -> tuple[str, JSON, str | None]:
    """Return a reply's code, answer text and error, checking the served model and provider before the choices."""
    if reply.status is None:
        return API_ERROR, None, reply.error
    if reply.status != 200:
        return code_of_status(reply.status), None, f"HTTP {reply.status}"
    body = reply.body if isinstance(reply.body, dict) else {}
    model, provider = body.get("model"), body.get("provider")
    if model not in judge.returned_models or provider != judge.returned_provider:
        return HALT, None, f"served {model!r} from {provider!r}, pinned {judge.returned_models[0]!r}"
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return API_ERROR, None, "no choices in the reply"
    if choices[0].get("error") or choices[0].get("finish_reason") == "error":
        return API_ERROR, None, "the reply's choice holds an error"
    message = choices[0].get("message")
    text = message.get("content") if isinstance(message, dict) else None
    return (VALID if verdict_from_text(text) else INVALID), text, None


def read_reply(judge: config.Judge, reply: Reply) -> dict[str, JSON]:
    """Return the logged fields of one reply, from its code to the raw body."""
    code, text, error = code_reply(judge, reply)
    body = reply.body if isinstance(reply.body, dict) else {}
    return {
        "code": code,
        "verdict": verdict_from_text(text),
        "text": text,
        "cost_usd": cost_usd(judge, reply),
        "usage": body.get("usage"),
        "served_model": body.get("model"),
        "served_provider": body.get("provider"),
        "http_status": reply.status,
        "error": error,
        "response": reply.body,
    }


def send_with_retries(
    judge: config.Judge, user: str, transport: Transport, wait: Callable[[float], bool | None] = time.sleep
) -> Iterator[dict[str, JSON]]:
    """Yield the logged fields of each attempt at one call; an API error is retried with backoff, at most MAX_ATTEMPTS."""
    body = request_body(judge, user)
    for n in range(config.MAX_ATTEMPTS):
        if n and wait(min(config.MAX_WAIT_S, 2.0**n)):
            return  # the run stopped during the backoff
        t_utc = datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")
        fields = {"t_utc": t_utc, **read_reply(judge, transport(body))}
        yield fields
        if fields["code"] != API_ERROR:
            return


def read_api_key() -> str:
    """Return the OpenRouter key from the environment or the secrets file; it is never printed or written."""
    path = Path(config.KEY_FILE)
    key = os.environ.get(config.KEY_ENV, "").strip()
    key = key or (path.read_text(encoding="utf-8").strip() if path.is_file() else "")
    if not key:
        raise SystemExit(f"no OpenRouter key: set {config.KEY_ENV} or provide {config.KEY_FILE}")
    return key


def http_transport(key: str, client: httpx.Client | None = None) -> Transport:
    """Return a transport that posts a body to the chat-completions endpoint; the key is sent only in a header."""
    http = client or httpx.Client(timeout=config.TIMEOUT_S, follow_redirects=False)
    headers = {"Authorization": f"Bearer {key}", "X-OpenRouter-Metadata": "enabled"}

    def post(body: dict[str, JSON]) -> Reply:
        try:
            r = http.post(config.API_URL, json=body, headers=headers)
        except httpx.RequestError as e:
            return Reply(None, None, type(e).__name__)  # the name only: a message could quote the request
        try:
            return Reply(r.status_code, r.json())
        except ValueError:
            return Reply(r.status_code, r.text[:4000])

    return post
