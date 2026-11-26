"""OpenRouter calls: build a judge's pinned request, send it with a few retries, and turn each reply into a log line."""

import datetime
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from experiment_01_judge_panel import config

URL = "https://openrouter.ai/api/v1/chat/completions"


class Message(BaseModel):
    """The message of a reply's choice."""

    content: JsonValue = None


class Choice(BaseModel):
    """A reply's choice: its message, or the upstream error that replaced it."""

    message: Message | None = None
    error: JsonValue = None
    finish_reason: str | None = None


class Usage(BaseModel):
    """What a call cost, in USD."""

    cost: int | float | None = 0


class Upstream(BaseModel):
    """The error sent in place of a reply when the provider fails after the HTTP 200 has gone out."""

    code: int | None = None
    message: str | None = None


class Reply(BaseModel):
    """The fields of an OpenRouter reply that the panel reads; the others are ignored."""

    model: str | None = None
    provider: str | None = None
    choices: list[Choice] | None = None
    usage: Usage = Usage()
    error: Upstream | None = None


class Attempt(BaseModel):
    """One call attempt as logged: its status, the reply's text and model, its cost, the error and the time it ended."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "rejected", "error"]
    text: JsonValue = None
    model: str | None = None
    cost_usd: int | float | None = 0
    error: str | None = None
    t_utc: str = Field(default_factory=lambda: datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds"))


def client() -> httpx.Client:
    """Return an HTTP client that sends the OpenRouter key, read only from config.KEY_FILE, in a header."""
    path = Path(config.KEY_FILE)
    key = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not key:
        raise SystemExit(f"openrouter: put the OpenRouter key in {path}")
    return httpx.Client(headers={"Authorization": f"Bearer {key}", "X-OpenRouter-Metadata": "enabled"}, timeout=120)


def request_body(judge: config.Judge, user: str) -> dict[str, JsonValue]:
    """Return the body of one call: one user message, the pinned endpoint with no fallbacks, ZDR, and the settings."""
    provider = {
        "only": [judge.endpoint],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "zdr": True,
        "max_price": judge.max_price,
        **judge.provider,
    }
    return {
        "model": judge.model,
        "messages": [{"role": "user", "content": user}],
        "max_tokens": judge.max_tokens,
        **judge.sampling,
        "provider": provider,
        "plugins": [{"id": "context-compression", "enabled": False}],
        "usage": {"include": True},
        **judge.options,
    }


def verdict_from_text(text: JsonValue) -> Literal["A", "B"] | None:
    """Return "A" or "B" if the stripped text is exactly A, B, A. or B.; anything else is a missing verdict (None)."""
    return {"A": "A", "B": "B", "A.": "A", "B.": "B"}.get(text.strip()) if isinstance(text, str) else None


def clip(text: str, n: int = 500) -> str:
    """Return a reply body for the log: the account's user id removed, cut to n characters."""
    return re.sub(r'"user_id":\s*"[^"]*"?', '"user_id":"[removed]"', text)[:n]


def retryable(status: int) -> bool:
    """Return whether an HTTP status is worth trying again: a timeout, a rate limit or a server error."""
    return status in (408, 429) or status >= 500


def attempt(http: httpx.Client, judge: config.Judge, body: dict[str, JsonValue]) -> Attempt:
    """Send one call and return its attempt; a bad key, no credit, a malformed reply or another model stops the run."""
    try:
        r = http.post(URL, json=body)
    except httpx.RequestError as e:  # a timeout or a lost connection
        return Attempt(status="error", error=type(e).__name__)
    blocked = r.status_code == 403 and ("blocked the request" in r.text or "flagged_input" in r.text)
    if r.status_code in (400, 413, 422) or blocked:  # this prompt cannot be served; a key or budget limit stops below
        return Attempt(status="rejected", error=f"HTTP {r.status_code}: {clip(r.text)}")
    if retryable(r.status_code):
        return Attempt(status="error", error=f"HTTP {r.status_code}: {clip(r.text)}")
    try:
        data = r.json() if r.status_code == 200 else {}
    except ValueError:  # a 200 that is not JSON, such as a gateway error page
        return Attempt(status="error", error=f"HTTP 200, not JSON: {clip(r.text)}")
    stop = f"stopped: {judge.model} replied HTTP {r.status_code}, {clip(r.text, 300)}; fix it and run again"
    try:
        reply = Reply.model_validate(data)
    except ValidationError:  # a field of the wrong type
        raise SystemExit(stop) from None
    if reply.error and retryable(reply.error.code or 0):
        return Attempt(status="error", error=f"HTTP 200, error {reply.error.code}: {reply.error.message}")
    if reply.model not in judge.served_models or reply.provider != judge.served_provider:
        raise SystemExit(stop)
    choice = reply.choices[0] if reply.choices else Choice()
    if choice.error or choice.finish_reason == "error":  # an upstream failure: try again
        return Attempt(status="error", model=reply.model, error=str(choice.error))
    text = choice.message.content if choice.message else None
    return Attempt(status="ok", text=text, model=reply.model, cost_usd=reply.usage.cost)


def attempts(http: httpx.Client, judge: config.Judge, user: str) -> Iterator[Attempt]:
    """Yield each attempt at one call; an error is tried again after 2, 8 and 32 s, then left for a rerun."""
    body = request_body(judge, user)
    for wait_s in (0, 2, 8, 32):
        time.sleep(wait_s)
        logged = attempt(http, judge, body)
        yield logged
        if logged.status != "error":
            return
