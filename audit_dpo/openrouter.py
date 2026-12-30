"""OpenRouter calls: build a judge's pinned request, send it with a few retries, and log every attempt as a JSON line."""

import datetime
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

URL = "https://openrouter.ai/api/v1/chat/completions"


class Judge(BaseModel):
    """One judge: its model, pinned endpoint and prices, the request settings, and what a reply from it must name."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    model: str
    endpoint: str
    max_price: dict[str, str]
    max_tokens: int
    served_models: tuple[str, ...]
    served_provider: str
    sampling: dict[str, int | float] = {}
    provider: dict[str, JsonValue] = {}  # extra provider routing
    options: dict[str, JsonValue] = {}  # extra request fields, sent last


class Message(BaseModel):
    """The message of a reply's choice."""

    content: JsonValue = None


class Choice(BaseModel):
    """A reply's choice: its message, or the upstream error that replaced it."""

    message: Message | None = None
    error: JsonValue = None
    finish_reason: str | None = None
    logprobs: JsonValue = None


class Usage(BaseModel):
    """What a call cost, in USD, and its tokens."""

    cost: int | float | None = 0
    prompt_tokens: int | float | None = None
    completion_tokens: int | float | None = None


class Upstream(BaseModel):
    """The error sent in place of a reply when the provider fails after the HTTP 200 has gone out."""

    code: int | None = None
    message: str | None = None


class Reply(BaseModel):
    """The fields of an OpenRouter reply that are read; the others are ignored."""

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


class ScoredAttempt(Attempt):
    """An attempt with what a scoring judge needs too: why the reply ended, its token logprobs and its token counts."""

    finish_reason: str | None = None
    logprobs: JsonValue = None
    prompt_tokens: int | float | None = None
    completion_tokens: int | float | None = None


def read_key(key_file: str, service: str) -> str:
    """Return a service's API key, read only from key_file; stop if the file is missing or empty."""
    path = Path(key_file)
    key = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    if not key:
        raise SystemExit(f"put the {service} key in {path}")
    return key


def client(key_file: str) -> httpx.Client:
    """Return an HTTP client that sends the OpenRouter key, read only from key_file, in a header."""
    key = read_key(key_file, "OpenRouter")
    return httpx.Client(headers={"Authorization": f"Bearer {key}", "X-OpenRouter-Metadata": "enabled"}, timeout=300)


def request_body(judge: Judge, messages: list[dict[str, str]]) -> dict[str, JsonValue]:
    """Return the body of one call: the messages, the pinned endpoint with no fallbacks, ZDR, and the settings."""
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
        "messages": messages,
        "max_tokens": judge.max_tokens,
        **judge.sampling,
        "provider": provider,
        "plugins": [{"id": "context-compression", "enabled": False}],
        "usage": {"include": True},
        **judge.options,
    }


def clip(text: str, n: int = 500) -> str:
    """Return a reply body for the log: the account's user id removed, cut to n characters."""
    return re.sub(r'"user_id":\s*"[^"]*"?', '"user_id":"[removed]"', text)[:n]


def retryable(status: int) -> bool:
    """Return whether an HTTP status is worth trying again: a timeout, a rate limit or a server error."""
    return status in (408, 429) or status >= 500


def attempt(http: httpx.Client, judge: Judge, body: dict[str, JsonValue]) -> ScoredAttempt:
    """Send one call and return its attempt; a bad key, no credit, a malformed reply or another model stops the run."""
    try:
        r = http.post(URL, json=body)
    except httpx.RequestError as e:  # a timeout or a lost connection
        return ScoredAttempt(status="error", error=type(e).__name__)
    policy = re.search(r'"error_type":\s*"(content_policy_violation|refusal)"', r.text)  # OpenRouter's content blocks
    blocked = r.status_code == 403 and ("blocked the request" in r.text or "flagged_input" in r.text or bool(policy))
    if r.status_code in (400, 413, 422) or blocked:  # this prompt cannot be served; a key or budget limit stops below
        return ScoredAttempt(status="rejected", error=f"HTTP {r.status_code}: {clip(r.text)}")
    if retryable(r.status_code):
        return ScoredAttempt(status="error", error=f"HTTP {r.status_code}: {clip(r.text)}")
    try:
        data = r.json() if r.status_code == 200 else {}
    except ValueError:  # a 200 that is not JSON, such as a gateway error page
        return ScoredAttempt(status="error", error=f"HTTP 200, not JSON: {clip(r.text)}")
    stop = f"stopped: {judge.model} replied HTTP {r.status_code}, {clip(r.text, 300)}; fix it and run again"
    try:
        reply = Reply.model_validate(data)
    except ValidationError:  # a field of the wrong type
        raise SystemExit(stop) from None
    if reply.error and retryable(reply.error.code or 0):
        return ScoredAttempt(status="error", error=f"HTTP 200, error {reply.error.code}: {reply.error.message}")
    if reply.model not in judge.served_models or reply.provider != judge.served_provider:
        raise SystemExit(stop)
    choice = reply.choices[0] if reply.choices else Choice()
    if choice.error or choice.finish_reason == "error":  # an upstream failure: try again
        return ScoredAttempt(status="error", model=reply.model, error=str(choice.error))
    text = choice.message.content if choice.message else None
    tokens = {"prompt_tokens": reply.usage.prompt_tokens, "completion_tokens": reply.usage.completion_tokens}
    return ScoredAttempt(
        status="ok",
        text=text,
        model=reply.model,
        cost_usd=reply.usage.cost,
        finish_reason=choice.finish_reason,
        logprobs=choice.logprobs,
        **tokens,
    )


def pause(seconds: int, stopped: threading.Event | None) -> None:
    """Wait before a retry; with a stop event, a tenth of a second at a time, so a stop ends the wait too."""
    if stopped is None:
        time.sleep(seconds)
        return
    for _ in range(seconds * 10):
        if stopped.is_set():
            return
        time.sleep(0.1)


def retried(send: Callable[[], ScoredAttempt], stopped: threading.Event | None = None) -> Iterator[ScoredAttempt]:
    """Yield each attempt send makes; an error is tried again after 2, 8 and 32 s, unless stopped, then left."""
    for wait_s in (0, 2, 8, 32):
        pause(wait_s, stopped)
        if stopped is not None and stopped.is_set():  # another call stopped the run: no more tries
            return
        logged = send()
        yield logged
        if logged.status != "error":
            return


def attempts(
    http: httpx.Client, judge: Judge, messages: list[dict[str, str]], stopped: threading.Event | None = None
) -> Iterator[ScoredAttempt]:
    """Yield each attempt at one call; an error is tried again after 2, 8 and 32 s, unless stopped, then left."""
    body = request_body(judge, messages)
    return retried(lambda: attempt(http, judge, body), stopped)


def end_torn_line(path: Path) -> None:
    """End a last line a crash left without its newline, so the next answer starts a line of its own."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")


def append(path: Path, line: dict[str, JsonValue]) -> None:
    """Append one attempt as a JSON line; the caller holds the log's lock."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")


def parsed(line: str) -> dict[str, JsonValue] | None:
    """Return a logged line, or None for one a crash tore (it may even end in a closing brace)."""
    try:
        return json.loads(line) if line.endswith("}") else None
    except json.JSONDecodeError:
        return None


def read_lines(path: Path) -> list[dict[str, JsonValue]]:
    """Return a log's lines, oldest first; a line torn by a crash is skipped, so its job is sent again."""
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""  # a torn last line
    lines = text.split("\n")  # not splitlines(), which splits at a U+2028 inside a string
    return [line for line in map(parsed, lines) if line is not None]


def done(lines: pd.DataFrame, keys: list[str]) -> set[tuple[JsonValue, ...]]:
    """Return the jobs, by their key columns, whose last line is ok or rejected."""
    last = lines.drop_duplicates(keys, keep="last")
    return set(last.loc[last.status.isin(["ok", "rejected"]), keys].itertuples(index=False, name=None))
