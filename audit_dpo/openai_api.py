"""Calls to OpenAI's own API: a judge's pinned request on its service tier, sent with retries, priced by its tokens."""

import re
import threading
from collections.abc import Iterator

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from audit_dpo import openrouter

URL = "https://api.openai.com/v1/chat/completions"
WAITED = (None, "flex_unavailable", "rate_limit_exceeded")  # the 429s tried again; others need a billing change


class Prices(BaseModel):
    """A judge's prices on its service tier, in USD per million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    input: float
    cached_input: float
    cache_write: float  # input written to the prompt cache, at its default 30-minute lifetime
    output: float


class Judge(BaseModel):
    """One judge on OpenAI's API: its model, service tier and prices, the request settings, the models it may name."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    model: str
    service_tier: str
    prices: Prices
    max_tokens: int  # sent as max_completion_tokens, which counts hidden tokens too
    served_models: tuple[str, ...]
    sampling: dict[str, int | float] = {}
    options: dict[str, JsonValue] = {}  # extra request fields, sent last


class Cached(BaseModel):
    """How many of a prompt's tokens were read from OpenAI's prompt cache, and how many were written to it."""

    cached_tokens: int = 0
    cache_write_tokens: int = 0


class Hidden(BaseModel):
    """How many of a completion's tokens were reasoning."""

    reasoning_tokens: int = 0


class Usage(BaseModel):
    """A reply's tokens: the prompt's, with its cached and written ones, and the completion's, hidden ones included."""

    prompt_tokens: int
    prompt_tokens_details: Cached = Cached()
    completion_tokens: int
    completion_tokens_details: Hidden = Hidden()


class Reply(BaseModel):
    """The fields of an OpenAI reply that are read; the others are ignored."""

    model: str | None = None
    service_tier: str | None = None
    choices: list[openrouter.Choice] | None = None
    usage: Usage


def client(key_file: str) -> httpx.Client:
    """Return an HTTP client that sends the OpenAI key, read only from key_file, and waits up to 900 s for Flex."""
    key = openrouter.read_key(key_file, "OpenAI")
    return httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=900)


def request_body(judge: Judge, messages: list[dict[str, str]]) -> dict[str, JsonValue]:
    """Return the body of one call: the messages, the token cap, the sampling, the service tier and the options."""
    return {
        "model": judge.model,
        "messages": messages,
        "max_completion_tokens": judge.max_tokens,
        **judge.sampling,
        "service_tier": judge.service_tier,
        **judge.options,
    }


def clip(text: str, n: int = 500) -> str:
    """Return a reply body for the log, cut to n characters: keys and user, organization and project ids removed."""
    return re.sub(r"\b(sk-|user-|org-|proj_)[\w*-]+", r"\1[removed]", text)[:n]


def error_code(r: httpx.Response) -> str | None:
    """Return the code of an error reply, such as flex_unavailable, or None."""
    try:
        data = r.json()
    except ValueError:
        return None
    error = data.get("error") if isinstance(data, dict) else None
    return error.get("code") if isinstance(error, dict) else None


def cost(judge: Judge, usage: Usage) -> float:
    """Return a call's cost in USD from its tokens and the judge's pinned prices, cached and written input at theirs."""
    cached, written = usage.prompt_tokens_details.cached_tokens, usage.prompt_tokens_details.cache_write_tokens
    prices = judge.prices
    paid = (usage.prompt_tokens - cached - written) * prices.input + cached * prices.cached_input
    return (paid + written * prices.cache_write + usage.completion_tokens * prices.output) / 1e6


def attempt(http: httpx.Client, judge: Judge, body: dict[str, JsonValue]) -> openrouter.ScoredAttempt:
    """Send one call and return its attempt; a bad key, no credit, a malformed reply, another model or tier stops."""
    try:
        r = http.post(URL, json=body)
    except httpx.RequestError as e:  # a timeout or a lost connection
        return openrouter.ScoredAttempt(status="error", error=type(e).__name__)
    code = error_code(r)
    if r.status_code in (400, 413, 422):  # this prompt cannot be served; invalid_prompt is OpenAI's usage-policy block
        flagged = "content_filter, " if code == "invalid_prompt" else ""
        return openrouter.ScoredAttempt(status="rejected", error=f"{flagged}HTTP {r.status_code}: {clip(r.text)}")
    waits = code in WAITED if r.status_code == 429 else code != "insufficient_quota"  # Flex answers 429 when full
    if openrouter.retryable(r.status_code) and waits:
        return openrouter.ScoredAttempt(status="error", error=f"HTTP {r.status_code}: {clip(r.text)}")
    stop = f"stopped: {judge.model} replied HTTP {r.status_code}, {clip(r.text, 300)}; fix it and run again"
    if r.status_code != 200:  # a bad key, no access or no credit: another try would fail the same way
        raise SystemExit(stop)
    try:
        data = r.json()
    except ValueError:  # a 200 that is not JSON, such as a gateway error page
        return openrouter.ScoredAttempt(status="error", error=f"HTTP 200, not JSON: {clip(r.text)}")
    try:
        reply = Reply.model_validate(data)
    except ValidationError:  # a field missing or of the wrong type
        raise SystemExit(stop) from None
    if reply.model not in judge.served_models or reply.service_tier != judge.service_tier:
        raise SystemExit(stop)
    if judge.options.get("reasoning_effort") == "none" and reply.usage.completion_tokens_details.reasoning_tokens:
        raise SystemExit(f"stopped: {judge.model} reasoned although its reasoning_effort is none; fix it and run again")
    choice = reply.choices[0] if reply.choices else openrouter.Choice()
    return openrouter.ScoredAttempt(
        status="ok",
        text=choice.message.content if choice.message else None,
        model=reply.model,
        cost_usd=cost(judge, reply.usage),
        finish_reason=choice.finish_reason,
        logprobs=choice.logprobs,
        prompt_tokens=reply.usage.prompt_tokens,
        completion_tokens=reply.usage.completion_tokens,
    )


def attempts(
    http: httpx.Client, judge: Judge, messages: list[dict[str, str]], stopped: threading.Event | None = None
) -> Iterator[openrouter.ScoredAttempt]:
    """Yield each attempt at one call; an error is tried again after 2, 8 and 32 s, unless stopped, then left."""
    body = request_body(judge, messages)
    return openrouter.retried(lambda: attempt(http, judge, body), stopped)
