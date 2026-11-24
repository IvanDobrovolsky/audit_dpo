"""OpenRouter calls: build a judge's pinned request, send it with a few retries, and turn each reply into a log line."""

import datetime
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import httpx

from audit_dpo.config import JSON
from experiment_01_judge_panel import config

URL = "https://openrouter.ai/api/v1/chat/completions"


def client() -> httpx.Client:
    """Return an HTTP client that sends the OpenRouter key, from config.KEY_ENV or else config.KEY_FILE, in a header."""
    key = os.environ.get(config.KEY_ENV) or Path(config.KEY_FILE).read_text(encoding="utf-8").strip()
    return httpx.Client(headers={"Authorization": f"Bearer {key}", "X-OpenRouter-Metadata": "enabled"}, timeout=120)


def request_body(judge: config.Judge, user: str) -> dict[str, JSON]:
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


def verdict_from_text(text: JSON) -> Literal["A", "B"] | None:
    """Return "A" or "B" if the stripped text is exactly A, B, A. or B.; anything else is a missing verdict (None)."""
    return {"A": "A", "B": "B", "A.": "A", "B.": "B"}.get(text.strip()) if isinstance(text, str) else None


def line(status: str, text: JSON = None, model: JSON = None, cost_usd: JSON = 0, error: JSON = None) -> dict[str, JSON]:
    """Return the logged fields of one attempt, stamped with the time now."""
    t_utc = datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")
    return {"status": status, "text": text, "model": model, "cost_usd": cost_usd, "error": error, "t_utc": t_utc}


def attempt(http: httpx.Client, judge: config.Judge, body: dict[str, JSON]) -> dict[str, JSON]:
    """Send one call and return its line; a bad key, no credit or a model that is not the pin stops the run."""
    try:
        r = http.post(URL, json=body)
    except httpx.RequestError as e:  # a timeout or a lost connection
        return line("error", error=type(e).__name__)
    if r.status_code in (400, 413, 422):
        return line("rejected", error=f"HTTP {r.status_code}: {r.text[:500]}")
    if r.status_code in (408, 429) or r.status_code >= 500:
        return line("error", error=f"HTTP {r.status_code}: {r.text[:500]}")
    try:
        reply = r.json() if r.status_code == 200 else {}
    except ValueError:  # a 200 that is not JSON, such as a gateway error page
        return line("error", error=f"HTTP 200, not JSON: {r.text[:500]}")
    model = reply.get("model")
    if model not in judge.served_models or reply.get("provider") != judge.served_provider:
        raise SystemExit(f"stopped: {judge.model} replied HTTP {r.status_code}, {r.text[:300]}; fix it and run again")
    choice = (reply.get("choices") or [{}])[0]
    if choice.get("error") or choice.get("finish_reason") == "error":  # an upstream failure: try again
        return line("error", model=model, error=str(choice.get("error")))
    text = (choice.get("message") or {}).get("content")
    return line("ok", text, model, reply.get("usage", {}).get("cost", 0))


def attempts(http: httpx.Client, judge: config.Judge, user: str) -> Iterator[dict[str, JSON]]:
    """Yield the line of each attempt at one call; an error is tried again after 2, 8 and 32 s, then left for a rerun."""
    body = request_body(judge, user)
    for wait_s in (0, 2, 8, 32):
        time.sleep(wait_s)
        fields = attempt(http, judge, body)
        yield fields
        if fields["status"] != "error":
            return
