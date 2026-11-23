"""Pinned OpenRouter calls with a spending ledger and a raw log (protocol v1.2 §5; docs/providers.md v1.2 §3–§5).

This is the shared successor of the ``Ledger`` and ``Caller`` classes in Experiment 1's archived runner
(``experiment_01_judge_panel/run_panel.py``, left unchanged). What it adds:
- pins come from ``panel_v2_judges`` in ``constants.yaml``, never from code;
- the ledger reserves a worst-case cost per call, fsyncs the reservation, and refuses any call that
  would take spent + reserved + worst case above the cap; a reservation that was never settled (a crash)
  counts as spent when the ledger is reloaded, so the guard fails closed;
- one raw-log line per attempt: request and response bodies with SHA-256 hashes, allow-listed headers
  only (``Authorization`` is never logged), model and provider returned, usage, timestamps, parsed verdict;
- a response from any provider or model other than the pin halts the run (code HALT), as do spend-limit
  and authorisation errors;
- resume by request key: a request with a final, content-coded record is never sent again (no content
  retries, protocol v1.2 §4).

Nothing here sends a request unless ``OpenRouterCaller`` is built with ``spend_ok=True``; the API key is
read only inside that constructor and is never printed or written.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import constants, parse
from .hashspec import canonical_bytes, canonical_json

RAW_SCHEMA = "judge-raw/2"
LOGGED_HEADERS = frozenset(
    {"content-type", "date", "x-generation-id", "x-request-id", "x-openrouter-metadata", "openrouter-metadata"}
)
SECRET_PATTERNS = (re.compile(r"sk-or-v1-[A-Za-z0-9]{8,}"), re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"))
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
# Responses that would repeat for every request, so the run stops instead of burning attempts.
HALT_STATUSES = {
    401: "openrouter 401 (key rejected)",
    403: "openrouter 403 (forbidden)",
    404: "openrouter 404 (no endpoint matches the pin)",
}
# Codes that mean the model never answered; resume sends these requests again.
RESENDABLE_CODES = frozenset({parse.HALT, parse.API_ERROR})


def utc_now() -> str:
    """Current UTC time as an ISO 8601 string with milliseconds."""
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def sha256_hex(data: bytes) -> str:
    """SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------ pins
@dataclass(frozen=True)
class JudgePin:
    """One judge's pinned route and request settings, read from ``panel_v2_judges.models``.

    Attributes:
        key: Short judge id used in this repo (``claude``, ``gemini``, ``llama33``, ``llama4scout``).
        model: OpenRouter model id sent in the request.
        endpoint: The single OpenRouter endpoint tag allowed in ``provider.only``.
        returned_provider: Provider name the response must report.
        returned_models: Model strings the response may report.
        family: Model family, for self-preference tags (protocol v1.2 §2.4).
        price_prompt: USD per million prompt tokens at the pinned endpoint.
        price_completion: USD per million completion tokens (also reasoning tokens) at the endpoint.
        max_tokens: Output-token limit sent with every request.
        sampling: Sampling parameters sent explicitly (empty when the endpoint accepts none).
        reasoning: OpenRouter ``reasoning`` object, or None to omit it.
        logprobs: Whether to request logprobs (and expect them back).
        top_logprobs: Number of top logprobs requested when ``logprobs`` is True.
        quantizations: Quantization pin, or None when the endpoint does not disclose one.
        zdr: Whether to require a zero-data-retention endpoint.
        context_tokens: Context length of the pinned endpoint.
    """

    key: str
    model: str
    endpoint: str
    returned_provider: str
    returned_models: tuple[str, ...]
    family: str
    price_prompt: float
    price_completion: float
    max_tokens: int
    sampling: dict = field(default_factory=dict)
    reasoning: dict | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    quantizations: tuple[str, ...] | None = None
    zdr: bool = True
    context_tokens: int = 0


def load_pins(config: dict | None = None) -> dict[str, JudgePin]:
    """Every judge pin in ``panel_v2_judges.models``.

    Args:
        config: The ``panel_v2_judges`` mapping; defaults to the one in ``constants.yaml``.

    Returns:
        Pins keyed by judge id.
    """
    cfg = constants.load()["panel_v2_judges"] if config is None else config
    pins = {}
    for key, m in cfg["models"].items():
        pins[key] = JudgePin(
            key=key,
            model=m["model"],
            endpoint=m["endpoint"],
            returned_provider=m["returned_provider"],
            returned_models=tuple(m["returned_models"]),
            family=m["family"],
            price_prompt=float(m["price"]["prompt"]),
            price_completion=float(m["price"]["completion"]),
            max_tokens=int(m["max_tokens"]),
            sampling=dict(m.get("sampling") or {}),
            reasoning=copy.deepcopy(m.get("reasoning")),
            logprobs=bool(m.get("logprobs")),
            top_logprobs=int(m.get("top_logprobs") or 0),
            quantizations=tuple(m["quantizations"]) if m.get("quantizations") else None,
            zdr=bool(m.get("zdr", True)),
            context_tokens=int(m.get("context_tokens") or 0),
        )
    return pins


def provider_block(pin: JudgePin) -> dict:
    """OpenRouter ``provider`` object that allows exactly the pinned endpoint (protocol v1.2 §5)."""
    block: dict[str, Any] = {
        "only": [pin.endpoint],
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "max_price": {"prompt": pin.price_prompt, "completion": pin.price_completion},
    }
    if pin.zdr:
        block["zdr"] = True
    if pin.quantizations:
        block["quantizations"] = list(pin.quantizations)
    return block


def request_body(pin: JudgePin, system: str, user: str) -> dict:
    """The exact chat-completions body for one call: no key, no headers.

    Args:
        pin: The judge's pin.
        system: System message text.
        user: Rendered user message text.

    Returns:
        The JSON body.
    """
    body: dict[str, Any] = {
        "model": pin.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": pin.max_tokens,
        **copy.deepcopy(pin.sampling),
        "provider": provider_block(pin),
        "plugins": [{"id": "context-compression", "enabled": False}],
        "usage": {"include": True},
    }
    if pin.reasoning is not None:
        body["reasoning"] = copy.deepcopy(pin.reasoning)
    if pin.logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = pin.top_logprobs
    return body


def body_text_bytes(body: dict) -> int:
    """UTF-8 bytes of all message contents in a body (the input the model reads)."""
    return sum(len(m["content"].encode("utf-8")) for m in body["messages"])


def fee() -> float:
    """OpenRouter's credit fee, applied per call as a conservative stand-in (protocol v1.2 §7)."""
    return float(constants.load()["panel_v2_judges"]["openrouter_fee"])


def worst_case_usd(pin: JudgePin, body: dict) -> float:
    """Upper bound on one call's cost: one token per input byte plus template overhead, full ``max_tokens``.

    Every byte-level BPE token covers at least one byte, so input tokens <= bytes + template tokens.
    """
    overhead = int(constants.load()["panel_v2_judges"]["chat_overhead_tokens"])
    prompt_tokens = body_text_bytes(body) + overhead
    usd = (prompt_tokens * pin.price_prompt + pin.max_tokens * pin.price_completion) / 1e6
    return usd * (1 + fee())


def cost_usd(pin: JudgePin, prompt_tokens: int, completion_tokens: int) -> float:
    """Cost of a call from its token counts at the pinned prices, with the fee."""
    return (prompt_tokens * pin.price_prompt + completion_tokens * pin.price_completion) / 1e6 * (1 + fee())


# ------------------------------------------------------------------------------------------ keys
def read_api_key() -> str:
    """Read the OpenRouter key at run time from the environment or the secrets file. Never logged.

    Returns:
        The key.

    Raises:
        SystemExit: If no key is found.
    """
    cfg = constants.load()["panel_v2_judges"]
    key = os.environ.get(cfg["key_env"], "").strip()
    if not key:
        path = Path(cfg["key_file"])
        if path.is_file():
            key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"no OpenRouter key: set {cfg['key_env']} or provide {cfg['key_file']}")
    return key


def filter_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Keep only allow-listed response headers, so credentials can never reach the log."""
    return {k.lower(): v for k, v in headers if k.lower() in LOGGED_HEADERS}


def assert_no_secret(text: str, secrets: Iterable[str] = ()) -> None:
    """Raise if a key value or a key-shaped string appears in text about to be written."""
    for s in secrets:
        if s and s in text:
            raise RuntimeError("refusing to write: a key value appears in the log line")
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            raise RuntimeError("refusing to write: a key-shaped string appears in the log line")


# ------------------------------------------------------------------------------------------ ledger
class Ledger:
    """Append-only spending ledger with a hard cap and a kill file.

    Each reservation is written and fsynced before the call is sent. On load, a reservation without a
    matching settlement counts at its full reserved amount, so a crash can only overstate spend.

    Args:
        path: The ledger JSONL file.
        cap_usd: Hard cap on spent + reserved, in USD.
        kill_files: Paths whose existence stops all new reservations.
    """

    def __init__(self, path: Path, cap_usd: float, kill_files: Iterable[Path] = ()):
        self.path = Path(path)
        self.cap_usd = float(cap_usd)
        self.kill_files = [Path(p) for p in kill_files]
        self._lock = threading.Lock()
        self.spent = 0.0
        self.reserved = 0.0
        self._open: dict[str, float] = {}
        if self.path.exists():
            pending: dict[str, float] = {}
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                if e["type"] == "reserve":
                    pending[e["id"]] = e["usd"]
                elif e["type"] == "settle":
                    pending.pop(e["id"], None)
                    self.spent += e["usd"]
            self.spent += sum(pending.values())  # fail closed: unsettled reservations count as spent

    def _write(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def killed(self) -> bool:
        """True if a kill file exists."""
        return any(p.exists() for p in self.kill_files)

    def reserve(self, reservation_id: str, usd: float) -> bool:
        """Reserve ``usd`` for one call; False (and nothing written) if it would pass the cap or a kill file exists."""
        with self._lock:
            if self.killed() or self.spent + self.reserved + usd > self.cap_usd:
                return False
            self._write({"type": "reserve", "id": reservation_id, "usd": usd, "t": utc_now()})
            self.reserved += usd
            self._open[reservation_id] = usd
            return True

    def settle(self, reservation_id: str, actual_usd: float) -> None:
        """Replace a reservation by the call's actual cost."""
        with self._lock:
            held = self._open.pop(reservation_id)
            self.reserved -= held
            self.spent += actual_usd
            self._write(
                {"type": "settle", "id": reservation_id, "usd": actual_usd, "reserved_usd": held, "t": utc_now()}
            )

    def summary(self) -> dict:
        """Spent, reserved and cap in USD."""
        with self._lock:
            return {"spent_usd": round(self.spent, 6), "reserved_usd": round(self.reserved, 6), "cap_usd": self.cap_usd}


# ------------------------------------------------------------------------------------------ raw log
class RawLog:
    """Append-only JSONL raw log, one line per attempt, written under a lock with a secret check.

    Args:
        path: The raw-log file.
        secrets: Exact secret values that must never appear in a line.
    """

    def __init__(self, path: Path, secrets: Iterable[str] = ()):
        self.path = Path(path)
        self._secrets = tuple(secrets)
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        """Write one record as canonical JSON."""
        line = canonical_json(record)
        assert_no_secret(line, self._secrets)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file (blank lines skipped); empty list if the file is absent."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def final_records(path: Path) -> dict[str, dict]:
    """The last final attempt per request key in a raw log."""
    out = {}
    for r in read_jsonl(path):
        if r.get("final"):
            out[r["request_key"]] = r
    return out


def done_keys(path: Path) -> set[str]:
    """Request keys that must not be sent again: a final record with a model answer (or a content code)."""
    return {k for k, r in final_records(path).items() if r.get("parse_code") not in RESENDABLE_CODES}


# ------------------------------------------------------------------------------------------ responses
def check_served(pin: JudgePin, returned_provider: str | None, returned_model: str | None) -> str | None:
    """Halt reason if the response came from anything but the pinned provider and model, else None."""
    if returned_provider != pin.returned_provider:
        return f"wrong provider: {returned_provider!r} != pinned {pin.returned_provider!r}"
    if returned_model not in pin.returned_models:
        return f"wrong model: {returned_model!r} not in pinned {list(pin.returned_models)!r}"
    return None


def first_token_logprobs(choice: dict) -> dict:
    """Greedy check and A-vs-B margin from the first generated token's logprobs (protocol v1.2 §3.1, §5).

    Returns:
        ``{"first_token", "greedy", "margin_ab"}``; values are None when no logprobs came back.
    """
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if not content:
        return {"first_token": None, "greedy": None, "margin_ab": None}
    first = content[0]
    tops = first.get("top_logprobs") or []
    greedy = bool(tops) and first.get("logprob", float("-inf")) >= max(t["logprob"] for t in tops)
    by_token: dict[str, float] = {}
    for t in tops:
        tok = t["token"].strip()
        if tok in ("A", "B"):
            by_token[tok] = max(by_token.get(tok, float("-inf")), t["logprob"])
    margin = by_token["A"] - by_token["B"] if {"A", "B"} <= set(by_token) else None
    return {"first_token": first.get("token"), "greedy": greedy, "margin_ab": margin}


def interpret(pin: JudgePin, status: int | None, data: Any, transport_error: str | None = None) -> dict:
    """Turn one HTTP outcome into logged fields and a verdict (parse_v1 plus the halt rules).

    Args:
        pin: The judge's pin.
        status: HTTP status, or None after a transport error.
        data: Parsed JSON body (or a dict with ``raw`` text).
        transport_error: Exception name for a transport failure.

    Returns:
        Fields for the raw-log record, including ``parse_code``, ``verdict`` and ``halt``.
    """
    out: dict[str, Any] = {
        "returned_provider": None,
        "returned_model": None,
        "generation_id": None,
        "text": None,
        "finish_reason": None,
        "native_finish_reason": None,
        "usage": None,
        "reasoning_tokens": None,
        "logprobs_first": None,
        "halt": None,
        "error": transport_error,
    }
    halt = None
    if status is not None and status != 200:
        err_text = json.dumps(data)[:2000] if data is not None else ""
        halt = parse.halt_reason("openrouter", status, err_text) or HALT_STATUSES.get(status)
        out["error"] = f"HTTP {status}"
    elif status == 200:
        choices = data.get("choices") or []
        out["returned_provider"] = data.get("provider")
        out["returned_model"] = data.get("model")
        out["generation_id"] = data.get("id")
        out["usage"] = data.get("usage")
        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
        out["reasoning_tokens"] = details.get("reasoning_tokens")
        if choices:
            ch = choices[0]
            out["text"] = (ch.get("message") or {}).get("content")
            out["finish_reason"] = ch.get("finish_reason")
            out["native_finish_reason"] = ch.get("native_finish_reason")
            if pin.logprobs:
                out["logprobs_first"] = first_token_logprobs(ch)
        else:
            out["error"] = "no choices in response"
        halt = check_served(pin, out["returned_provider"], out["returned_model"])
    out["halt"] = halt
    api_error = out["error"] if (status != 200 or out["text"] is None) and not halt else None
    p = parse.parse_v1(out["text"], kind="pairwise", stop_reason=out["finish_reason"], api_error=api_error, halt=halt)
    if p.valid and out["finish_reason"] == "length":
        # protocol v1.2 §3.1: truncated output is INVALID even if a letter came first
        p = parse.Parsed(parse.INVALID, None, "finish_reason=length")
    out["parse_code"], out["verdict"], out["parse_detail"] = p.code, p.verdict, p.detail
    return out


# ------------------------------------------------------------------------------------------ caller
class OpenRouterCaller:
    """HTTP client for OpenRouter chat completions; refuses to exist without the spend flag.

    Args:
        spend_ok: Must be True: set only after the CLI's ``--i-understand-this-spends-money`` flag.
        timeout_s: Request timeout in seconds.
        api_key: Key to use; read with ``read_api_key`` when None.
    """

    def __init__(self, spend_ok: bool, timeout_s: float = 120.0, api_key: str | None = None):
        if spend_ok is not True:
            raise RuntimeError("paid calls are disabled: pass --i-understand-this-spends-money")
        import httpx

        self._key = api_key if api_key is not None else read_api_key()
        self._url = constants.load()["panel_v2_judges"]["api_url"]
        self._http = httpx.Client(timeout=timeout_s, follow_redirects=False)
        self._transport_errors = (httpx.TransportError,)

    @property
    def secrets(self) -> tuple[str, ...]:
        """Values the raw log must never contain."""
        return (self._key,)

    def post(self, body: dict) -> tuple[int | None, dict, Any, str | None]:
        """Send one body. Returns (status, allow-listed headers, parsed body, transport error name)."""
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "X-OpenRouter-Metadata": "enabled",
        }
        try:
            r = self._http.post(self._url, content=canonical_bytes(body), headers=headers)
        except self._transport_errors as e:
            return None, {}, None, type(e).__name__
        try:
            data = r.json()
        except ValueError:
            data = {"raw": r.text[:4000]}
        return r.status_code, filter_headers(r.headers.items()), data, None


PostFn = Callable[[dict], tuple[int | None, dict, Any, str | None]]


def send_one(
    req: dict,
    pin: JudgePin,
    post: PostFn,
    ledger: Ledger,
    log: RawLog,
    max_attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> dict | None:
    """Send one request with the ledger guard; log every attempt. None if the ledger refused it.

    Transport errors and retryable HTTP statuses are retried up to ``max_attempts`` (protocol v1.2 §5);
    content is never retried. A timeout keeps its full reservation as spent; an HTTP error costs nothing.
    """
    body = req["body"]
    worst = worst_case_usd(pin, body)
    if not ledger.reserve(req["request_key"], worst):
        return None
    body_bytes = canonical_bytes(body)
    actual, rec = 0.0, None
    for attempt in range(1, max_attempts + 1):
        t0 = utc_now()
        status, headers, data, terr = post(body)
        t1 = utc_now()
        fields = interpret(pin, status, data, terr)
        retry = fields["halt"] is None and (terr is not None or status in RETRY_STATUSES)
        final = not retry or attempt == max_attempts
        if status == 200:
            usage = fields["usage"] or {}
            if usage.get("cost") is not None:
                actual = float(usage["cost"]) * (1 + fee())
            elif usage.get("prompt_tokens") is not None:
                actual = cost_usd(pin, int(usage["prompt_tokens"]), int(usage.get("completion_tokens") or 0))
            else:
                actual = worst
        elif terr is not None:
            actual = max(actual, worst)  # a timeout may still be billed: keep the reservation
        resp_bytes = canonical_bytes(data) if data is not None else b""
        rec = {
            "schema": RAW_SCHEMA,
            "request_key": req["request_key"],
            "attempt": attempt,
            "final": final,
            **{
                k: req[k]
                for k in (
                    "run_id",
                    "stage",
                    "replicate",
                    "model",
                    "prompt_id",
                    "condition",
                    "set",
                    "stratum",
                    "item_key",
                    "order",
                    "payload_sha256",
                )
            },
            "pinned_model": pin.model,
            "pinned_endpoint": pin.endpoint,
            "request_body": body,
            "request_body_sha256": sha256_hex(body_bytes),
            "t_start_utc": t0,
            "t_end_utc": t1,
            "http_status": status,
            "response_headers": headers,
            "response_body": data,
            "response_body_sha256": sha256_hex(resp_bytes) if data is not None else None,
            **fields,
            "reserved_usd": worst,
            "cost_usd": actual if final else None,
        }
        log.append(rec)
        if final:
            break
        sleep(min(30.0, 2.0 * attempt))
    ledger.settle(req["request_key"], actual)
    return rec


@dataclass
class DispatchResult:
    """Outcome of one dispatch: counts, halt reason and ledger state."""

    sent: int = 0
    skipped_done: int = 0
    refused_by_ledger: int = 0
    halted: str | None = None
    codes: dict[str, int] = field(default_factory=dict)
    ledger: dict = field(default_factory=dict)


def dispatch(
    requests: list[dict],
    pins: dict[str, JudgePin],
    post: PostFn,
    ledger: Ledger,
    log: RawLog,
    workers: int = 8,
    max_attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> DispatchResult:
    """Send every request not yet done, in the given order, stopping at the first halt or ledger refusal."""
    done = done_keys(log.path)
    result = DispatchResult()
    stop = threading.Event()
    lock = threading.Lock()

    def one(req: dict) -> None:
        if stop.is_set():
            return
        rec = send_one(req, pins[req["model"]], post, ledger, log, max_attempts, sleep)
        with lock:
            if rec is None:
                result.refused_by_ledger += 1
                result.halted = result.halted or "ledger cap reached or kill file present"
                stop.set()
                return
            result.sent += 1
            result.codes[rec["parse_code"]] = result.codes.get(rec["parse_code"], 0) + 1
            if rec["parse_code"] == parse.HALT:
                result.halted = result.halted or rec["halt"]
                stop.set()

    todo = []
    for r in requests:
        if r["request_key"] in done:
            result.skipped_done += 1
        else:
            todo.append(r)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for _ in ex.map(one, todo):
            pass
    result.ledger = ledger.summary()
    return result
