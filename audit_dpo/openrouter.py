"""Pinned OpenRouter calls with a spending ledger and a raw log."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import constants, parse
from .hashspec import JSON, canonical_bytes, canonical_json

RAW_SCHEMA = "judge-raw/3"
# Request fields copied into every raw-log line.
REQUEST_FIELDS = ("run_id", "set", "replicate", "judge", "prompt_id", "item_key", "order", "payload_sha256")
LOGGED_HEADERS = frozenset(
    {"content-type", "date", "x-generation-id", "x-request-id", "x-openrouter-metadata", "openrouter-metadata"}
)
SECRET_PATTERNS = (re.compile(r"sk-or-v1-[A-Za-z0-9]{8,}"), re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"))
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
# These would repeat for every request, so the run stops instead of burning attempts.
HALT_STATUSES = {
    401: "openrouter 401 (key rejected)",
    403: "openrouter 403 (forbidden)",
    404: "openrouter 404 (no endpoint matches the pin)",
}
# The model never answered, so resume sends these requests again.
RESENDABLE_CODES = frozenset({parse.HALT, parse.API_ERROR})


def utc_now() -> str:
    """Return the current UTC time in ISO 8601 with milliseconds."""
    return dt.datetime.now(dt.UTC).isoformat(timespec="milliseconds")


def sha256_hex(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class JudgePin:
    """One judge's pinned route and request settings.

    Attributes:
        endpoint: The only OpenRouter endpoint allowed in ``provider.only``.
        returned_provider: Provider name the response must report.
        returned_models: Model names the response may report.
        price_prompt: USD per million prompt tokens.
        price_completion: USD per million completion tokens, reasoning tokens included.
        sampling: Sampling parameters sent as is; empty when the endpoint accepts none.
        reasoning: OpenRouter ``reasoning`` object, or None to omit it.
        quantizations: Quantization pin, or None when the endpoint does not disclose one.
        zdr: Require a zero-data-retention endpoint.
    """

    key: str
    model: str
    endpoint: str
    returned_provider: str
    returned_models: tuple[str, ...]
    price_prompt: float
    price_completion: float
    max_tokens: int
    sampling: dict[str, JSON] = field(default_factory=dict)
    reasoning: dict[str, JSON] | None = None
    logprobs: bool = False
    top_logprobs: int = 0
    quantizations: tuple[str, ...] | None = None
    zdr: bool = True
    context_tokens: int = 0


def load_pins(config: dict[str, JSON] | None = None) -> dict[str, JudgePin]:
    """Return every judge pin in ``judges.models``, keyed by judge id.

    Args:
        config: The ``judges`` mapping; None reads it from ``constants.yaml``.
    """
    cfg = constants.load()["judges"] if config is None else config
    pins = {}
    for key, m in cfg["models"].items():
        pins[key] = JudgePin(
            key=key,
            model=m["model"],
            endpoint=m["endpoint"],
            returned_provider=m["returned_provider"],
            returned_models=tuple(m["returned_models"]),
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


def provider_block(pin: JudgePin) -> dict[str, JSON]:
    """Return the OpenRouter ``provider`` object that allows only the pinned endpoint, with no fallbacks."""
    block: dict[str, JSON] = {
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


def request_body(pin: JudgePin, system: str, user: str) -> dict[str, JSON]:
    """Return the chat-completions body for one call, without the key or headers."""
    body: dict[str, JSON] = {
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


def body_text_bytes(body: dict[str, JSON]) -> int:
    """Return the UTF-8 length in bytes of all message contents in a body."""
    return sum(len(m["content"].encode("utf-8")) for m in body["messages"])


def fee() -> float:
    """Return OpenRouter's credit fee rate; it is charged at purchase, but applied per call to stay conservative."""
    return float(constants.load()["judges"]["openrouter_fee"])


def worst_case_usd_bytes(pin: JudgePin, n_bytes: int) -> float:
    """Return an upper bound on the cost of one call whose messages are ``n_bytes`` long."""
    # Every token covers at least one byte, so prompt tokens <= bytes + chat-template overhead.
    overhead = int(constants.load()["judges"]["chat_overhead_tokens"])
    usd = ((n_bytes + overhead) * pin.price_prompt + pin.max_tokens * pin.price_completion) / 1e6
    return usd * (1 + fee())


def worst_case_usd(pin: JudgePin, body: dict[str, JSON]) -> float:
    """Return the upper bound on one call's cost for a request body."""
    return worst_case_usd_bytes(pin, body_text_bytes(body))


def cost_usd(pin: JudgePin, prompt_tokens: float, completion_tokens: float) -> float:
    """Return a call's cost from its token counts at the pinned prices, fee included."""
    return (prompt_tokens * pin.price_prompt + completion_tokens * pin.price_completion) / 1e6 * (1 + fee())


def read_api_key() -> str:
    """Return the OpenRouter key from the environment or the secrets file.

    Raises:
        SystemExit: If no key is found.
    """
    cfg = constants.load()["judges"]
    key = os.environ.get(cfg["key_env"], "").strip()
    if not key:
        path = Path(cfg["key_file"])
        if path.is_file():
            key = path.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"no OpenRouter key: set {cfg['key_env']} or provide {cfg['key_file']}")
    return key


def filter_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Return only the allow-listed response headers, so credentials never reach the log."""
    return {k.lower(): v for k, v in headers if k.lower() in LOGGED_HEADERS}


def assert_no_secret(text: str, secrets: Iterable[str] = ()) -> None:
    """Raise RuntimeError if a key value or a key-shaped string appears in ``text``."""
    for s in secrets:
        if s and s in text:
            raise RuntimeError("refusing to write: a key value appears in the log line")
    for pat in SECRET_PATTERNS:
        if pat.search(text):
            raise RuntimeError("refusing to write: a key-shaped string appears in the log line")


class Ledger:
    """Append-only spending ledger with a hard cap, kill files and a deadline.

    Args:
        path: The ledger JSONL file.
        cap_usd: Hard cap on spent plus reserved, in USD.
        kill_files: Paths whose existence stops new reservations.
        deadline_utc: Timezone-aware time after which no reservation is made, or None.

    Raises:
        ValueError: If the cap is not a finite number >= 0 or the deadline has no timezone.
    """

    def __init__(
        self,
        path: Path,
        cap_usd: float,
        kill_files: Iterable[Path] = (),
        deadline_utc: dt.datetime | None = None,
    ):
        cap = float(cap_usd)
        if not math.isfinite(cap) or cap < 0:
            raise ValueError(f"ledger cap must be a finite number >= 0, got {cap_usd!r}")
        if deadline_utc is not None and deadline_utc.tzinfo is None:
            raise ValueError("deadline_utc must be timezone-aware")
        self.path = Path(path)
        self.cap_usd = cap
        self.kill_files = [Path(p) for p in kill_files]
        self.deadline_utc = deadline_utc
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
                    pending[e["id"]] = pending.get(e["id"], 0.0) + e["usd"]
                elif e["type"] == "settle":
                    # A settle releases only what its own session reserved, so a crashed session's reservation stays.
                    held = pending.get(e["id"], 0.0)
                    released = held if e.get("reserved_usd") is None else min(held, float(e["reserved_usd"]))
                    if held - released > 1e-12:
                        pending[e["id"]] = held - released
                    else:
                        pending.pop(e["id"], None)
                    self.spent += e["usd"]
            self.spent += sum(pending.values())  # fail closed: a crash may have left a billed call unsettled

    def _write(self, entry: dict[str, str | float]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def killed(self) -> bool:
        """Return True if a kill file exists."""
        return any(p.exists() for p in self.kill_files)

    def expired(self) -> bool:
        """Return True once the deadline has passed."""
        return self.deadline_utc is not None and dt.datetime.now(dt.UTC) >= self.deadline_utc

    def stop_reason(self) -> str:
        """Return why a reservation is refused: kill file, approval expired or ledger cap."""
        if self.killed():
            return "kill file present"
        if self.expired():
            return "approval expired"
        return "ledger cap reached"

    def reserve(self, reservation_id: str, usd: float) -> bool:
        """Reserve ``usd`` for one call, adding to its open reservation if there is one.

        Returns:
            False, with nothing written, if the cap would be passed, a kill file exists or the deadline has passed.
        """
        with self._lock:
            if self.killed() or self.expired() or not self.spent + self.reserved + usd <= self.cap_usd:
                return False
            self._write({"type": "reserve", "id": reservation_id, "usd": usd, "t": utc_now()})
            self.reserved += usd
            self._open[reservation_id] = self._open.get(reservation_id, 0.0) + usd
            return True

    def settle(self, reservation_id: str, actual_usd: float) -> None:
        """Replace a call's reservation by its actual cost."""
        with self._lock:
            held = self._open.pop(reservation_id)
            self.reserved -= held
            self.spent += actual_usd
            self._write(
                {"type": "settle", "id": reservation_id, "usd": actual_usd, "reserved_usd": held, "t": utc_now()}
            )

    def summary(self) -> dict[str, float]:
        """Return spent, reserved and cap in USD."""
        with self._lock:
            return {"spent_usd": round(self.spent, 6), "reserved_usd": round(self.reserved, 6), "cap_usd": self.cap_usd}


class RawLog:
    """Append-only JSONL log with one fsynced line per attempt, checked for secrets before it is written.

    Args:
        path: The raw-log file.
        secrets: Exact values that must never appear in a line.
    """

    def __init__(self, path: Path, secrets: Iterable[str] = ()):
        self.path = Path(path)
        self._secrets = tuple(secrets)
        self._lock = threading.Lock()

    def append(self, record: dict[str, JSON]) -> None:
        """Write one record as a line of canonical JSON, with NaN and Infinity written as strings."""
        # httpx parses NaN and Infinity, which canonical JSON refuses; the round trip turns them into strings.
        line = canonical_json(json.loads(json.dumps(record), parse_constant=str))
        assert_no_secret(line, self._secrets)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # A lone surrogate in a reply cannot be encoded as UTF-8; writing it as a \uXXXX escape keeps the line valid JSON.
            with open(self.path, "a", encoding="utf-8", errors="backslashreplace") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())


def iter_jsonl(path: Path) -> Iterator[dict[str, JSON]]:
    """Yield the rows of a JSONL file, skipping blank lines; yield nothing if the file is absent."""
    path = Path(path)
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: Path) -> list[dict[str, JSON]]:
    """Return the rows of a JSONL file, skipping blank lines; empty if the file is absent."""
    return list(iter_jsonl(path))


def final_records(path: Path, fields: Iterable[str] | None = None) -> dict[str, dict[str, JSON]]:
    """Return the last final attempt per request key in a raw log.

    Args:
        path: The raw log.
        fields: Fields to keep from each record, or None for all; keeping few saves memory on a large log.
    """
    keep = None if fields is None else tuple(fields)
    out = {}
    for r in iter_jsonl(path):
        if r.get("final"):
            out[r["request_key"]] = r if keep is None else {k: r.get(k) for k in keep}
    return out


def done_keys(path: Path) -> set[str]:
    """Return the request keys whose final record has a model answer, so resume never sends them again."""
    final = final_records(path, fields=("parse_code",))
    return {k for k, r in final.items() if r["parse_code"] not in RESENDABLE_CODES}


def check_served(pin: JudgePin, returned_provider: str | None, returned_model: str | None) -> str | None:
    """Return a halt reason if the response is not from the pinned provider and model, else None."""
    if returned_provider != pin.returned_provider:
        return f"wrong provider: {returned_provider!r} != pinned {pin.returned_provider!r}"
    if returned_model not in pin.returned_models:
        return f"wrong model: {returned_model!r} not in pinned {list(pin.returned_models)!r}"
    return None


def first_token_logprobs(choice: dict[str, JSON]) -> dict[str, JSON]:
    """Return the first token, whether it was the top choice, and its A-minus-B logprob margin.

    Returns:
        ``first_token``, ``greedy`` and ``margin_ab``; all None when the choice has no logprobs.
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


def interpret(pin: JudgePin, status: int | None, data: JSON, transport_error: str | None = None) -> dict[str, JSON]:
    """Return the raw-log fields of one HTTP outcome, including ``parse_code``, ``verdict`` and ``halt``.

    Args:
        pin: The judge's pin.
        status: HTTP status, or None after a transport error.
        data: Parsed response body, or the body text when it is not JSON.
        transport_error: Exception name of a transport failure.
    """
    out: dict[str, JSON] = {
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
        halt = parse.halt_reason(status) or HALT_STATUSES.get(status)
        out["error"] = f"HTTP {status}"
    elif status == 200 and not isinstance(data, dict):
        halt = "HTTP 200 body is not a JSON object"  # the served provider and model cannot be checked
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
    answered = status == 200 and isinstance(data, dict) and bool(data.get("choices"))  # billed, even if empty
    api_error = out["error"] if not answered and halt is None else None
    # Null content on a billed answer must parse as INVALID or REFUSAL, not API_ERROR, so it is never resent.
    text = "" if answered and out["text"] is None else out["text"]
    p = parse.parse_v1(text, stop_reason=out["finish_reason"], api_error=api_error, halt=halt)
    if p.valid and out["finish_reason"] == "length":
        # A truncated output is INVALID even if a letter came first.
        p = parse.Parsed(parse.INVALID, None, "finish_reason=length")
    out["parse_code"], out["verdict"], out["parse_detail"] = p.code, p.verdict, p.detail
    return out


class OpenRouterCaller:
    """HTTP client for OpenRouter chat completions; raises RuntimeError unless the spend flag is set.

    Args:
        spend_ok: Must be True; set only by the CLI's ``--i-understand-this-spends-money`` flag.
        timeout_s: Request timeout in seconds.
        api_key: Key to use; None reads it with ``read_api_key``.
    """

    def __init__(self, spend_ok: bool, timeout_s: float = 120.0, api_key: str | None = None):
        if spend_ok is not True:
            raise RuntimeError("paid calls are disabled: pass --i-understand-this-spends-money")
        import httpx

        self._key = api_key if api_key is not None else read_api_key()
        self._url = constants.load()["judges"]["api_url"]
        self._http = httpx.Client(timeout=timeout_s, follow_redirects=False)
        self._transport_errors = (httpx.TransportError,)

    @property
    def secrets(self) -> tuple[str, ...]:
        """Values the raw log must never contain."""
        return (self._key,)

    def post(self, body: dict[str, JSON]) -> tuple[int | None, dict[str, str], JSON, str | None]:
        """Send one body; return the status, allow-listed headers, parsed body (or its text) and transport error."""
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
            data = r.text[:4000]
        return r.status_code, filter_headers(r.headers.items()), data, None


PostFn = Callable[[dict[str, JSON]], tuple[int | None, dict[str, str], JSON, str | None]]


def _amount(v: JSON) -> float | None:
    """Return ``v`` if it is a finite number >= 0, else None."""
    return float(v) if isinstance(v, int | float) and math.isfinite(v) and v >= 0 else None


def _attempt_cost(
    pin: JudgePin, status: int | None, usage: dict[str, JSON] | None, transport_error: str | None, worst: float
) -> float:
    """Return what one attempt may have cost: the reported cost on HTTP 200, the worst case after a timeout, else 0."""
    if status == 200:
        usage = usage or {}
        cost = _amount(usage.get("cost"))
        if cost is not None:
            return cost * (1 + fee())
        prompt, completion = _amount(usage.get("prompt_tokens")), _amount(usage.get("completion_tokens") or 0)
        if prompt is not None and completion is not None:
            return cost_usd(pin, prompt, completion)
        return worst
    if transport_error is not None:
        return worst  # the request may have reached the model and been billed
    return 0.0  # an HTTP error response is not billed


def send_one(
    req: dict[str, JSON],
    pin: JudgePin,
    post: PostFn,
    ledger: Ledger,
    log: RawLog,
    max_attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, JSON] | None:
    """Send one request under the ledger guard, retrying transport errors and logging every attempt.

    Args:
        req: ``request_key``, the ``REQUEST_FIELDS`` and ``body``.
        pin: The judge's pin.
        post: Sends one body: ``OpenRouterCaller.post`` or a fake.
        ledger: The spending ledger.
        log: The raw log.
        max_attempts: Attempts per request.
        sleep: Back-off function, in seconds.

    Returns:
        The last logged record, or None if the ledger refused the call or a retry.
    """
    key = req["request_key"]
    body = req["body"]
    worst = worst_case_usd(pin, body)
    if not ledger.reserve(key, worst):
        return None
    held, actual, rec = worst, 0.0, None
    body_sha = sha256_hex(canonical_bytes(body))
    for attempt in range(1, max_attempts + 1):
        # A timed-out attempt may have been billed, so a retry after one first reserves another worst case.
        if actual + worst > held:
            if not ledger.reserve(key, worst):
                ledger.settle(key, actual)
                return None
            held += worst
        t0 = utc_now()
        status, headers, data, terr = post(body)
        t1 = utc_now()
        fields = interpret(pin, status, data, terr)
        actual += _attempt_cost(pin, status, fields["usage"], terr, worst)
        retry = fields["halt"] is None and (terr is not None or status in RETRY_STATUSES)
        final = not retry or attempt == max_attempts
        resp_bytes = canonical_bytes(data) if data is not None else b""
        rec = {
            "schema": RAW_SCHEMA,
            "request_key": key,
            "attempt": attempt,
            "final": final,
            **{k: req.get(k) for k in REQUEST_FIELDS},
            "pinned_model": pin.model,
            "pinned_endpoint": pin.endpoint,
            "request_body_sha256": body_sha,
            "t_start_utc": t0,
            "t_end_utc": t1,
            "http_status": status,
            "response_headers": headers,
            "response_body": data,
            "response_body_sha256": sha256_hex(resp_bytes) if data is not None else None,
            **fields,
            "reserved_usd": held,
            "cost_usd": actual if final else None,
        }
        log.append(rec)
        if final:
            break
        sleep(min(30.0, 2.0 * attempt))
    ledger.settle(key, actual)
    return rec


@dataclass
class DispatchResult:
    """Outcome of one dispatch: counts, halt reason and ledger state."""

    sent: int = 0
    skipped_done: int = 0
    refused_by_ledger: int = 0
    halted: str | None = None
    codes: dict[str, int] = field(default_factory=dict)
    ledger: dict[str, float] = field(default_factory=dict)


def dispatch(
    requests: Iterable[dict[str, JSON]],
    pins: dict[str, JudgePin],
    post: PostFn,
    ledger: Ledger,
    log: RawLog,
    workers: int = 8,
    max_attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
    done: set[str] | None = None,
) -> DispatchResult:
    """Send every request not yet done, in order, stopping at the first halt or ledger refusal.

    Args:
        requests: Requests as for ``send_one``; a generator is read in batches, not all at once.
        pins: Judge pins keyed by judge id.
        post: Sends one body.
        ledger: The spending ledger.
        log: The raw log.
        workers: Parallel requests.
        max_attempts: Attempts per request.
        sleep: Back-off function, in seconds.
        done: Request keys to skip; None reads them from the log with ``done_keys``.
    """
    done = done_keys(log.path) if done is None else done
    result = DispatchResult()
    stop = threading.Event()
    lock = threading.Lock()

    def one(req: dict[str, JSON]) -> None:
        if stop.is_set():
            return
        rec = send_one(req, pins[req["judge"]], post, ledger, log, max_attempts, sleep)
        with lock:
            if rec is None:
                result.refused_by_ledger += 1
                result.halted = result.halted or ledger.stop_reason()
                stop.set()
                return
            result.sent += 1
            result.codes[rec["parse_code"]] = result.codes.get(rec["parse_code"], 0) + 1
            if rec["parse_code"] == parse.HALT:
                result.halted = result.halted or rec["halt"]
                stop.set()

    batch_size = max(1, workers) * 32
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        batch: list[dict[str, JSON]] = []
        for r in requests:
            if stop.is_set():
                break
            if r["request_key"] in done:
                result.skipped_done += 1
                continue
            batch.append(r)
            if len(batch) == batch_size:
                list(ex.map(one, batch))
                batch = []
        if batch and not stop.is_set():
            list(ex.map(one, batch))
    result.ledger = ledger.summary()
    return result
