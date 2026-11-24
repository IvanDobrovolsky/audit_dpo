"""Spend ledger of a paid run: a hard cap, a reservation before each attempt and a settlement after it."""

from __future__ import annotations

import datetime as dt
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import openrouter


@dataclass
class Ledger:
    """Spend ledger with a hard cap; once it refuses (cap, stop file, expiry or a stop) it refuses for good."""

    path: Path
    cap_usd: float
    stop_file: Path | None = None
    expires: dt.datetime | None = None
    now: Callable[[], dt.datetime] = openrouter.utc_now

    def __post_init__(self) -> None:
        """Check the cap and load the totals already in the ledger file."""
        if not (isinstance(self.cap_usd, int | float) and math.isfinite(self.cap_usd) and self.cap_usd >= 0):
            raise ValueError(f"the ledger cap must be a finite number of at least 0, got {self.cap_usd!r}")
        self.log, self.spent, self.held = openrouter.JsonlLog(self.path), 0.0, 0.0
        for e in openrouter.read_jsonl(self.path):
            self.spent += e["usd"] if e["kind"] == "settle" else 0.0
            self.held += {"reserve": e["usd"], "release": -e["usd"]}.get(e["kind"], 0.0)
        self.stopped: str | None = None
        self._lock = threading.Lock()

    @property
    def committed(self) -> float:
        """Return settled spend plus open reservations; a reservation a crash left open counts as spent."""
        return self.spent + self.held

    def stop(self, reason: str) -> None:
        """Refuse every later reservation, keeping the first reason."""
        with self._lock:
            self.stopped = self.stopped or reason

    def refusal_reason(self, usd: float) -> str | None:
        """Return why a reservation of ``usd`` is refused: "stop_file", "expiry" or "cap"; None if allowed."""
        if self.stop_file is not None and self.stop_file.exists():
            return "stop_file"
        if self.expires is not None and self.now() >= self.expires:
            return "expiry"
        return None if self.spent + self.held + usd <= self.cap_usd else "cap"

    def reserve(self, request_key: str, usd: float) -> bool:
        """Reserve ``usd`` for one attempt; False, with nothing written, once a reservation is refused."""
        with self._lock:
            self.stopped = self.stopped or self.refusal_reason(usd)
            if not self.stopped:
                self._write(request_key, "reserve", usd)
                self.held += usd
            return not self.stopped

    def settle(self, request_key: str, cost_usd: float, reserved_usd: float) -> None:
        """Record an attempt's cost and release its reservation; a cost above the reservation stops the run."""
        with self._lock:
            self._write(request_key, "settle", cost_usd)
            self.spent += cost_usd
            self._write(request_key, "release", reserved_usd)
            self.held -= reserved_usd
            if cost_usd > reserved_usd:
                self.stopped = self.stopped or "cap"  # the cap check assumed no call costs more than its reservation

    def _write(self, request_key: str, kind: str, usd: float) -> None:
        self.log.append(
            {"t_utc": openrouter.iso(openrouter.utc_now()), "request_key": request_key, "kind": kind, "usd": usd}
        )
