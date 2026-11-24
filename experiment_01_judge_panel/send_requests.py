"""Send a run's open requests under the team's newest approval file. PAID: run only after the team's go-ahead."""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import functools
import json
import os
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import httpx
import numpy as np

import approvals
import build_requests
import config
import openrouter
from audit_dpo import pipeline
from audit_dpo.hashspec import JSON
from ledger import Ledger

CHECKPOINT_EVERY = 1000
PROGRESS_EVERY = 500
CREDITS_URL = "https://openrouter.ai/api/v1/credits"  # [to be confirmed] on the first paid run
CREDITS_TIMEOUT_S = 10
Job = tuple[dict[str, JSON], bytes]
Log = Callable[[dict[str, JSON]], None]
Sleep = Callable[[float], None]


def send_attempt(
    row: Mapping[str, JSON], n: int, transport: openrouter.Transport, data: bytes, reserved_usd: float
) -> dict[str, JSON]:
    """Send attempt ``n`` of one request and return its raw-log record, not yet marked final."""
    judge = config.JUDGES[row["judge"]]
    t_start, reply = openrouter.iso(openrouter.utc_now()), transport(data)
    rec = {"request_key": row["request_key"], "attempt": n, "t_start_utc": t_start}
    rec |= {"t_end_utc": openrouter.iso(openrouter.utc_now()), "http_status": reply.status}
    rec |= openrouter.code_reply(judge, reply) | {"cost_usd": openrouter.attempt_cost_usd(judge, reply, reserved_usd)}
    return rec | {"final": False, "response_body": reply.body, "headers": reply.headers}


def send_with_retries(
    row: Mapping[str, JSON],
    data: bytes,
    transport: openrouter.Transport,
    ledger: Ledger,
    log: Log,
    first: int = 1,
    sleep: Sleep = time.sleep,
) -> dict[str, JSON] | None:
    """Send one request, retrying API errors with backoff; return its final record, or None once the ledger stops."""
    key, judge = row["request_key"], config.JUDGES[row["judge"]]
    reserved, last = openrouter.reservation_usd(judge, row["user_bytes"]), first + config.MAX_ATTEMPTS - 1
    for n in range(first, last + 1):
        if not ledger.reserve(key, reserved):
            return None  # the last logged attempt is not final, so a later session sends the request again
        rec = send_attempt(row, n, transport, data, reserved)
        rec["final"] = rec["code"] != openrouter.API_ERROR or n == last
        log(rec)
        ledger.settle(key, rec["cost_usd"], reserved)
        if rec["final"]:
            return rec
        if ledger.stopped:
            return None
        sleep(min(30.0, 2.0 ** (n - first + 1)))
    return None


@contextlib.contextmanager
def paid_lock(runs: Path) -> Iterator[None]:
    """Hold runs/paid-run.lock, so only one paid run is active at a time."""
    runs.mkdir(parents=True, exist_ok=True)
    fd = os.open(runs / "paid-run.lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            approvals.refuse("another paid run is active (runs/paid-run.lock is held)")
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def account_balance_usd(fetch: Callable[[], JSON]) -> float | None:
    """Return the account balance (credits minus usage) read by ``fetch``, or None if it cannot be read."""
    try:
        data = fetch()["data"]
        return round(float(data["total_credits"]) - float(data["total_usage"]), 6)
    except Exception:  # the balance is optional: no answer never stops a run
        return None


def credits_fetch(key: str) -> Callable[[], JSON]:
    """Return a function that reads the account's credits from OpenRouter."""
    return lambda: httpx.get(CREDITS_URL, headers=openrouter.auth_headers(key), timeout=CREDITS_TIMEOUT_S).json()


def session_git() -> dict[str, JSON]:
    """Return the commit and the dirty flag of the working tree this session runs from."""
    git = pipeline.git_state()
    return {"commit": git["commit"], "dirty": git["dirty"]}


class Session:
    """One sending session of a run: the ledger, the raw log, the counts and the checkpoints."""

    def __init__(
        self,
        run_dir: Path,
        approval: Mapping[str, JSON],
        transport: openrouter.Transport,
        secrets: Iterable[str] = (),
        account: Callable[[], float | None] = lambda: None,
    ):
        self.run_dir, self.approval, self.transport, self.account = run_dir, dict(approval), transport, account
        expires = dt.datetime.fromisoformat(approval["expires_utc"])
        self.ledger = Ledger(run_dir / "ledger.jsonl", approval["cap_usd"], config.RUNS / "KILL", expires)
        self.raw = openrouter.JsonlLog(run_dir / "raw.jsonl", secrets)
        self.checkpoints = openrouter.JsonlLog(run_dir / "checkpoints.jsonl", secrets)
        self.judge_of = {r["request_key"]: r["judge"] for r in openrouter.read_jsonl(run_dir / "requests.jsonl")}
        self.git = session_git()
        self.final: dict[str, str] = {}
        self.attempts: Counter[str] = Counter()
        self.reported_usd = 0.0
        for rec in openrouter.read_jsonl(run_dir / "raw.jsonl"):
            self._count_record(rec)
        self.n_done = sum(code in openrouter.DONE for code in self.final.values())
        self.latencies: list[float] = []
        self.finished, self.lock = 0, threading.Lock()

    def _count_record(self, rec: Mapping[str, JSON]) -> None:
        key = rec["request_key"]
        self.attempts[key] = max(self.attempts[key], rec["attempt"])
        self.reported_usd += openrouter.reported_cost_usd(rec["usage"])
        if rec["final"]:
            self.final[key] = rec["code"]

    def log_attempt(self, rec: dict[str, JSON]) -> None:
        """Write one attempt to the raw log and count it."""
        self.raw.append(rec)
        took = dt.datetime.fromisoformat(rec["t_end_utc"]) - dt.datetime.fromisoformat(rec["t_start_utc"])
        with self.lock:
            self._count_record(rec)
            self.latencies.append(took.total_seconds())
            if rec["final"] and rec["code"] in openrouter.DONE:
                self.n_done += 1

    def send_job(self, job: Job) -> None:
        """Send one request; stop the run on HALT; print progress and checkpoint at their intervals."""
        row, data = job
        first = self.attempts[row["request_key"]] + 1
        rec = send_with_retries(row, data, self.transport, self.ledger, self.log_attempt, first)
        if rec is None:
            return
        if rec["code"] == openrouter.HALT:
            self.ledger.stop("halt")
        with self.lock:
            self.finished += 1
            finished = self.finished
        if finished % PROGRESS_EVERY == 0:
            print(self.progress_line(), flush=True)
        if finished % CHECKPOINT_EVERY == 0:
            self.write_checkpoint(None)

    def projected_usd(self) -> float | None:
        """Return the run's projected total cost: spend so far per finished call, times all calls."""
        return round(self.ledger.spent * len(self.judge_of) / self.n_done, 4) if self.n_done else None

    def status_row(self, reason: str | None, account_usd: float | None) -> dict[str, JSON]:
        """Return the run's status: progress, spend, projection, codes per judge, latency and the session's git."""
        codes = Counter((self.judge_of[key], code) for key, code in self.final.items())
        p50, p95 = np.percentile(self.latencies, [50, 95]).round(3).tolist() if self.latencies else (None, None)
        spend = {"ledger_usd": round(self.ledger.committed, 6), "reported_usd": round(self.reported_usd, 6)}
        return {
            "t_utc": openrouter.iso(openrouter.utc_now()),
            "reason": reason,  # None on a checkpoint written while the run goes on
            "approval": {k: self.approval[k] for k in ("file", "sha256", "cap_usd", "expires_utc")},
            "git": self.git,
            "calls_done": self.n_done,
            "calls_left": len(self.judge_of) - self.n_done,
            "codes_by_judge": {j: {c: n for (who, c), n in sorted(codes.items()) if who == j} for j in config.JUDGES},
            "spend": spend | {"account_usd": account_usd},
            "latency": {"p50_s": p50, "p95_s": p95},
            "projected_total_usd": self.projected_usd(),
        }

    def write_checkpoint(self, reason: str | None) -> dict[str, JSON]:
        """Append the run's status to checkpoints.jsonl and return it; the balance is read only at a stop."""
        balance = None if reason is None else self.account()  # outside the lock: it waits on the network
        with self.lock:
            row = self.status_row(reason, balance)
        self.checkpoints.append(row)
        return row

    def progress_line(self) -> str:
        """Return one line of progress and spend; it never holds a verdict."""
        done, total, projected = self.n_done, len(self.judge_of), self.projected_usd()
        spend = f"${self.ledger.committed:.4f} of the ${self.approval['cap_usd']:g} cap"
        projection = "n/a" if projected is None else f"${projected:.2f}"
        return f"{self.run_dir.name}: {done:,} of {total:,} calls done; {spend}; projected total {projection}"


def unanswered_jobs(run_dir: Path, done: set[str], texts: build_requests.Texts) -> Iterator[Job]:
    """Yield, in hash order, each request not yet done, with its body rebuilt and checked against the build."""
    for row in openrouter.read_jsonl(run_dir / "requests.jsonl"):
        if row["request_key"] not in done:
            yield row, build_requests.rebuild_request_bytes(row, texts)


def send_jobs(session: Session, jobs: Iterator[Job], workers: int) -> None:
    """Run up to ``workers`` requests at a time until the jobs run out or the ledger stops."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running: set[Future[None]] = set()
        try:
            for job in jobs:
                if session.ledger.stopped:
                    break
                running.add(pool.submit(session.send_job, job))
                if len(running) >= 2 * workers:
                    finished, running = wait(running, return_when=FIRST_COMPLETED)
                    for f in finished:
                        f.result()
            for f in running:
                f.result()
        except BaseException:
            session.ledger.stop("error")
            raise


def send_open_requests(session: Session, texts: build_requests.Texts, workers: int = config.WORKERS) -> str:
    """Send the session's open requests until done or a stop, append the stop's checkpoint and return its reason."""
    done = {k for k, code in session.final.items() if code in openrouter.DONE}
    try:
        send_jobs(session, unanswered_jobs(session.run_dir, done, texts), workers)
    except BaseException:
        session.write_checkpoint("error")
        raise
    reason = session.ledger.stopped or "done"
    row = session.write_checkpoint(reason)
    print(f"{session.progress_line()}; stopped: {reason}; final codes {json.dumps(row['codes_by_judge'])}")
    return reason


def run_paid(run_dir: Path) -> int:
    """Check the build and the approval, then send the run's open requests; return the exit code."""
    with paid_lock(config.RUNS):
        manifest = approvals.check_build(run_dir)
        approval = approvals.load_approval(run_dir, manifest, openrouter.utc_now())
        fr, _ = pipeline.load_frame()
        keys = {r["item_key"] for r in openrouter.read_jsonl(run_dir / "requests.jsonl")}
        texts = build_requests.texts_for(fr.frame, sorted(keys))
        key = openrouter.read_key()
        account = functools.partial(account_balance_usd, credits_fetch(key))
        session = Session(run_dir, approval, openrouter.http_transport(key), secrets=(key,), account=account)
        reason = send_open_requests(session, texts)
    return 1 if reason in ("halt", "error") else 0


def main() -> int:
    """Send runs/<config.CENSUS_RUN>/ under its newest approval file."""
    return run_paid(config.RUNS / config.CENSUS_RUN)


if __name__ == "__main__":
    sys.exit(main())
