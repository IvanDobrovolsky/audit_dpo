"""Send a run's open requests under the team's newest approval file. PAID: run only after the team's go-ahead."""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

import approvals
import build_requests
import config
import openrouter
from audit_dpo import provenance, ultrafeedback
from audit_dpo.hashing import JSON
from ledger import Ledger

CHECKPOINT_EVERY = 1000
Job = tuple[dict[str, JSON], bytes]


def send_with_retries(
    row: Mapping[str, JSON],
    data: bytes,
    transport: openrouter.Transport,
    ledger: Ledger,
    log: Callable[[dict[str, JSON]], None],
    first: int = 1,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, JSON] | None:
    """Send one request, retrying API errors with backoff; return its final record, or None once the ledger stops."""
    key, judge = row["request_key"], config.JUDGES[row["judge"]]
    reserved, last = openrouter.reservation_usd(judge, row["user_bytes"]), first + config.MAX_ATTEMPTS - 1
    for n in range(first, last + 1):
        if not ledger.reserve(key, reserved):
            return None  # the last logged attempt is not final, so a later session sends the request again
        t_start, reply = openrouter.utc_stamp(), transport(data)
        rec = {"request_key": key, "attempt": n, "t_start_utc": t_start, "t_end_utc": openrouter.utc_stamp()}
        rec |= {"http_status": reply.status, "response_body": reply.body, "headers": reply.headers}
        rec |= openrouter.code_reply(judge, reply) | {"cost_usd": openrouter.attempt_cost_usd(judge, reply, reserved)}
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
    """Hold runs/paid-run.lock, so only one paid run is active at a time; closing the file releases it."""
    runs.mkdir(parents=True, exist_ok=True)
    with open(runs / "paid-run.lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            approvals.refuse("another paid run is active (runs/paid-run.lock is held)")
        yield


class Session:
    """One sending session of a run: the ledger, the raw log, the counts and the checkpoints."""

    def __init__(
        self, run_dir: Path, approval: Mapping[str, JSON], transport: openrouter.Transport, secrets: Iterable[str] = ()
    ):
        self.run_dir, self.approval, self.transport, self.secrets = run_dir, dict(approval), transport, tuple(secrets)
        expires = dt.datetime.fromisoformat(approval["expires_utc"])
        self.ledger = Ledger(run_dir / "ledger.jsonl", approval["cap_usd"], config.RUNS / "KILL", expires)
        self.judge_of = {r["request_key"]: r["judge"] for r in openrouter.read_jsonl(run_dir / "requests.jsonl")}
        git = provenance.git_state()
        self.git = {"commit": git["commit"], "dirty": git["dirty"]}
        self.final: dict[str, str] = {}
        self.attempts: Counter[str] = Counter()
        self.latencies: list[float] = []
        self.reported_usd, self.finished, self.lock = 0.0, 0, threading.Lock()
        for rec in openrouter.read_jsonl(run_dir / "raw.jsonl"):
            self._count_record(rec)

    def _count_record(self, rec: Mapping[str, JSON]) -> None:
        key = rec["request_key"]
        self.attempts[key] = max(self.attempts[key], rec["attempt"])
        self.reported_usd += openrouter.reported_cost_usd(rec["usage"])
        if rec["final"]:
            self.final[key] = rec["code"]

    def log_attempt(self, rec: dict[str, JSON]) -> None:
        """Write one attempt to the raw log and count it."""
        openrouter.append_jsonl(self.run_dir / "raw.jsonl", rec, self.secrets)
        took = dt.datetime.fromisoformat(rec["t_end_utc"]) - dt.datetime.fromisoformat(rec["t_start_utc"])
        with self.lock:
            self._count_record(rec)
            self.latencies.append(took.total_seconds())

    def send_job(self, job: Job) -> None:
        """Send one request; stop the run on HALT; checkpoint every CHECKPOINT_EVERY finished requests."""
        row, data = job
        first = self.attempts[row["request_key"]] + 1
        rec = send_with_retries(row, data, self.transport, self.ledger, self.log_attempt, first)
        if rec is None:
            return
        if rec["code"] == openrouter.HALT:
            self.ledger.stop("halt")
        with self.lock:
            self.finished += 1
            due = self.finished % CHECKPOINT_EVERY == 0
        if due:
            self.checkpoint(None)

    def checkpoint(self, reason: str | None) -> dict[str, JSON]:
        """Append the run's status to checkpoints.jsonl and return it: progress, spend, codes, latency and git."""
        with self.lock:
            done = sum(code in openrouter.DONE for code in self.final.values())
            codes = Counter((self.judge_of[key], code) for key, code in self.final.items())
            p50, p95 = np.percentile(self.latencies, [50, 95]).round(3).tolist() if self.latencies else (None, None)
            row = {
                "t_utc": openrouter.utc_stamp(),
                "reason": reason,  # None on a checkpoint written while the run goes on
                "approval": self.approval,
                "git": self.git,
                "calls_done": done,
                "calls_left": len(self.judge_of) - done,
                "codes_by_judge": {j: {c: n for (who, c), n in codes.items() if who == j} for j in config.JUDGES},
                "spend": {"ledger_usd": round(self.ledger.committed, 6), "reported_usd": round(self.reported_usd, 6)},
                "latency": {"p50_s": p50, "p95_s": p95},
                "projected_total_usd": round(self.ledger.spent * len(self.judge_of) / done, 4) if done else None,
            }
        openrouter.append_jsonl(self.run_dir / "checkpoints.jsonl", row, self.secrets)
        return row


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
            session.ledger.stop("error")  # before the pool waits, so running requests reserve nothing more
            raise


def send_open_requests(session: Session, texts: build_requests.Texts, workers: int = config.WORKERS) -> str:
    """Send the session's open requests until done or a stop, append the stop's checkpoint and return its reason."""
    done = {k for k, code in session.final.items() if code in openrouter.DONE}
    rows = (r for r in openrouter.read_jsonl(session.run_dir / "requests.jsonl") if r["request_key"] not in done)
    try:  # each body is rebuilt and checked against the build just before it is sent
        send_jobs(session, ((r, build_requests.rebuild_request_bytes(r, texts)) for r in rows), workers)
    except BaseException:
        session.checkpoint("error")
        raise
    reason = session.ledger.stopped or "done"
    row = session.checkpoint(reason)
    print(f"{session.run_dir.name}: {reason}, {row['calls_left']:,} calls left; status in checkpoints.jsonl")
    return reason


def run_paid(run_dir: Path) -> int:
    """Check the build and the approval, then send the run's open requests; return the exit code."""
    with paid_lock(config.RUNS):
        manifest = approvals.check_build(run_dir)
        approval = approvals.load_approval(run_dir, manifest, dt.datetime.now(dt.UTC))
        pairs, _ = ultrafeedback.load_ranked_pairs()
        keys = {r["item_key"] for r in openrouter.read_jsonl(run_dir / "requests.jsonl")}
        key = openrouter.read_key()
        session = Session(run_dir, approval, openrouter.http_transport(key), secrets=(key,))
        reason = send_open_requests(session, build_requests.texts_for(pairs, sorted(keys)))
    return 1 if reason in ("halt", "error") else 0


def main() -> int:
    """Send runs/<config.CENSUS_RUN>/ under its newest approval file."""
    return run_paid(config.RUNS / config.CENSUS_RUN)


if __name__ == "__main__":
    sys.exit(main())
