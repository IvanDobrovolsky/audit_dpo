"""Run the judge panel on the H50 and E20 pairs (PAID; run again to continue) and read its files into pair tables."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from audit_dpo import ultrafeedback
from audit_dpo.config import JSON
from experiment_01_judge_panel import config, openrouter

PLACEHOLDER = re.compile(r"\{\{(INSTRUCTION|RESPONSE_A|RESPONSE_B)\}\}")
NOT_SENT = "NOT_SENT"
TAIL_BYTES = 1 << 20  # longer than any one logged line
Job = dict[str, str]  # the fields that name one call to each judge: item_key and order, and prompt in a wording run
Texts = dict[str, tuple[str, str, str]]  # item_key -> (instruction, UF-chosen, UF-rejected)

C, R, X = "C", "R", "X"  # prefers UF-chosen, prefers UF-rejected, missing or invalid
PREFERENCES = (C, R)
VERDICT_CODING = "C prefers UF-chosen, R prefers UF-rejected, X has no value"
REVERSED, CONFIRMED, CONTESTED, MISSING = "Reversed", "Confirmed", "Contested", "Missing"
CLASSES = (REVERSED, CONFIRMED, CONTESTED, MISSING)
VERDICT_COLUMNS = [f"v_{j}_{o}" for j in config.JUDGES for o in config.ORDERS]
LAST_CODES = (
    openrouter.VALID,
    openrouter.INVALID,
    openrouter.REJECTED,
    openrouter.HALT,
    openrouter.API_ERROR,
    NOT_SENT,
)
ITEM_COLUMNS = ["item_key", "prompt_id", "part", "rank", "tie", "lc", "lr"]


def panel_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Return the H50 and E20 pairs sorted by rank, with their item_key and part."""
    rows = pairs[pairs.slice.isin(config.PANEL_PARTS)].sort_values("rank").reset_index(drop=True)
    return rows.assign(item_key="uf:" + rows.prompt_id, part=rows.slice, tie=rows.tie.astype(int))


def texts_of(pairs: pd.DataFrame) -> Texts:
    """Return each pair's (instruction, UF-chosen, UF-rejected) by item_key."""
    triples = zip(pairs.instruction, pairs.chosen_text, pairs.rejected_text, strict=True)
    return dict(zip("uf:" + pairs.prompt_id, triples, strict=True))


def render(template: str, texts: tuple[str, str, str], order: str) -> str:
    """Fill the placeholders in one pass, so text inside an answer is never substituted again."""
    instruction, chosen, rejected = texts
    a, b = (chosen, rejected) if order == config.CHOSEN_FIRST else (rejected, chosen)
    values = {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b}
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], template)


def job_id(judge: str, fields: Mapping[str, JSON]) -> tuple[JSON, ...]:
    """Return the id of one judge's job, from the job or from any of its lines."""
    return judge, fields["item_key"], fields["order"], fields.get("prompt")


def read_lines(path: Path) -> Iterator[dict[str, JSON]]:
    """Yield the lines of a judge's file; nothing if it does not exist yet."""
    if path.exists():
        with open(path, encoding="utf-8") as f:
            yield from (json.loads(line) for line in f if line.strip())


def repair_tail(path: Path) -> None:
    """End a judge's file cleanly after a crash mid-write: a torn last line is cut, a whole one gets its newline."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        size = f.tell()
        f.seek(max(0, size - TAIL_BYTES))
        chunk = f.read()
        start = size - len(chunk) + chunk.rfind(b"\n") + 1  # rfind is -1 when the chunk holds no newline
        f.seek(start)
        try:
            json.loads(f.read())
            f.write(b"\n")
        except ValueError:
            f.truncate(start)  # the cut job counts as not sent and goes out again


class Run:
    """A run's per-judge files, its spend and budget, and the stop flag the worker threads share."""

    def __init__(self, folder: Path, budget_usd: float, transport: openrouter.Transport, api_key: str = ""):
        self.folder, self.budget_usd, self.transport, self.api_key = folder, budget_usd, transport, api_key
        self.last: dict[tuple[JSON, ...], str] = {}  # the code of each job's last line
        self.attempt_counts: Counter[tuple[JSON, ...]] = Counter()
        self.spent: Counter[str] = Counter()
        self.reason: str | None = None
        self.stopped, self.lock = threading.Event(), threading.Lock()
        for judge in config.JUDGES:
            repair_tail(self.folder / f"{judge}.jsonl")
            for line in read_lines(self.folder / f"{judge}.jsonl"):
                self.count(judge, line)

    def count(self, judge: str, line: Mapping[str, JSON]) -> None:
        """Count one line: its job's last code and attempts, and the judge's spend."""
        job = job_id(judge, line)
        self.last[job] = line["code"]
        self.attempt_counts[job] += 1
        self.spent[judge] += line["cost_usd"]

    def log(self, judge: str, line: dict[str, JSON]) -> None:
        """Append one attempt to the judge's file, flushed and fsynced; a HALT stops the run."""
        text = json.dumps(line)
        if self.api_key and self.api_key in text:
            raise RuntimeError("refusing to write a line that holds the API key")
        with self.lock, open(self.folder / f"{judge}.jsonl", "a", encoding="utf-8") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
            self.count(judge, line)
        if line["code"] == openrouter.HALT:
            self.stop("halt")

    def stop(self, reason: str) -> None:
        """Stop the run, keeping the first reason unless a HALT comes later."""
        self.reason = reason if reason == "halt" or self.reason is None else self.reason
        self.stopped.set()

    def may_send(self) -> bool:
        """Return whether the run may make another call; it stops once the logged spend reaches the budget."""
        with self.lock:
            over = sum(self.spent.values()) >= self.budget_usd
        if over:
            self.stop("budget")
        return not self.stopped.is_set()


def send(run: Run, judge: str, job: Job, user: str) -> None:
    """Send one job to one judge and log every attempt, checking the budget before each call."""
    attempt = run.attempt_counts[job_id(judge, job)]
    if not run.may_send():
        return
    for fields in openrouter.send_with_retries(config.JUDGES[judge], user, run.transport, run.stopped.wait):
        attempt += 1
        run.log(judge, {**job, "attempt": attempt, **fields})
        if not run.may_send():
            return


def send_all(run: Run, jobs: Iterator[tuple[str, Job, str]]) -> None:
    """Send the jobs on config.WORKERS threads until they run out or the run stops."""
    lock = threading.Lock()

    def work() -> None:
        try:
            while not run.stopped.is_set():
                with lock:
                    job = next(jobs, None)
                if job is None:
                    return
                send(run, *job)
        except BaseException:
            run.stop("error")
            raise

    with ThreadPoolExecutor(config.WORKERS) as pool:
        workers = [pool.submit(work) for _ in range(config.WORKERS)]
        try:
            for w in workers:
                w.result()
        except KeyboardInterrupt:
            run.stop("interrupted")  # the calls in flight finish and are logged


def status(run: Run, jobs: Sequence[Job], label: str) -> list[str]:
    """Return one status line per judge: jobs done of all, the last codes and the spend; no verdict."""
    lines = []
    for judge in config.JUDGES:
        codes = Counter(run.last.get(job_id(judge, job), NOT_SENT) for job in jobs)
        done = sum(n for code, n in codes.items() if code in openrouter.FINAL)
        shown = ", ".join(f"{code} {n:,}" for code, n in sorted(codes.items()))
        lines.append(f"{label} {judge}: {done:,} / {len(jobs):,} done ({shown}); ${run.spent[judge]:.4f}")
    return lines


def run_jobs(
    folder: Path,
    budget_usd: float,
    jobs: Sequence[Job],
    message: Callable[[Job], str],
    transport: openrouter.Transport,
    api_key: str = "",
) -> str:
    """Send each job whose last line is not final to each judge, print the status at start and stop, and say why."""
    folder.mkdir(parents=True, exist_ok=True)
    run = Run(folder, budget_usd, transport, api_key)
    print("\n".join(status(run, jobs, "start")))
    todo = (
        (judge, job, message(job))
        for job in jobs
        for judge in config.JUDGES
        if run.last.get(job_id(judge, job)) not in openrouter.FINAL
    )
    try:
        send_all(run, todo)
    finally:
        complete = all(run.last.get(job_id(j, job)) in openrouter.FINAL for job in jobs for j in config.JUDGES)
        reason = "complete" if complete else run.reason or "incomplete"
        print("\n".join(status(run, jobs, reason)))
    return reason


def code_and_letter(line: Mapping[str, JSON]) -> tuple[str, str | None]:
    """Return a line's code and letter; for an answer, both come from the raw text by the one verdict rule."""
    if line["code"] not in (openrouter.VALID, openrouter.INVALID):
        return line["code"], None
    letter = openrouter.verdict_from_text(line.get("text"))
    return (openrouter.VALID if letter else openrouter.INVALID), letter


def load_codes(folder: Path, item_keys: list[str], prompt: str | None = None) -> pd.DataFrame:
    """Return one row per pair, judge and order: the code of its last line (NOT_SENT if none) and its verdict code."""
    rows = []
    for judge in config.JUDGES:
        last = {}
        for line in read_lines(folder / f"{judge}.jsonl"):
            if line.get("prompt") == prompt:
                last[line["item_key"], line["order"]] = code_and_letter(line)
        for key in item_keys:
            for order in config.ORDERS:
                code, letter = last.get((key, order), (NOT_SENT, None))
                chosen_slot = "A" if order == config.CHOSEN_FIRST else "B"
                v = X if letter is None else (C if letter == chosen_slot else R)
                rows.append((key, judge, order, code, v))
    return pd.DataFrame(rows, columns=["item_key", "judge", "order", "code", "v"])


def open_jobs(codes: pd.DataFrame) -> int:
    """Return how many jobs have no last line that is VALID, INVALID or REJECTED."""
    return int((~codes.code.isin(openrouter.FINAL)).sum())


def complete_codes(folder: Path, items: pd.DataFrame) -> pd.DataFrame:
    """Return the panel run's codes, as ``load_codes``; raise ValueError if a job is still open."""
    codes = load_codes(folder, items.item_key.tolist())
    if n_open := open_jobs(codes):
        raise ValueError(f"the panel run in {folder} is not complete ({n_open} open jobs): run panel.py again")
    return codes


def pair_table(items: pd.DataFrame, codes: pd.DataFrame) -> pd.DataFrame:
    """Return one row per pair: its item columns, the six verdict codes, ``n_valid``, ``f`` and ``cls``."""
    col = "v_" + codes.judge + "_" + codes.order
    wide = codes.assign(col=col).pivot(index="item_key", columns="col", values="v")
    wide = wide.reindex(index=items.item_key, columns=VERDICT_COLUMNS)
    n_r, n_c, k = (wide == R).sum(axis=1).to_numpy(), (wide == C).sum(axis=1).to_numpy(), len(VERDICT_COLUMNS)
    out = items[ITEM_COLUMNS].reset_index(drop=True)
    out = pd.concat([out, wide.reset_index(drop=True).rename_axis(columns=None)], axis=1)
    out["n_valid"] = n_r + n_c
    out["f"] = np.where(n_r + n_c > 0, n_r / np.maximum(n_r + n_c, 1), 0.5)
    out["cls"] = np.select([n_r + n_c < k, n_r == k, n_c == k], [MISSING, REVERSED, CONFIRMED], CONTESTED)
    return out


def load_pairs(folder: Path, items: pd.DataFrame, prompt: str | None = None) -> pd.DataFrame:
    """Return the pair table of a run, as ``pair_table``."""
    return pair_table(items, load_codes(folder, items.item_key.tolist(), prompt))


def main() -> int:
    """Run the panel in runs/panel/ until every job is final, the budget is spent, a HALT or Ctrl-C."""
    pairs = panel_pairs(ultrafeedback.load_ranked_pairs())
    texts = texts_of(pairs)
    jobs = [{"item_key": k, "order": o} for k in pairs.item_key for o in config.ORDERS]
    api_key = openrouter.read_api_key()

    def message(job: Job) -> str:
        return render(config.PROMPT, texts[job["item_key"]], job["order"])

    reason = run_jobs(config.PANEL_DIR, config.BUDGET_USD, jobs, message, openrouter.http_transport(api_key), api_key)
    return int(reason in ("halt", "error"))


if __name__ == "__main__":
    sys.exit(main())
