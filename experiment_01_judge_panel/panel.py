"""Send every H50 and E20 pair to the three judges in both orders (PAID); a rerun sends only the jobs not done yet."""

import itertools
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow as pa

import audit_dpo.log
from audit_dpo import ultrafeedback
from experiment_01_judge_panel import config, openrouter

logger = logging.getLogger(__name__)

JOB = ["item_key", "order", "prompt"]  # one job: a pair (its prompt_id), an answer order and a prompt name
FIELDS = [*JOB, *openrouter.Attempt.model_fields]  # one answer: a job and one call attempt
TABLE = pa.schema([("judge", pa.string()), *((f, pa.float64() if f == "cost_usd" else pa.string()) for f in FIELDS)])
Job = tuple[str, str, str]
Texts = dict[str, tuple[str, str, str]]  # item_key -> (instruction, UF-chosen, UF-rejected)


def panel_pairs() -> pd.DataFrame:
    """Return the H50 and E20 pairs, easiest first, each keyed by its prompt_id as item_key."""
    pairs = ultrafeedback.load_ranked_pairs()
    pairs = pairs[pairs.slice.isin(config.SLICES)].reset_index(drop=True)
    return pairs.assign(item_key=pairs.prompt_id, tie=pairs.tie.astype(int))


def texts_of(pairs: pd.DataFrame) -> Texts:
    """Return each pair's instruction, UF-chosen answer and UF-rejected answer by item_key."""
    texts = zip(pairs.instruction, pairs.chosen_text, pairs.rejected_text, strict=True)
    return dict(zip(pairs.item_key, texts, strict=True))


def render(texts: Texts, item_key: str, order: str) -> str:
    """Return one job's message: the prompt with the pair's texts in the order's slots, filled in a single pass."""
    instruction, chosen, rejected = texts[item_key]
    a, b = (chosen, rejected) if order == config.CHOSEN_FIRST else (rejected, chosen)
    values = {"INSTRUCTION": instruction, "RESPONSE_A": a, "RESPONSE_B": b}
    return re.sub(r"\{\{(INSTRUCTION|RESPONSE_A|RESPONSE_B)\}\}", lambda m: values[m.group(1)], config.PROMPT)


def read_answers(judge: str) -> pd.DataFrame:
    """Return a judge's answers, oldest first: the published table, then the lines logged after its newest one."""
    published = pd.read_parquet(config.ANSWERS, columns=FIELDS, filters=[("judge", "==", judge)])
    path = config.NEW_ANSWERS / f"{judge}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [line for line in lines if line.endswith("}")]  # a line torn by a crash is skipped; its job is sent again
    logged = pd.DataFrame([json.loads(line) for line in lines], columns=FIELDS)
    if published.empty:
        return logged
    newer = logged[logged.t_utc > published.t_utc.max()]  # the table holds every line up to its newest
    return pd.concat([published, newer], ignore_index=True) if len(newer) else published


def done_jobs(answers: pd.DataFrame) -> set[Job]:
    """Return the jobs whose last line is ok or rejected."""
    last = answers.drop_duplicates(JOB, keep="last")
    return set(last.loc[last.status.isin(["ok", "rejected"]), JOB].itertuples(index=False, name=None))


def end_torn_line(path: Path) -> None:
    """End a last line a crash left without its newline, so the next answer starts a line of its own."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")


def send(jobs: list[Job], texts: Texts) -> None:
    """Send each job a judge has not done, each judge with its own config.WORKERS calls in flight; a stop stops all."""
    lock, stopped = threading.Lock(), threading.Event()
    config.NEW_ANSWERS.mkdir(parents=True, exist_ok=True)

    def ask(judge: str, job: Job) -> None:
        """Send one job, logging every attempt; a stop from any judge ends every pool."""
        if stopped.is_set():
            return
        try:
            for attempt in openrouter.attempts(http, config.JUDGES[judge], render(texts, job[0], job[1])):
                with lock, open(config.NEW_ANSWERS / f"{judge}.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(zip(JOB, job, strict=True)) | attempt.model_dump()) + "\n")
        except SystemExit:
            stopped.set()
            raise

    def run(judge: str) -> None:
        """Send a judge's jobs that are not done, config.WORKERS at a time."""
        end_torn_line(config.NEW_ANSWERS / f"{judge}.jsonl")
        done = done_jobs(read_answers(judge))
        todo = [job for job in jobs if job not in done]
        logger.info("%s: sending %s jobs", judge, f"{len(todo):,}")
        with ThreadPoolExecutor(config.WORKERS) as pool:
            for batch in itertools.batched(todo, 1000):
                list(pool.map(lambda job: ask(judge, job), batch))

    with openrouter.client() as http, ThreadPoolExecutor(len(config.JUDGES)) as pool:
        list(pool.map(run, config.JUDGES))


def log_status(jobs: list[Job]) -> None:
    """Log, per judge, how many of the jobs are done and what its answers file has cost so far."""
    for judge in config.JUDGES:
        answers = read_answers(judge)
        n_done = len(done_jobs(answers) & set(jobs))
        logger.info(
            "%s: %s of %s jobs done, $%.2f spent", judge, f"{n_done:,}", f"{len(jobs):,}", answers.cost_usd.sum()
        )


def main() -> None:
    """Load the H50 and E20 pairs, make one job per pair and order, send the jobs not done, and log the status."""
    pairs = panel_pairs()
    jobs = [(key, order, "main") for key in pairs.item_key for order in config.ORDERS]
    send(jobs, texts_of(pairs))
    log_status(jobs)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
