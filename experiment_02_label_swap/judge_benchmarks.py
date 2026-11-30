"""Send the benchmark replies to both judges (PAID): smoke or all pulled runs; a rerun sends only the calls not done."""

import itertools
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import call_log, openrouter, sampling
from experiment_02_label_swap import alpaca_eval_protocol, benchmark_jobs, config, mt_bench_protocol

logger = logging.getLogger(__name__)

# One call: a benchmark item's turn and what reaches the judge: a new reply or new judge settings are judged again,
# a new price cap or route is not.
KEYS = ["benchmark", "prompt_id", "turn", "request"]
FIELDS = [*KEYS, *openrouter.ScoredAttempt.model_fields]
REFUSED = ("HTTP 400", "HTTP 413", "HTTP 422")  # refused: the settings did not hold, unless a content filter said so
UNUSABLE = "unusable: "  # how an unusable reply's error starts, so a second one on the same call is told apart


def key(job: benchmark_jobs.Job, judge: str) -> tuple[str, str, int, str]:
    """Return a call's key: its benchmark, prompt id, turn and a fingerprint of the request fields the judge reads."""
    pin = config.BENCHMARK_JUDGES[job.benchmark][judge]
    asked = {"model": pin.model, "messages": job.messages, "max_tokens": pin.max_tokens, **pin.sampling, **pin.options}
    return job.benchmark, job.prompt_id, job.turn, sampling.hash_hex("judge request", json.dumps(asked, sort_keys=True))


def configuration(args: list[str]) -> str:
    """Return the configuration the command line names, smoke or all; stop with the usage otherwise."""
    if args not in (["smoke"], ["all"]):
        raise SystemExit("usage: python -m experiment_02_label_swap.judge_benchmarks smoke|all (both are paid)")
    return args[0]


def warn_missing() -> None:
    """Log at WARNING each expected run, a trained model's arm and seed, whose replies are not pulled."""
    for model, arm, seed in itertools.product(config.TRAINED_MODELS, config.ARMS, config.SEEDS):
        path = benchmark_jobs.generations_path(model, arm, seed)
        if not path.exists():
            logger.warning("not pulled, so not judged: %s", path)


def runs(name: str) -> dict[str, list[benchmark_jobs.Job]]:
    """Return the runs a configuration judges and their calls: "smoke", or "all" the pulled runs."""
    if name == "smoke":
        stand_in = benchmark_jobs.jobs(benchmark_jobs.stand_in("The answer is 4. Paris is the capital of France."))
        return {"smoke": [job for job in stand_in if job.prompt_id in config.SMOKE]}
    warn_missing()
    pulled = benchmark_jobs.pulled_runs()
    if not pulled:
        raise SystemExit("judge_benchmarks: no replies pulled into runs/exp2; run smoke, or all once they are")
    return pulled


def log_path(run: str, judge: str) -> Path:
    """Return a run's log for one judge: runs/exp2/eval/<judge>/<model>_<arm>_seed<k>.jsonl, or smoke.jsonl."""
    return config.EVAL / judge / f"{run.replace('/', '_')}.jsonl"


def read_calls(run: str, judge: str) -> pd.DataFrame:
    """Return every logged attempt of a run's calls to a judge, oldest first."""
    return pd.DataFrame(call_log.read_lines(log_path(run, judge)), columns=FIELDS)


def filtered(attempt: openrouter.ScoredAttempt) -> bool:
    """Return whether a provider's content filter declined the call: this prompt is not served, the rest go on."""
    return attempt.finish_reason == "content_filter" or (
        attempt.status == "rejected" and "content_filter" in (attempt.error or "")
    )


def unusable(job: benchmark_jobs.Job, attempt: openrouter.ScoredAttempt) -> str | None:
    """Return why a reply shows the judge's settings did not hold, or None if it can be scored."""
    if filtered(attempt):
        return None
    if attempt.status == "rejected" and (attempt.error or "").startswith(REFUSED):
        return f"the request was refused ({attempt.error[:120]})"
    if attempt.status != "ok":
        return None
    if job.benchmark == "alpaca_eval":
        content = attempt.logprobs.get("content") if isinstance(attempt.logprobs, dict) else None
        one = isinstance(content, list) and len(content) == 1 and isinstance(content[0].get("top_logprobs"), list)
        if not one or attempt.completion_tokens not in (None, 1):  # more tokens: the judge reasoned or wrote on
            return f"AlpacaEval wants one token and its top logprobs, got {attempt.completion_tokens} tokens"
        return None
    return None if isinstance(attempt.text, str) and attempt.text.strip() else "MT-Bench's judgment is empty"


def logged_as(attempt: openrouter.ScoredAttempt, why: str | None, again: bool) -> openrouter.ScoredAttempt:
    """Return the attempt as it is logged: filtered and repeat-unusable calls as rejected, a first unusable as error."""
    if filtered(attempt):
        return attempt.model_copy(update={"status": "rejected", "error": attempt.error or "content_filter"})
    if why is None:
        return attempt
    return attempt.model_copy(update={"status": "rejected" if again else "error", "error": UNUSABLE + why})


def send(run: str, jobs: list[benchmark_jobs.Job], judge: str, http: httpx.Client, stopped: threading.Event) -> None:
    """Send a run's calls the judge has not done, config.WORKERS at a time, logging every attempt."""
    path, lock = log_path(run, judge), threading.Lock()
    path.parent.mkdir(parents=True, exist_ok=True)
    call_log.end_torn_line(path)
    calls = read_calls(run, judge)
    done = call_log.done(calls, KEYS)
    failed = set(calls.loc[calls.error.fillna("").str.startswith(UNUSABLE), KEYS].itertuples(index=False, name=None))
    todo = [job for job in jobs if job.messages and key(job, judge) not in done]
    logger.info("%s %s: sending %s calls", judge, run, f"{len(todo):,}")

    def ask(job: benchmark_jobs.Job) -> None:
        """Send one call, logging each attempt; a first unusable reply stops every pool, a second one is rejected."""
        if stopped.is_set():
            return
        try:
            for attempt in openrouter.attempts(
                http, config.BENCHMARK_JUDGES[job.benchmark][judge], job.messages, stopped
            ):
                why, again = unusable(job, attempt), key(job, judge) in failed
                with lock:
                    call_log.append(
                        path,
                        dict(zip(KEYS, key(job, judge), strict=True)) | logged_as(attempt, why, again).model_dump(),
                    )
                if why and not again:  # the second time it is this prompt, not the settings: it is left out
                    raise SystemExit(f"stopped: {judge} {job.prompt_id} turn {job.turn}: {why}; fix it and run again")
        except BaseException:  # a stop, or Ctrl-C, ends every call not yet sent
            stopped.set()
            raise

    with ThreadPoolExecutor(config.WORKERS) as pool:
        for batch in itertools.batched(todo, 500):
            list(pool.map(ask, batch))


def judge_runs(
    judge: str, all_runs: dict[str, list[benchmark_jobs.Job]], http: httpx.Client, stopped: threading.Event
) -> None:
    """Send every run's calls to one judge, one run after another, until a stop."""
    for run, jobs in all_runs.items():
        if stopped.is_set():
            return
        send(run, jobs, judge, http, stopped)


def send_all(all_runs: dict[str, list[benchmark_jobs.Job]]) -> None:
    """Send the runs' calls to both judges at once; a stop from any call, or Ctrl-C, ends both."""
    stopped = threading.Event()
    with (
        openrouter.client(audit_dpo.config.OPENROUTER_KEY_FILE) as http,
        ThreadPoolExecutor(len(config.JUDGES)) as pool,
    ):
        futures = [pool.submit(judge_runs, judge, all_runs, http, stopped) for judge in config.JUDGES]
        try:
            while not all(f.done() for f in futures):
                time.sleep(0.5)  # a sleep, unlike a wait on the pool, lets Ctrl-C through on every system
        except BaseException:
            stopped.set()
            raise
        for future in futures:
            future.result()  # raises a judge's stop


def status(all_runs: dict[str, list[benchmark_jobs.Job]]) -> dict[str, int]:
    """Log, per judge and run, the calls done, rejected and still to send, and the cost; return the totals."""
    totals = {"ok": 0, "rejected": 0, "to_send": 0}
    for judge in config.JUDGES:
        for run, jobs in all_runs.items():
            calls = read_calls(run, judge)
            last = calls.drop_duplicates(KEYS, keep="last").set_index(KEYS).status.to_dict()
            states = [last.get(key(job, judge), "to_send") for job in jobs if job.messages]
            counts = {s: sum(x == s for x in states) for s in ("ok", "rejected")}
            counts["to_send"] = len(states) - counts["ok"] - counts["rejected"]
            totals = {s: totals[s] + counts[s] for s in totals}
            logger.info(
                "%s %s: %s ok, %s rejected, %s to send, $%.2f", judge, run, *counts.values(), calls.cost_usd.sum()
            )
    return totals


def unscored(all_runs: dict[str, list[benchmark_jobs.Job]]) -> int:
    """Return how many ok replies give no score: AlpacaEval with no m or M in its top logprobs, MT-Bench unrated."""
    misses = 0
    for judge in config.JUDGES:
        for run in all_runs:
            ok = read_calls(run, judge).query("status == 'ok'")
            alpaca = ok[ok.benchmark == "alpaca_eval"].logprobs.map(alpaca_eval_protocol.token_logprobs)
            mt = ok[ok.benchmark == "mt_bench"].text.map(mt_bench_protocol.rating)
            misses += int(alpaca.isna().sum()) + int((mt == -1).sum())
    return misses


def main(name: str) -> None:
    """Judge a configuration's runs and log where each stands; a smoke run fails unless every call gave a score."""
    all_runs = runs(name)
    send_all(all_runs)
    totals = status(all_runs)
    if name == "smoke" and (totals["rejected"] + totals["to_send"] or unscored(all_runs)):
        raise SystemExit(f"smoke: not every call came back with a score: {totals}, {unscored(all_runs)} unscored")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main(configuration(sys.argv[1:]))
