"""Send the benchmark replies to both judges (PAID): smoke or all pulled runs; a rerun sends only the calls not done."""

import itertools
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

import audit_dpo.config
import audit_dpo.log
from audit_dpo import openrouter
from audit_dpo.eval import alpaca_eval, arena_hard, config, jobs, mt_bench

logger = logging.getLogger(__name__)

REFUSED = ("HTTP 400", "HTTP 413", "HTTP 422")  # refused: the settings did not hold, unless a content filter said so
UNUSABLE = "unusable: "  # how an unusable reply's error starts, so a second one on the same call is told apart


def configuration(args: list[str]) -> str:
    """Return the configuration the command line names, smoke or all; stop with the usage otherwise."""
    if args not in (["smoke"], ["all"]):
        raise SystemExit("usage: python -m audit_dpo.eval.judge smoke|all (both are paid)")
    return args[0]


def warn_missing() -> None:
    """Log at WARNING each expected run, a trained model's arm and seed, whose replies are not pulled."""
    for model, arm, seed in itertools.product(
        audit_dpo.config.TRAINED_MODELS, audit_dpo.config.ARMS, audit_dpo.config.SEEDS
    ):
        path = jobs.generations_path(audit_dpo.config.RUNS_DIR, model, arm, seed)
        if not path.exists():
            logger.warning("not pulled, so not judged: %s", path)


def runs(name: str) -> dict[str, list[jobs.Job]]:
    """Return the runs a configuration judges and their calls: "smoke", or "all" the pulled runs."""
    if name == "smoke":
        stand_in = jobs.jobs(jobs.stand_in("The answer is 4. Paris is the capital of France."))
        return {"smoke": [job for job in stand_in if job.prompt_id in config.SMOKE]}
    warn_missing()
    pulled = jobs.pulled_runs(audit_dpo.config.RUNS_DIR)
    if not pulled:
        raise SystemExit("judge: no replies pulled into runs/; run smoke, or all once they are")
    return pulled


def filtered(attempt: openrouter.ScoredAttempt) -> bool:
    """Return whether a provider's content filter declined the call: this prompt is not served, the rest go on."""
    return attempt.finish_reason == "content_filter" or (
        attempt.status == "rejected" and "content_filter" in (attempt.error or "")
    )


def unusable(job: jobs.Job, attempt: openrouter.ScoredAttempt) -> str | None:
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
    return None if isinstance(attempt.text, str) and attempt.text.strip() else "the judgment is empty"


def logged_as(attempt: openrouter.ScoredAttempt, why: str | None, again: bool) -> openrouter.ScoredAttempt:
    """Return the attempt as it is logged: filtered and repeat-unusable calls as rejected, a first unusable as error."""
    if filtered(attempt):
        return attempt.model_copy(update={"status": "rejected", "error": attempt.error or "content_filter"})
    if why is None:
        return attempt
    return attempt.model_copy(update={"status": "rejected" if again else "error", "error": UNUSABLE + why})


def send(run: str, run_jobs: list[jobs.Job], judge: str, http: httpx.Client, stopped: threading.Event) -> None:
    """Send a run's calls the judge has not done, config.WORKERS at a time, logging every attempt."""
    path, lock = jobs.log_path(audit_dpo.config.RUNS_DIR, run, judge), threading.Lock()
    path.parent.mkdir(parents=True, exist_ok=True)
    openrouter.end_torn_line(path)
    calls = jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge)
    done = openrouter.done(calls, jobs.KEYS)
    failed = set(
        calls.loc[calls.error.fillna("").str.startswith(UNUSABLE), jobs.KEYS].itertuples(index=False, name=None)
    )
    todo = [job for job in run_jobs if job.messages and jobs.key(job, judge) not in done]
    logger.info("%s %s: sending %s calls", judge, run, f"{len(todo):,}")

    def ask(job: jobs.Job) -> None:
        """Send one call, logging each attempt; a first unusable reply stops every pool, a second one is rejected."""
        if stopped.is_set():
            return
        try:
            for attempt in openrouter.attempts(
                http, config.BENCHMARK_JUDGES[job.benchmark][judge], job.messages, stopped
            ):
                why, again = unusable(job, attempt), jobs.key(job, judge) in failed
                with lock:
                    openrouter.append(
                        path,
                        dict(zip(jobs.KEYS, jobs.key(job, judge), strict=True))
                        | logged_as(attempt, why, again).model_dump(),
                    )
                if why and not again:  # the second time it is this prompt, not the settings: it is left out
                    raise SystemExit(f"stopped: {judge} {job.prompt_id} turn {job.turn}: {why}; fix it and run again")
        except BaseException:  # a stop, or Ctrl-C, ends every call not yet sent
            stopped.set()
            raise

    with ThreadPoolExecutor(config.WORKERS) as pool:
        for batch in itertools.batched(todo, 500):
            list(pool.map(ask, batch))


def judge_runs(judge: str, all_runs: dict[str, list[jobs.Job]], http: httpx.Client, stopped: threading.Event) -> None:
    """Send every run's calls to one judge, one run after another, then the second attempts they need, until a stop."""
    for run, run_jobs in all_runs.items():
        if stopped.is_set():
            return
        send(run, run_jobs, judge, http, stopped)
        again = jobs.follow_ups(
            run_jobs, judge, jobs.last_attempts(jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge))
        )
        if again and not stopped.is_set():
            send(run, again, judge, http, stopped)


def send_all(all_runs: dict[str, list[jobs.Job]]) -> None:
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


def status(all_runs: dict[str, list[jobs.Job]]) -> dict[str, int]:
    """Log, per judge and run, the calls done, rejected and still to send, and the cost; return the totals."""
    totals = {"ok": 0, "rejected": 0, "to_send": 0}
    for judge in config.JUDGES:
        for run, run_jobs in all_runs.items():
            calls = jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge)
            last = jobs.last_attempts(calls)
            sent = run_jobs + jobs.follow_ups(run_jobs, judge, last)
            states = [jobs.state(job, judge, last)[0] for job in sent if job.messages]
            counts = {s: sum(x == s for x in states) for s in ("ok", "rejected")}
            counts["to_send"] = len(states) - counts["ok"] - counts["rejected"]
            totals = {s: totals[s] + counts[s] for s in totals}
            logger.info(
                "%s %s: %s ok, %s rejected, %s to send, $%.2f", judge, run, *counts.values(), calls.cost_usd.sum()
            )
    return totals


def unscored(all_runs: dict[str, list[jobs.Job]]) -> int:
    """Return how many answered calls give no score: AlpacaEval with no m or M, MT-Bench or Arena-Hard with no label."""
    misses = 0
    for judge in config.JUDGES:
        for run, run_jobs in all_runs.items():
            last = jobs.last_attempts(jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge))
            now = [last.get(jobs.key(job, judge)) for job in run_jobs if job.messages]  # the current calls' last tries
            ok = [line for line in now if line is not None and line["status"] == "ok"]
            alpaca = [alpaca_eval.token_logprobs(x["logprobs"]) for x in ok if x["benchmark"] == "alpaca_eval"]
            mt = [mt_bench.rating(x["text"]) for x in ok if x["benchmark"] == "mt_bench"]
            games = [jobs.judgment(job, judge, last) for job in run_jobs if job.benchmark == "arena_hard"]
            arena = [arena_hard.verdict(text)[0] for status, text, _ in games if status == "ok"]
            misses += sum(v is None for v in alpaca) + mt.count(-1) + sum(v not in arena_hard.LABELS for v in arena)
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
