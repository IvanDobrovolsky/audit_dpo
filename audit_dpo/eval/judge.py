"""Send the pulled runs' benchmark replies to each judge not retired (PAID); a rerun sends only the calls not done."""

import itertools
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import openai_api, openrouter
from audit_dpo.eval import config, jobs

logger = logging.getLogger(__name__)

REFUSED = ("HTTP 400", "HTTP 413", "HTTP 422")  # refused: the settings did not hold, unless a content filter said so
UNUSABLE = "unusable: "  # how an unusable reply's error starts, so a second one on the same call is told apart


def warn_missing() -> None:
    """Log at WARNING each expected run, a trained model's arm and seed, whose replies are not pulled."""
    for parts in jobs.expected_runs().values():
        path = jobs.generations_path(audit_dpo.config.RUNS_DIR, *parts)
        if not path.exists():
            logger.warning("not pulled, so not judged: %s", path)


def runs() -> dict[str, list[jobs.Job]]:
    """Return the pulled runs and their calls, once the published ones are found unchanged or extended."""
    jobs.check_extends_pinned(audit_dpo.config.RUNS_DIR)
    warn_missing()
    pulled = jobs.pulled_runs(audit_dpo.config.RUNS_DIR)
    if not pulled:
        raise SystemExit("judge: no replies pulled into runs/ yet; run make eval-pull first")
    return pulled


def filtered(attempt: openrouter.ScoredAttempt) -> bool:
    """Return whether a provider's content filter declined the call: this prompt is not served, the rest go on."""
    return attempt.finish_reason == "content_filter" or (
        attempt.status == "rejected" and "content_filter" in (attempt.error or "")
    )


def sent_judges() -> list[str]:
    """Return the judges calls go to: every judge but the retired ones."""
    return [name for name in config.JUDGES if name not in config.RETIRED]


def unusable(job: jobs.Job, judge: str, attempt: openrouter.ScoredAttempt) -> str | None:
    """Return why a reply shows the judge's settings did not hold, or None if it can be scored."""
    if filtered(attempt):
        return None
    if attempt.status == "rejected" and (attempt.error or "").startswith(REFUSED):
        return f"the request was refused ({attempt.error[:120]})"
    if attempt.status != "ok":
        return None
    if job.benchmark == "alpaca_eval":
        pin = config.ALPACA_EVAL_JUDGES[judge]
        content = attempt.logprobs.get("content") if isinstance(attempt.logprobs, dict) else None
        one = isinstance(content, list) and len(content) == 1 and isinstance(content[0].get("top_logprobs"), list)
        if not one or (attempt.completion_tokens or 0) > pin.max_tokens:  # more: the judge reasoned or wrote on
            return f"AlpacaEval wants one token and its top logprobs, got {attempt.completion_tokens} tokens"
        if len(content[0]["top_logprobs"]) != pin.options["top_logprobs"]:  # fewer make the preference 0 or 1
            return f"AlpacaEval wants {pin.options['top_logprobs']} top logprobs, got {len(content[0]['top_logprobs'])}"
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
            pin = config.BENCHMARK_JUDGES[job.benchmark][judge]
            for attempt in config.API[judge].attempts(http, pin, job.messages, stopped):
                why, again = unusable(job, judge, attempt), jobs.key(job, judge) in failed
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
    """Send its runs' calls to one judge, one run after another, then the second attempts they need, until a stop."""
    for run, run_jobs in all_runs.items():
        if stopped.is_set():
            return
        send(run, run_jobs, judge, http, stopped)
        again = jobs.follow_ups(
            run_jobs, judge, jobs.last_attempts(jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge))
        )
        if again and not stopped.is_set():
            send(run, again, judge, http, stopped)


def counts(run_jobs: list[jobs.Job], judge: str, calls: pd.DataFrame) -> dict[str, int]:
    """Return a run's calls to a judge done, rejected and to send, the second attempts Arena-Hard needs included."""
    last = jobs.last_attempts(calls)
    sent = run_jobs + jobs.follow_ups(run_jobs, judge, last)
    states = [jobs.state(job, judge, last)[0] for job in sent if job.messages]
    found = {s: sum(x == s for x in states) for s in ("ok", "rejected")}
    return found | {"to_send": len(states) - found["ok"] - found["rejected"]}


def arena_hard_waits(pulled: dict[str, list[jobs.Job]], model: str) -> list[str]:
    """Return what a model's Arena-Hard-Auto, judged last, waits for: its runs not pulled, and their other calls owed."""
    root = audit_dpo.config.RUNS_DIR
    runs = [run for run, (owner, _, _) in jobs.expected_runs().items() if owner == model]
    missing = [run for run in runs if run not in pulled]
    others = {run: [job for job in pulled[run] if job.benchmark != jobs.NOT_RUN] for run in runs if run in pulled}
    owed = {
        f"{judge} {run}": counts(found, judge, jobs.read_calls(root, run, judge))["to_send"]
        for judge in sent_judges()
        for run, found in others.items()
    }
    return [f"{run} has no replies" for run in missing] + [f"{name} owes {n} calls" for name, n in owed.items() if n]


def send_all(all_runs: dict[str, list[jobs.Job]]) -> None:
    """Send the runs' calls to each judge not retired, through its API, all at once; a stop or Ctrl-C ends them all."""
    models = sorted(
        {run.split("/")[0] for run, found in all_runs.items() if jobs.NOT_RUN in {j.benchmark for j in found}}
    )
    pulled = jobs.pulled_runs(audit_dpo.config.RUNS_DIR) if models else {}
    if waits := [wait for model in models for wait in arena_hard_waits(pulled, model)]:
        shown = "; ".join(waits[:6]) + (f"; and {len(waits) - 6} more" if len(waits) > 6 else "")
        raise SystemExit(
            f"judge: Arena-Hard-Auto is judged last, and it waits for: {shown}. Take its models out of "
            "eval/config.py's ARENA_HARD_MODELS until then; nothing was sent"
        )
    stopped, judges = threading.Event(), sent_judges()
    with (
        openrouter.client(audit_dpo.config.OPENROUTER_KEY_FILE) as routed,
        openai_api.client(audit_dpo.config.OPENAI_KEY_FILE) as direct,
        ThreadPoolExecutor(len(judges)) as pool,
    ):
        http = {openrouter: routed, openai_api: direct}
        futures = [pool.submit(judge_runs, judge, all_runs, http[config.API[judge]], stopped) for judge in judges]
        try:
            while not all(f.done() for f in futures):
                time.sleep(0.5)  # a sleep, unlike a wait on the pool, lets Ctrl-C through on every system
        except BaseException:
            stopped.set()
            raise
        for future in futures:
            future.result()  # raises a judge's stop


def status(all_runs: dict[str, list[jobs.Job]]) -> dict[str, int]:
    """Log, per judge not retired and per run, the calls done, rejected and to send, and the cost; return the totals."""
    totals = {"ok": 0, "rejected": 0, "to_send": 0}
    for judge in sent_judges():
        for run, run_jobs in all_runs.items():
            calls = jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge)
            found = counts(run_jobs, judge, calls)
            totals = {s: totals[s] + found[s] for s in totals}
            logger.info(
                "%s %s: %s ok, %s rejected, %s to send, $%.2f", judge, run, *found.values(), calls.cost_usd.sum()
            )
    return totals


def model_runs(models: tuple[str, ...]) -> dict[str, list[jobs.Job]]:
    """Return the pulled runs of the models named, or of every model if none is, and their calls."""
    if unknown := sorted(set(models) - set(audit_dpo.config.MODEL_ARMS)):
        raise SystemExit(f"judge: no model {unknown}; name any of {', '.join(audit_dpo.config.MODEL_ARMS)}")
    return {run: calls for run, calls in runs().items() if not models or run.split("/")[0] in models}


def main(models: tuple[str, ...] = ()) -> None:
    """Judge the pulled runs of the models named (judge.py qwen3-1.7b), or of every model, and log where each stands."""
    all_runs = model_runs(models)
    send_all(all_runs)
    status(all_runs)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main(tuple(sys.argv[1:]))
