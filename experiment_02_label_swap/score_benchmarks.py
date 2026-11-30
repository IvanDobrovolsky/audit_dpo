"""Score the judges' logged replies: per-prompt tables in runs/exp2/eval and results/benchmarks.csv (no call)."""

import logging
import math
import platform
import sys

import numpy as np
import pandas as pd
import sklearn
from pydantic import JsonValue

import audit_dpo.config
import audit_dpo.log
from experiment_02_label_swap import (
    alpaca_eval_protocol,
    benchmark_jobs,
    config,
    judge_benchmarks,
    mt_bench_protocol,
)

logger = logging.getLogger(__name__)

Generations = dict[str, list[benchmark_jobs.Generation]]
Last = dict[tuple[str, str, int, str], dict[str, JsonValue]]  # each call's last logged attempt, by its key
UNANSWERED = ["to_send", "error"]  # the calls with no reply yet


def state(job: benchmark_jobs.Job, judge: str, last: Last) -> tuple[str, dict[str, JsonValue] | None]:
    """Return where a call stands, "unjudged", "to_send", or its last attempt's status, and that attempt."""
    if job.unjudged is not None:
        return "unjudged", None
    line = last.get(judge_benchmarks.key(job, judge))
    return ("to_send", None) if line is None else (str(line["status"]), line)


def reply_columns(item: benchmark_jobs.Generation, turn: int) -> dict[str, JsonValue]:
    """Return one reply's length, its special tokens that decoding removed, whether it is empty, and how it ended."""
    return {
        "reply_chars": len(item.responses[turn - 1]),
        "reply_tokens": item.response_tokens[turn - 1] if item.response_tokens else None,
        "reply_special_tokens": item.special_tokens[turn - 1] if item.special_tokens else None,
        "reply_empty": not item.responses[turn - 1].strip(),
        "reply_finish": item.finish_reasons[turn - 1],
    }


def alpaca_eval_rows(generations: Generations, judge: str, last: Last) -> pd.DataFrame:
    """Return one row per AlpacaEval instruction: its preference (NaN if none), both answers' lengths, its state."""
    reference = pd.read_json(audit_dpo.config.INPUTS["alpaca_eval_reference"].path)
    items, jobs = generations["alpaca_eval"], benchmark_jobs.alpaca_eval_jobs(generations["alpaca_eval"])
    rows = []
    for i, (item, job, ref) in enumerate(zip(items, jobs, reference.itertuples(), strict=True)):
        status, line = state(job, judge, last)
        switched = alpaca_eval_protocol.switched(ref.instruction)
        logprobs = alpaca_eval_protocol.token_logprobs(line["logprobs"]) if status == "ok" else None
        preference = job.unjudged if status == "unjudged" else math.nan
        if logprobs is not None:
            preference = alpaca_eval_protocol.preference(logprobs, switched)
        rows.append(
            {
                "prompt_id": item.prompt_id,
                "alpaca_index": i,
                "status": "no_preference" if status == "ok" and logprobs is None else status,
                "switched": switched,
                "preference": preference,
                "reference_chars": len(ref.output),
                **reply_columns(item, 1),
                "judge_model": line["model"] if line else None,
            }
        )
    return pd.DataFrame(rows)


def mt_bench_rows(generations: Generations, judge: str, last: Last) -> pd.DataFrame:
    """Return one row per MT-Bench question and turn: its rating (-1 if none), the reply's length, its state."""
    items = {item.prompt_id: item for item in generations["mt_bench"]}
    rows = []
    for job in benchmark_jobs.mt_bench_jobs(generations["mt_bench"]):
        item, (status, line) = items[job.prompt_id], state(job, judge, last)
        rating = mt_bench_protocol.rating(line["text"]) if status == "ok" else -1.0
        rows.append(
            {
                "prompt_id": job.prompt_id,
                "question_id": int(job.prompt_id.removeprefix("mt_")),
                "category": item.category,
                "turn": job.turn,
                "uses_reference": item.category in mt_bench_protocol.NEED_REFERENCE,
                "status": "unrated" if status == "ok" and rating == -1 else status,
                "rating": rating,
                "judge_finish": line["finish_reason"] if line else None,
                **reply_columns(item, job.turn),
                "judge_model": line["model"] if line else None,
            }
        )
    return pd.DataFrame(rows)


def alpaca_eval_scores(rows: pd.DataFrame, gamed: pd.DataFrame) -> dict[str, float | int]:
    """Return AlpacaEval's raw, discrete and length-controlled win rates, NaN if the judge scored none, and the gaps."""
    names = ("win_rate", "standard_error", "discrete_win_rate", "n_total", "lc_win_rate", "lc_se")
    scores = {f"ae_{k}": np.nan for k in names}
    if (rows.status == "ok").any():
        rates = alpaca_eval_protocol.win_rates(rows.preference)
        lc = alpaca_eval_protocol.lc_win_rate(rows, gamed)[:2]
        scores = {f"ae_{k}": v for k, v in zip(names, [*(rates[k] for k in names[:4]), *lc], strict=True)}
    gaps = {"ae_n_missing": int(rows.preference.isna().sum()), "ae_n_rejected": int((rows.status == "rejected").sum())}
    return scores | gaps


def mt_bench_scores(rows: pd.DataFrame) -> dict[str, float | int]:
    """Return MT-Bench's turn and overall means, and the turns rated, unrated (no rating), rejected and unanswered."""
    counts = {f"mt_n_{status}": int((rows.status == status).sum()) for status in ("unrated", "rejected")}
    unanswered = int(rows.status.isin(UNANSWERED).sum())
    return {f"mt_{k}": v for k, v in mt_bench_protocol.scores(rows).items()} | counts | {"mt_n_unanswered": unanswered}


def lengths(rows: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Return the replies' mean and standard deviation of tokens and characters, and the share cut at the cap."""
    tokens = rows.reply_tokens.astype(float)
    return {
        f"{prefix}_reply_tokens_mean": tokens.mean(),
        f"{prefix}_reply_tokens_std": tokens.std(),
        f"{prefix}_reply_chars_mean": rows.reply_chars.mean(),
        f"{prefix}_reply_chars_std": rows.reply_chars.std(),
        f"{prefix}_share_at_cap": (rows.reply_finish == "length").mean(),
    }


def reply_shares(rows: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Return the share of replies with special tokens removed in decoding (NaN if not recorded), and of empty ones."""
    special = rows.reply_special_tokens.astype(float)
    return {
        f"{prefix}_share_special_tokens": (special > 0).astype(float).where(special.notna()).mean(),
        f"{prefix}_share_empty": rows.reply_empty.mean(),
    }


def environment() -> dict[str, str]:
    """Return what the LC's folds depend on: GroupKFold breaks ties by numpy's argsort, which can vary by platform."""
    return {
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": f"{sys.platform}-{platform.machine()}",
    }


def run_columns(run: str, judge: str) -> dict[str, str | int]:
    """Return a run's model, arm and seed, and the judge, as the tables and the results carry them."""
    model, arm, seed = run.split("/")
    return {"model": model, "arm": arm, "seed": int(seed.removeprefix("seed")), "judge": judge}


def summary(
    head: dict[str, str | int], alpaca: pd.DataFrame, mt: pd.DataFrame, gamed: pd.DataFrame, cost: float
) -> dict[str, JsonValue]:
    """Return one results row: the run and judge, both benchmarks' scores and replies, cost, completeness, versions."""
    scores = alpaca_eval_scores(alpaca, gamed) | mt_bench_scores(mt)
    replies = lengths(alpaca, "ae") | lengths(mt[mt.turn == 1], "mt_turn_1") | lengths(mt[mt.turn == 2], "mt_turn_2")
    replies |= reply_shares(alpaca, "ae") | reply_shares(mt, "mt")
    complete = not pd.concat([alpaca.status, mt.status]).isin(UNANSWERED).any()  # every call answered
    run = {"cost_usd": cost, "complete": complete}  # the cost of every attempt, retries included
    return head | scores | replies | run | environment()


def score_all(pulled: dict[str, Generations], gamed: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return the per-prompt tables of every run and judge, and the results, one row per run and judge."""
    tables, results = {"alpaca_eval": [], "mt_bench": []}, []
    for run, generations in pulled.items():
        for judge in config.JUDGES:
            calls, head = judge_benchmarks.read_calls(run, judge), run_columns(run, judge)
            last = {tuple(r[k] for k in judge_benchmarks.KEYS): r for r in calls.to_dict("records")}  # the last wins
            alpaca, mt = alpaca_eval_rows(generations, judge, last), mt_bench_rows(generations, judge, last)
            results.append(summary(head, alpaca, mt, gamed, calls.cost_usd.astype(float).sum()))
            tables["alpaca_eval"].append(alpaca.assign(**head))
            tables["mt_bench"].append(mt.assign(**head))
            logger.info("%s %s: %s", run, judge, {k: v for k, v in results[-1].items() if k.endswith("rate")})
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}, pd.DataFrame(results)


def write(tables: dict[str, pd.DataFrame], results: pd.DataFrame) -> None:
    """Write the per-prompt tables to runs/exp2/eval and the results to results/benchmarks.csv."""
    config.EVAL.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(config.EVAL / f"judgments_{name}.parquet", index=False)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    results.round(6).to_csv(config.RESULTS / "benchmarks.csv", index=False, lineterminator="\n")


def main() -> None:
    """Score every pulled run for each judge, write the tables and the results, and log the runs not pulled."""
    pulled = benchmark_jobs.pulled()
    if not pulled:
        raise SystemExit("score_benchmarks: no pulled replies under runs/exp2 yet")
    expected = {f"{m}/{a}/seed{s}" for m in config.TRAINED_MODELS for a in config.ARMS for s in config.SEEDS}
    logger.info("not pulled yet: %s", sorted(expected - set(pulled)) or "none")
    write(*score_all(pulled, pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)))


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
