"""Score the judges' logged replies: per-prompt tables in runs/eval and results/eval_benchmarks.csv (no call)."""

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from pydantic import JsonValue

import audit_dpo.cache
import audit_dpo.config
import audit_dpo.log
from audit_dpo.eval import alpaca_eval, arena_hard, config, jobs, mt_bench

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "eval_benchmarks.csv"

Generations = dict[str, list[jobs.Generation]]
UNANSWERED = ["to_send", "error"]  # the calls with no reply yet


def reply_columns(item: jobs.Generation, turn: int) -> dict[str, JsonValue]:
    """Return one reply's length, its special tokens that decoding removed, whether it is empty, and how it ended."""
    return {
        "reply_chars": len(item.responses[turn - 1]),
        "reply_tokens": item.response_tokens[turn - 1] if item.response_tokens else None,
        "reply_special_tokens": item.special_tokens[turn - 1] if item.special_tokens else None,
        "reply_empty": not item.responses[turn - 1].strip(),
        "reply_finish": item.finish_reasons[turn - 1],
    }


def alpaca_eval_rows(generations: Generations, judge: str, last: jobs.Last) -> pd.DataFrame:
    """Return one row per AlpacaEval instruction: its preference (NaN if none), both answers' lengths, its state."""
    reference = pd.read_json(audit_dpo.config.INPUTS["alpaca_eval_reference"].path)
    items, item_jobs = generations["alpaca_eval"], jobs.alpaca_eval_jobs(generations["alpaca_eval"])
    rows = []
    for i, (item, job, ref) in enumerate(zip(items, item_jobs, reference.itertuples(), strict=True)):
        status, line = jobs.state(job, judge, last)
        switched = alpaca_eval.switched(ref.instruction)
        logprobs = alpaca_eval.token_logprobs(line["logprobs"]) if status == "ok" else None
        preference = job.unjudged if status == "unjudged" else math.nan
        if logprobs is not None:
            preference = alpaca_eval.preference(logprobs, switched)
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


def mt_bench_rows(generations: Generations, judge: str, last: jobs.Last) -> pd.DataFrame:
    """Return one row per MT-Bench question and turn: its rating (-1 if none), the reply's length, its state."""
    items = {item.prompt_id: item for item in generations["mt_bench"]}
    rows = []
    for job in jobs.mt_bench_jobs(generations["mt_bench"]):
        item, (status, line) = items[job.prompt_id], jobs.state(job, judge, last)
        rating = mt_bench.rating(line["text"]) if status == "ok" else -1.0
        rows.append(
            {
                "prompt_id": job.prompt_id,
                "question_id": int(job.prompt_id.removeprefix("mt_")),
                "category": item.category,
                "turn": job.turn,
                "uses_reference": item.category in mt_bench.NEED_REFERENCE,
                "status": "unrated" if status == "ok" and rating == -1 else status,
                "rating": rating,
                "judge_finish": line["finish_reason"] if line else None,
                **reply_columns(item, job.turn),
                "judge_model": line["model"] if line else None,
            }
        )
    return pd.DataFrame(rows)


def arena_hard_rows(generations: Generations, judge: str, last: jobs.Last) -> pd.DataFrame:
    """Return one row per Arena-Hard question and game: its verdict (None if none), its attempts, the reply's length."""
    items = {item.prompt_id: item for item in generations["arena_hard"]}
    rows = []
    for i, job in enumerate(jobs.arena_hard_jobs(generations["arena_hard"])):
        status, judgment, lines = jobs.judgment(job, judge, last)
        label = arena_hard.verdict(judgment)[0] if status == "ok" else None
        rows.append(
            {
                "prompt_id": job.prompt_id,
                "question_index": i // 2,  # the pinned order, both games of a question in turn
                "category": items[job.prompt_id].category,
                "game": job.turn,
                "status": "no_verdict" if status == "ok" and label not in arena_hard.LABELS else status,
                "verdict": label,
                "attempts": len(lines),
                "judge_finish": lines[-1]["finish_reason"] if lines else None,
                **reply_columns(items[job.prompt_id], 1),
                "judge_model": lines[-1]["model"] if lines else None,
            }
        )
    return pd.DataFrame(rows)


def alpaca_eval_scores(rows: pd.DataFrame, gamed: pd.DataFrame) -> dict[str, float | int]:
    """Return AlpacaEval's raw, discrete and length-controlled win rates, the LC fit's C, NaN if none, and the gaps."""
    names = ("win_rate", "standard_error", "discrete_win_rate", "n_total", "lc_win_rate", "lc_se", "lc_c")
    scores = {f"ae_{k}": np.nan for k in names}
    if (rows.status == "ok").any():
        rates = alpaca_eval.win_rates(rows.preference)
        lc = alpaca_eval.lc_win_rate(rows, gamed)
        scores = {f"ae_{k}": v for k, v in zip(names, [*(rates[k] for k in names[:4]), *lc], strict=True)}
    gaps = {"ae_n_missing": int(rows.preference.isna().sum()), "ae_n_rejected": int((rows.status == "rejected").sum())}
    return scores | gaps


def mt_bench_scores(rows: pd.DataFrame) -> dict[str, float | int]:
    """Return MT-Bench's turn and overall means, and the turns rated, unrated (no rating), rejected and unanswered."""
    counts = {f"mt_n_{status}": int((rows.status == status).sum()) for status in ("unrated", "rejected")}
    unanswered = int(rows.status.isin(UNANSWERED).sum())
    return {f"mt_{k}": v for k, v in mt_bench.scores(rows).items()} | counts | {"mt_n_unanswered": unanswered}


def arena_hard_scores(rows: pd.DataFrame) -> dict[str, float | int]:
    """Return Arena-Hard's win rate against gpt-4-0314 and show_result's 95% interval, NaN if none, and the gaps."""
    names = ("win_rate", "ci95_low", "ci95_high")
    scores = {f"ah_{k}": np.nan for k in names}
    battles = arena_hard.battles(rows.assign(model="run"))
    if len(battles):
        found = arena_hard.leaderboard(battles).iloc[0]
        scores = {f"ah_{k}": found[column] for k, column in zip(names, ("win_rate", "lower", "upper"), strict=True)}
    return scores | {
        "ah_n_verdicts": int((rows.status == "ok").sum()),
        "ah_n_no_verdict": int((rows.status == "no_verdict").sum()),
        "ah_n_rejected": int((rows.status == "rejected").sum()),
        "ah_n_unanswered": int(rows.status.isin(UNANSWERED).sum()),
        "ah_n_second_attempts": int((rows.attempts == 2).sum()),
    }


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
    """Return the numpy and scikit-learn the length-controlled fit ran with."""
    return {"numpy": np.__version__, "scikit_learn": sklearn.__version__}


def run_columns(run: str, judge: str) -> dict[str, str | int]:
    """Return a run's model, arm and seed, and the judge, as the tables and the results carry them."""
    model, arm, seed = run.split("/")
    return {"model": model, "arm": arm, "seed": int(seed.removeprefix("seed")), "judge": judge}


def summary(
    head: dict[str, str | int], tables: dict[str, pd.DataFrame], gamed: pd.DataFrame, cost: float
) -> dict[str, JsonValue]:
    """Return one results row: the run and judge, each benchmark's scores and replies, cost, completeness, versions."""
    alpaca, mt = tables["alpaca_eval"], tables["mt_bench"]
    scores = alpaca_eval_scores(alpaca, gamed) | mt_bench_scores(mt)
    replies = lengths(alpaca, "ae") | lengths(mt[mt.turn == 1], "mt_turn_1") | lengths(mt[mt.turn == 2], "mt_turn_2")
    replies |= reply_shares(alpaca, "ae") | reply_shares(mt, "mt")
    if "arena_hard" in tables:  # Arena-Hard's columns are empty for a run with no replies to it
        arena = tables["arena_hard"]
        scores |= arena_hard_scores(arena)
        once = arena[arena.game == 1]  # both games judge the same reply
        replies |= lengths(once, "ah") | reply_shares(once, "ah")
    answered = not pd.concat([table.status for table in tables.values()]).isin(UNANSWERED).any()
    complete = answered and tables.keys() >= jobs.COUNTS.keys() - {
        jobs.NOT_RUN
    }  # every benchmark run, every call answered
    run = {"cost_usd": cost, "complete": complete}  # the cost of every attempt, retries included
    return head | scores | replies | run | environment()


def judged(root: Path, pulled: dict[str, Generations]) -> dict[tuple[str, str], pd.DataFrame]:
    """Return the logged calls of each run and judge given a row: a retired judge's judged runs, a sent one's models."""
    calls = {(run, judge): jobs.read_calls(root, run, judge) for run in pulled for judge in config.JUDGES}
    begun = {(run.split("/")[0], judge) for (run, judge), logged in calls.items() if not logged.empty}
    kept = {}
    for (run, judge), logged in calls.items():
        if logged.empty and (judge in config.RETIRED or (run.split("/")[0], judge) not in begun):
            continue  # a retired judge that never judged this run, or a model this judge has not begun
        if logged.empty:  # its row is incomplete, so the figures and tables wait for it
            logger.warning("%s has judged other %s runs but not %s yet", judge, run.split("/")[0], run)
        kept[(run, judge)] = logged
    return kept


def scored(
    judged_calls: dict[tuple[str, str], pd.DataFrame], pulled: dict[str, Generations], gamed: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Return the per-prompt tables of every run and judge with calls, then the results, one row each, as results."""
    tables, results = {name: [] for name in jobs.COUNTS}, []
    rows = {"alpaca_eval": alpaca_eval_rows, "mt_bench": mt_bench_rows, "arena_hard": arena_hard_rows}
    for (run, judge), calls in judged_calls.items():
        generations, head, last = pulled[run], run_columns(run, judge), jobs.last_attempts(calls)
        # A retired judge is scored only on the benchmarks it judged: it is sent no new benchmark's calls.
        kept = [name for name in jobs.COUNTS if judge not in config.RETIRED or (calls.benchmark == name).any()]
        found = {name: rows[name](generations, judge, last) for name in kept if generations[name]}
        results.append(summary(head, found, gamed, calls.cost_usd.astype(float).sum()))
        for name, table in found.items():
            tables[name].append(table.assign(**head))
        logger.info(
            "%s %s: %s", run, judge, {k: round(float(v), 2) for k, v in results[-1].items() if k.endswith("rate")}
        )
    merged = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items() if parts}
    return merged | {"results": pd.DataFrame(results)}


def score_all(
    root: Path, pulled: dict[str, Generations], gamed: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Return scored()'s tables and results, kept in runs/cache/ for the same calls, replies, gamed rows and code."""
    judged_calls = judged(root, pulled)
    inputs = [gamed.to_csv().encode()]
    inputs += [f"{run} {judge}\n{calls.to_csv()}".encode() for (run, judge), calls in judged_calls.items()]
    replies = ((run, item) for run, benchmarks in pulled.items() for items in benchmarks.values() for item in items)
    inputs += [f"{run} {item.model_dump_json()}".encode() for run, item in replies]
    tables = audit_dpo.cache.cached_tables("score", inputs, lambda: scored(judged_calls, pulled, gamed))
    results = tables.pop("results")
    return tables, results


def results_text(results: pd.DataFrame) -> str:
    """Return results/eval_benchmarks.csv's text."""
    return results.round(6).to_csv(index=False, lineterminator="\n")


def write(tables: dict[str, pd.DataFrame], results: pd.DataFrame) -> None:
    """Write the per-prompt tables to runs/eval and the results to results/eval_benchmarks.csv."""
    config.EVAL.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(config.EVAL / f"judgments_{name}.parquet", index=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(results_text(results), encoding="utf-8", newline="\n")


def main() -> None:
    """Score every pulled run for each judge that judged it, write the tables and results, log the runs not pulled."""
    pulled = jobs.pulled(audit_dpo.config.RUNS_DIR)
    if not pulled:
        raise SystemExit("score: no pulled replies under runs/ yet; run make eval-pull first")
    logger.info("not pulled yet: %s", sorted(set(jobs.expected_runs()) - set(pulled)) or "none")
    write(*score_all(audit_dpo.config.RUNS_DIR, pulled, pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path)))


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
