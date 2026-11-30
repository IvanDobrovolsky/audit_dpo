"""Measure the PAP's arm differences on AlpacaEval and MT-Bench, with paired-bootstrap intervals (no call).

Reads the per-prompt tables score.py writes. Per model, seed and judge, each comparison in
config.COMPARISONS is an arm minus its baseline: the raw and LC win rates, and MT-Bench's mean rating over all turns,
turn 1 and turn 2. One generator seeded with config.BOOTSTRAP_SEED draws config.BOOTSTRAP_REPLICATES resamples, with
replacement, of the instructions and of the questions (a question with both its turns); every arm, model and judge
uses the same draws, so each difference is paired. A replicate's LC refits the GLM on the resampled rows, with each
gamed baseline's df_gamed rows resampled by the same instructions, at the C the arm's full-data cross-validation chose,
rather than cross-validating each replicate. An arm with no answered AlpacaEval call is not compared. The intervals are percentiles of the replicate
differences; the point estimates are the full-data scores, as in results/benchmarks.csv.
"""

import logging

import numpy as np
import pandas as pd
from pydantic import JsonValue

import audit_dpo.config
import audit_dpo.log
from experiment_02_label_swap import config
from experiment_02_label_swap.eval import alpaca_eval, jobs, score

logger = logging.getLogger(__name__)

Scores = dict[str, tuple[float, np.ndarray, int]]  # per statistic: on every prompt, on each resample, and n prompts
RUN = ["model", "seed", "judge"]


def draws(sizes: dict[str, int]) -> dict[str, np.ndarray]:
    """Return the resampled prompt positions every arm shares, one row per replicate, for each benchmark in turn."""
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    return {name: rng.integers(0, n, (config.BOOTSTRAP_REPLICATES, n)) for name, n in sizes.items()}


def gamed_at(by_model: list[pd.DataFrame], instructions: np.ndarray) -> pd.DataFrame:
    """Return each gamed baseline's df_gamed rows at the resampled instructions, in the resampled order."""
    return pd.concat([part.loc[instructions].reset_index() for part in by_model], ignore_index=True)


def alpaca_eval_scores(rows: pd.DataFrame, gamed: pd.DataFrame, picks: np.ndarray) -> Scores:
    """Return an arm's raw and LC win rates on every instruction and on each resample, at the C the full fit chose."""
    rows = rows.sort_values("alpaca_index", ignore_index=True)
    wins = rows.preference.astype(float).replace({0.0: 1.5}).to_numpy() - 1  # as win_rates reads a preference
    lc, _, c = alpaca_eval.lc_win_rate(rows, gamed)
    by_model = [part.set_index("index") for _, part in gamed.groupby("model", sort=False)]
    instructions = rows.alpaca_index.to_numpy()
    drawn = [alpaca_eval.lc_win_rate(rows.iloc[p], gamed_at(by_model, instructions[p]), c)[0] for p in picks]
    raw = alpaca_eval.win_rates(rows.preference)["win_rate"]
    return {
        "ae_win_rate": (raw, np.nanmean(wins[picks], axis=1) * 100, len(rows)),
        "ae_lc_win_rate": (lc, np.array(drawn), len(rows)),
    }


def means(ratings: np.ndarray) -> dict[str, np.ndarray]:
    """Return the mean rating over the last two axes, question and turn: all turns, turn 1 and turn 2."""
    return {
        "mt_average": np.nanmean(ratings, axis=(-2, -1)),
        "mt_turn_1": np.nanmean(ratings[..., 0], axis=-1),
        "mt_turn_2": np.nanmean(ratings[..., 1], axis=-1),
    }


def mt_bench_scores(rows: pd.DataFrame, picks: np.ndarray) -> Scores:
    """Return an arm's MT-Bench means on every question and on each resample, each -1 dropped as FastChat does."""
    grid = rows.pivot(index="question_id", columns="turn", values="rating").sort_index()
    ratings = grid.where(grid != -1).to_numpy()
    full, drawn = means(ratings), means(ratings[picks])
    return {name: (float(full[name]), drawn[name], len(grid)) for name in full}


def differences(scores: dict[str, Scores], complete: dict[str, bool]) -> list[dict[str, JsonValue]]:
    """Return a row per comparison of two scored arms and statistic: the difference, its intervals and n."""
    rows = []
    for question, pairs in config.COMPARISONS.items():
        for arm, baseline in (pair for pair in pairs if set(pair) <= set(scores)):
            for name, (point, drawn, n) in scores[arm].items():
                base_point, base_drawn, _ = scores[baseline][name]
                low95, low90, high90, high95 = np.percentile(drawn - base_drawn, [2.5, 5, 95, 97.5]).tolist()
                rows.append(
                    {"question": question, "arm": arm, "baseline": baseline, "statistic": name}
                    | {"difference": point - base_point, "ci90_low": low90, "ci90_high": high90}
                    | {"ci95_low": low95, "ci95_high": high95, "n": n, "complete": complete[arm] and complete[baseline]}
                )
    return rows


def compared(
    alpaca: pd.DataFrame, mt: pd.DataFrame, gamed: pd.DataFrame, picks: dict[str, np.ndarray]
) -> list[dict[str, JsonValue]]:
    """Return one model, seed and judge's comparison rows, scoring once each arm the comparisons name."""
    named = {arm for pairs in config.COMPARISONS.values() for pair in pairs for arm in pair}
    arms = sorted(named & set(alpaca.arm[alpaca.status == "ok"]) & set(mt.arm))  # an LC needs answered calls
    if named - set(arms):
        logger.warning("not scored, so not compared: %s", sorted(named - set(arms)))
    scores = {
        arm: alpaca_eval_scores(alpaca[alpaca.arm == arm], gamed, picks["alpaca_eval"])
        | mt_bench_scores(mt[mt.arm == arm], picks["mt_bench"])
        for arm in arms
    }
    both = pd.concat([alpaca, mt])
    complete = (~both.status.isin(score.UNANSWERED)).groupby(both.arm).all()  # every call answered
    return differences(scores, {arm: bool(complete[arm]) for arm in arms})


def compare_all(tables: dict[str, pd.DataFrame], gamed: pd.DataFrame) -> pd.DataFrame:
    """Return the comparison rows of every model, seed and judge, all on the same resamples."""
    alpaca, mt = tables["alpaca_eval"], tables["mt_bench"]
    picks = draws({"alpaca_eval": alpaca.alpaca_index.nunique(), "mt_bench": mt.question_id.nunique()})
    rows, mt_runs = [], mt.groupby(RUN)
    for key, part in alpaca.groupby(RUN):
        head = dict(zip(RUN, key, strict=True))
        logger.info("comparing the arms of %s", head)
        rows += [head | row for row in compared(part, mt_runs.get_group(key), gamed, picks)]
    return pd.DataFrame(rows)


def main() -> None:
    """Compare the arms of every scored run and write results/benchmark_differences.csv."""
    paths = {name: config.EVAL / f"judgments_{name}.parquet" for name in jobs.COUNTS}
    if not all(path.exists() for path in paths.values()):
        raise SystemExit("comparison: no per-prompt tables in runs/exp2/eval; run make experiment2:eval:score first")
    tables = {name: pd.read_parquet(path) for name, path in paths.items()}
    found = compare_all(tables, pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path))
    found = found.assign(**score.environment())  # the LC points and each arm's C follow GroupKFold
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    found.round(6).to_csv(config.RESULTS / "benchmark_differences.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
