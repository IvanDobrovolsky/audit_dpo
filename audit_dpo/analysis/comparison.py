"""Measure the arms' differences on AlpacaEval, MT-Bench and Arena-Hard, with paired-bootstrap intervals (no call).

Reads the per-prompt tables score.py writes. Per model, seed and judge, each comparison in
config.COMPARISONS is an arm minus its baseline: the raw and LC win rates, MT-Bench's mean rating over all turns,
turn 1 and turn 2, and Arena-Hard's win rate against gpt-4-0314. One generator seeded with config.BOOTSTRAP_SEED draws
config.BOOTSTRAP_REPLICATES resamples, with replacement, of the instructions, of the MT-Bench questions (a question with
both its turns) and of the Arena-Hard questions (a question with both its games); every arm, model and judge uses the
same draws, so each difference is paired. A replicate's LC refits the GLM on the resampled rows, with each
gamed baseline's df_gamed rows resampled by the same instructions, at the C the arm's full-data cross-validation chose,
rather than cross-validating each replicate. A replicate's Arena-Hard win rate is show_result's Bradley-Terry fit on
the resampled questions' battles. An arm with no answered AlpacaEval call is not compared, and one with no Arena-Hard
replies yet has no Arena-Hard comparison. The intervals are percentiles of the replicate differences; the point
estimates are the full-data scores, as in results/eval_benchmarks.csv. Each model, seed and judge's rows are kept in
runs/cache/ until its tables, this code or the packages change.
"""

import logging

import numpy as np
import pandas as pd
from pydantic import JsonValue

import audit_dpo.cache
import audit_dpo.config
import audit_dpo.eval.config
import audit_dpo.log
from audit_dpo.analysis import config
from audit_dpo.eval import alpaca_eval, arena_hard, jobs, score

logger = logging.getLogger(__name__)

OUT = audit_dpo.config.RESULTS / "analysis_comparison.csv"

Scores = dict[str, tuple[float, np.ndarray, int]]  # per statistic: on every prompt, on each resample, and n prompts
RUN = ["model", "seed", "judge"]


def draws(sizes: dict[str, int]) -> dict[str, np.ndarray]:
    """Return the resampled prompt positions every arm shares, one row per replicate, for each benchmark in turn."""
    rng = np.random.default_rng(config.BOOTSTRAP_SEED)
    order = [name for name in jobs.COUNTS if name in sizes]  # a fixed order, whatever order the tables come in
    return {name: rng.integers(0, sizes[name], (config.BOOTSTRAP_REPLICATES, sizes[name])) for name in order}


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


def arena_hard_scores(rows: pd.DataFrame, picks: np.ndarray) -> Scores:
    """Return an arm's Arena-Hard win rate on every question and on each resample of questions, both games with each."""
    games = rows.sort_values(["question_index", "game"], ignore_index=True).assign(model="arm")
    pairs = np.stack([2 * picks, 2 * picks + 1], axis=-1).reshape(len(picks), -1)  # each question's two games
    drawn = [arena_hard.model_win_rate(arena_hard.battles(games.iloc[p])) for p in pairs]
    full = arena_hard.model_win_rate(arena_hard.battles(games))
    return {"ah_win_rate": (full, np.array(drawn), len(games) // 2)}


def differences(scores: dict[str, Scores], complete: dict[str, bool]) -> list[dict[str, JsonValue]]:
    """Return a row per comparison of two scored arms and statistic: the difference, its intervals and n."""
    rows = []
    for question, pairs in config.COMPARISONS.items():
        for arm, baseline in (pair for pair in pairs if set(pair) <= set(scores)):
            for name, (point, drawn, n) in ((k, v) for k, v in scores[arm].items() if k in scores[baseline]):
                base_point, base_drawn, _ = scores[baseline][name]
                low95, low90, high90, high95 = np.percentile(drawn - base_drawn, [2.5, 5, 95, 97.5]).tolist()
                rows.append(
                    {"question": question, "arm": arm, "baseline": baseline, "statistic": name}
                    | {"difference": point - base_point, "ci90_low": low90, "ci90_high": high90}
                    | {"ci95_low": low95, "ci95_high": high95, "n": n, "complete": complete[arm] and complete[baseline]}
                )
    return rows


def compared(
    tables: dict[str, pd.DataFrame], gamed: pd.DataFrame, picks: dict[str, np.ndarray]
) -> list[dict[str, JsonValue]]:
    """Return one model, seed and judge's comparison rows, scoring once each arm the comparisons name."""
    alpaca, mt = tables["alpaca_eval"], tables["mt_bench"]
    arena = tables.get("arena_hard", pd.DataFrame(columns=["arm"]))
    named = {arm for pairs in config.COMPARISONS.values() for pair in pairs for arm in pair}
    arms = sorted(named & set(alpaca.arm[alpaca.status == "ok"]) & set(mt.arm))  # an LC needs answered calls
    if named - set(arms):
        logger.warning("not scored, so not compared: %s", sorted(named - set(arms)))
    scores = {
        arm: alpaca_eval_scores(alpaca[alpaca.arm == arm], gamed, picks["alpaca_eval"])
        | mt_bench_scores(mt[mt.arm == arm], picks["mt_bench"])
        | (arena_hard_scores(arena[arena.arm == arm], picks["arena_hard"]) if arm in set(arena.arm) else {})
        for arm in arms
    }
    every = pd.concat(tables.values())
    complete = (~every.status.isin(score.UNANSWERED)).groupby(every.arm).all()  # every call answered
    return differences(scores, {arm: bool(complete[arm]) for arm in arms})


def compared_rows(
    tables: dict[str, pd.DataFrame], gamed: pd.DataFrame, picks: dict[str, np.ndarray]
) -> list[dict[str, JsonValue]]:
    """Return compared()'s rows, kept in runs/cache/ for the same tables, resamples, code and packages."""
    inputs = [*(tables[name].to_csv().encode() for name in sorted(tables)), gamed.to_csv().encode()]
    inputs += [picks[name].tobytes() for name in sorted(picks)]
    return audit_dpo.cache.cached("comparison", inputs, lambda: compared(tables, gamed, picks))


def compare_all(tables: dict[str, pd.DataFrame], gamed: pd.DataFrame) -> pd.DataFrame:
    """Return the comparison rows of every model, seed and judge, all on the same resamples."""
    index = {"alpaca_eval": "alpaca_index", "mt_bench": "question_id", "arena_hard": "question_index"}
    picks = draws({name: table[index[name]].nunique() for name, table in tables.items()})  # AlpacaEval's first
    runs = {name: dict(list(table.groupby(RUN))) for name, table in tables.items()}
    rows = []
    for key in runs["alpaca_eval"]:
        head = dict(zip(RUN, key, strict=True))
        logger.info("comparing the arms of %s", head)
        parts = {name: by_run[key] for name, by_run in runs.items() if key in by_run}
        rows += [head | row for row in compared_rows(parts, gamed, picks)]
    return pd.DataFrame(rows)


def differences_text(tables: dict[str, pd.DataFrame], gamed: pd.DataFrame) -> str:
    """Return results/analysis_comparison.csv's text; the LC points and each arm's C follow GroupKFold's ties."""
    return compare_all(tables, gamed).assign(**score.environment()).round(6).to_csv(index=False, lineterminator="\n")


def main() -> None:
    """Compare the arms of every scored run and write results/analysis_comparison.csv."""
    paths = {name: audit_dpo.eval.config.EVAL / f"judgments_{name}.parquet" for name in jobs.COUNTS}
    if not all(paths[name].exists() for name in jobs.COUNTS if name != jobs.NOT_RUN):
        raise SystemExit("comparison: no per-prompt tables in runs/eval; run make eval-score first")
    tables = {name: pd.read_parquet(path) for name, path in paths.items() if path.exists()}
    text = differences_text(tables, pd.read_csv(audit_dpo.config.INPUTS["alpaca_eval_gamed"].path))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
