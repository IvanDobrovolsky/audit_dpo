"""Arena-Hard-Auto v0.1's judging rules as its code at the pinned commit runs them: prompts, verdicts, win rates."""
# Ported with changes from github.com/lmarena/arena-hard-auto at 3071ef9 (Apache-2.0, LICENSES/arena-hard-auto.txt).

import json
import math
import re

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import LogisticRegression

BASELINE = "gpt-4-0314"  # judge_config.yaml's baseline_model, whose answers every reply is judged against
VERDICT = re.compile(r"\[\[([AB<>=]+)\]\]")  # judge_config.yaml's regex_pattern
FOLLOW_UP = "continue your judgment and finish by outputting a final verdict label"  # gen_judgment.py:114
WEIGHT = 3  # show_result.py's --weight: a strong verdict counts as three battles
ROUNDS, SEED = 100, 42  # show_result.py's --num-rounds, and the np.random.seed(42) utils_math.py runs on import
# show_result.get_battles_from_row: each verdict's winner and copies, in game 1 (the baseline is assistant A) and in
# game 2 (the baseline is B); any other label, or none, gives no battle.
OUTCOMES = {
    1: {"A>>B": ("model_a", WEIGHT), "A>B": ("model_a", 1), "A=B": ("tie", 1), "B>A": ("model_b", 1)}
    | {"B>>A": ("model_b", WEIGHT)},
    2: {"A>>B": ("model_b", WEIGHT), "A>B": ("model_b", 1), "A=B": ("tie", 1), "B>A": ("model_a", 1)}
    | {"B>>A": ("model_a", WEIGHT)},
}
LABELS = tuple(OUTCOMES[1])


class JudgeConfig(BaseModel):
    """The settings of judge_config.yaml that judging reads."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    judge_model: str
    baseline_model: str
    temperature: float
    max_tokens: int
    regex_pattern: str
    number_of_judgment_attempts: int
    system_prompt: str
    prompt_template: list[str]


def judge_config(text: str) -> JudgeConfig:
    """Return judge_config.yaml's settings: each a top-level line, read as JSON, or else as text before a comment."""
    values = {}
    for line in text.splitlines():
        name, _, value = line.partition(": ")
        if value and not line.startswith((" ", "#")):
            try:
                values[name] = json.loads(value)
            except json.JSONDecodeError:  # a plain YAML scalar, such as the regex or a model name
                values[name] = value.split(" #")[0].strip()
    return JudgeConfig.model_validate(values)


def messages(config: JudgeConfig, question: str, baseline: str, reply: str, game: int) -> list[dict[str, str]]:
    """Return a game's messages (gen_judgment.judgment): game 1 shows the baseline as A, game 2 shows the reply as A."""
    [template] = config.prompt_template  # one template, so the order is swapped once, in game 2
    first, second = (baseline, reply) if game == 1 else (reply, baseline)
    user = template.format(question_1=question, answer_1=first, answer_2=second)
    return [{"role": "system", "content": config.system_prompt}, {"role": "user", "content": user}]


def continued(sent: list[dict[str, str]], judgment: str) -> list[dict[str, str]]:
    """Return the second attempt's messages after a judgment with no label: that judgment, then the request to end."""
    return [*sent, {"role": "assistant", "content": judgment}, {"role": "user", "content": FOLLOW_UP}]


def joined(judgments: list[str]) -> str:
    """Return a game's judgment as gen_judgment.py stores and scores it: each attempt's text after a newline."""
    return "".join("\n" + text for text in judgments)


def verdict(judgment: str) -> tuple[str | None, bool]:
    """Return get_score's verdict, the one label the judgment gives (None for none or several), and if none, True."""
    labels = set(VERDICT.findall(judgment))
    return (next(iter(labels)) if len(labels) == 1 else None), not labels


def battles(games: pd.DataFrame) -> pd.DataFrame:
    """Return show_result's battles from games (model, game, verdict) in their order; the baseline is model_a."""
    outcome = [OUTCOMES[game].get(label, (None, 0)) for game, label in zip(games.game, games.verdict, strict=True)]
    copies = [n for _, n in outcome]
    return pd.DataFrame(
        {
            "model_a": BASELINE,
            "model_b": np.repeat(games.model.to_numpy(dtype=object), copies),
            "winner": np.repeat(np.array([winner for winner, _ in outcome], dtype=object), copies),
        }
    )


def mle_elo(battles: pd.DataFrame) -> pd.Series:
    """Return compute_mle_elo's ratings, a Bradley-Terry fit with a tie as half a win, the baseline at 1000."""
    models = pd.Series(np.arange(len(names := pd.concat([battles.model_a, battles.model_b]).unique())), index=names)
    doubled = pd.concat([battles, battles], ignore_index=True)
    rows = np.arange(len(doubled))
    x = np.zeros([len(doubled), len(models)])
    x[rows, models[doubled.model_a]] = math.log(10)
    x[rows, models[doubled.model_b]] = -math.log(10)
    y = (doubled.winner == "model_a").to_numpy(dtype=float)
    y[np.flatnonzero(battles.winner == "tie")] = 1.0  # a tie's first copy is a win for A, its second a win for B
    if y.min() == y.max():  # one side won every battle: no finite fit, which scikit-learn refuses to try
        return pd.Series(np.where(models.index == BASELINE, 1000.0, -math.inf if y[0] else math.inf), index=names)
    fit = LogisticRegression(fit_intercept=False, penalty=None, tol=1e-8).fit(x, y)
    elo = 400 * fit.coef_[0] + 1000
    return pd.Series(elo + 1000 - elo[models[BASELINE]], index=names)


def bootstrap(battles: pd.DataFrame) -> pd.DataFrame:
    """Return get_bootstrap_result's ratings on ROUNDS resamples of the battles, drawn as battles.sample draws them."""
    rng = np.random.RandomState(SEED)  # show_result's draws come from numpy's global generator, seeded on import
    return pd.DataFrame([mle_elo(battles.iloc[rng.choice(len(battles), len(battles))]) for _ in range(ROUNDS)])


def win_rate(rating: float, baseline: float) -> float:
    """Return predict_win_rate's chance, in percent, that a rating beats the baseline's."""
    return 100 / (1 + 10 ** ((baseline - rating) / 400))


def leaderboard(battles: pd.DataFrame) -> pd.DataFrame:
    """Return show_result's default table: each model's win rate against the baseline and its 95% bootstrap interval."""
    # A run that wins (or loses) almost every battle draws an infinite rating; clipping leaves finite rows as they are.
    elo, drawn = mle_elo(battles), bootstrap(battles).clip(-1e4, 3e3)
    low, high = ({m: np.percentile(drawn[m], q) for m in elo.index} for q in (2.5, 97.5))
    return pd.DataFrame(
        [
            {
                "model": m,
                "win_rate": win_rate(elo[m], elo[BASELINE]),
                "lower": win_rate(low[m], low[BASELINE]),
                "upper": win_rate(high[m], high[BASELINE]),
            }
            for m in elo.index
            if m != BASELINE
        ]
    )


def model_win_rate(battles: pd.DataFrame) -> float:
    """Return the win rate of the one model the battles hold against the baseline, as the fit gives it; NaN if none."""
    if battles.empty:
        return math.nan
    elo = mle_elo(battles)
    return win_rate(elo.drop(BASELINE).iloc[0], elo[BASELINE])
