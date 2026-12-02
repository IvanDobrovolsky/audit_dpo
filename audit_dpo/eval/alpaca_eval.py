"""AlpacaEval 2.0's judging rules as its code at the pinned commit runs them: prompt, order, preference, win rates."""
# Ported with changes from github.com/tatsu-lab/alpaca_eval at cd543a1 (Apache-2.0, LICENSES/alpaca_eval.txt).

import math
import random

import numpy as np
import pandas as pd
import sklearn
from pydantic import JsonValue
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import make_scorer


def switched(instruction: str) -> bool:
    """Return whether AlpacaEval shows the model's answer first: its swap rule, seeded by the instruction and 0."""
    # AlpacaEval's own seeded rule (processors.py, annotators/base.py), ported unchanged.
    return random.Random("is_switched_outputs" + instruction + "0").choices([False, True], k=1)[0]


def filled(template: str, values: dict[str, str]) -> str:
    """Return the judge prompt with each placeholder's first occurrence replaced in turn, as utils.make_prompts does."""
    for name in ("instruction", "output_1", "output_2"):  # the order they first appear in the prompt
        template = template.replace("{" + name + "}", values[name], 1)
    return template


def chatml(prompt: str) -> list[dict[str, str]]:
    """Return a ChatML prompt as chat messages, split and stripped as utils.prompt_to_chatml does."""
    messages = []
    for part in prompt.strip().split("<|im_start|>")[1:]:
        role, content = part.split("\n", 1)
        messages.append({"role": role.strip(), "content": content.split("<|im_end|>", 1)[0].strip()})
    return messages


def unjudged(reference: str, reply: str) -> float | None:
    """Return 1.5, a tie, when the reply is the reference word for word, which AlpacaEval never sends to the judge."""
    return 1.5 if reply == reference else None  # annotators/pairwise_evaluator.py, annotators/base.py


def messages(template: str, instruction: str, reference: str, reply: str) -> list[dict[str, str]]:
    """Return the judge's messages for one reply: the reference is m unless the swap rule puts the reply first."""
    first, second = (reply, reference) if switched(instruction) else (reference, reply)
    return chatml(filled(template, {"instruction": instruction, "output_1": first, "output_2": second}))


def token_logprobs(logprobs: JsonValue) -> tuple[float, float] | None:
    """Return the logprobs of m and M among a one-token reply's top logprobs (-inf if one is absent); else None."""
    try:
        if len(logprobs["content"]) != 1:  # AlpacaEval drops a reply of more than one token (annotators/base.py)
            return None
        top = logprobs["content"][0]["top_logprobs"]
        found = {t["token"]: float(t["logprob"]) for t in top if t["token"] in ("m", "M")}
    except (TypeError, KeyError, IndexError):  # no logprobs in the reply
        return None
    return (found.get("m", -math.inf), found.get("M", -math.inf)) if found else None


def preference(logprobs: tuple[float, float], is_switched: bool) -> float:
    """Return AlpacaEval's preference, 1 + P(the model's reply is better), from the logprobs of m and M."""
    p_first = math.exp(logprobs[0] - np.logaddexp(*logprobs))  # completion_parsers.logprob_parser
    return 3 - (2 - p_first) if is_switched else 2 - p_first


def win_rates(preferences: pd.Series) -> dict[str, float]:
    """Return the raw win rates as metrics/winrate.get_winrate computes them: weighted, with its error, and discrete."""
    valid = preferences.astype(float).replace({0.0: 1.5}).dropna()
    wins = valid - 1
    discrete = valid.where(valid == 1.5, valid.round()) - 1  # ties stay one half, every other preference is rounded
    return {
        "win_rate": wins.mean() * 100,
        "standard_error": wins.sem() * 100,
        "discrete_win_rate": discrete.mean() * 100,
        "n_wins": int((wins > 0.5).sum()),
        "n_wins_base": int((wins < 0.5).sum()),
        "n_draws": int((valid == 1.5).sum()),
        "n_total": len(wins),
    }


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the length-controlled model's design matrix: tanh of the length gap, difficulty, and not gamed."""
    return pd.DataFrame(
        {
            "tanh_std_delta_len": np.tanh(frame.std_delta_len.astype(float)),
            "instruction_difficulty": frame.instruction_difficulty.astype(float),
            "not_gamed_baseline": frame.not_gamed_baseline.astype(float),
        }
    )


def ours(rows: pd.DataFrame, gamed: pd.DataFrame) -> pd.DataFrame:
    """Return one model's rows as the fit reads them; rows hold alpaca_index, preference and both answers' lengths."""
    # By instruction, so resampled rows find theirs; on df_gamed, glm_winrate's lookup by row label gives the same.
    difficulty = gamed.drop_duplicates("index").set_index("index").instruction_difficulty
    delta = (rows.reference_chars - rows.reply_chars).astype(float).to_numpy()
    return pd.DataFrame(
        {
            "preference": rows.preference.astype(float).replace({0.0: 1.5}).to_numpy() - 1,
            "std_delta_len": delta / pd.Series(delta).std(),
            "instruction_difficulty": difficulty.loc[rows.alpaca_index.to_numpy()].to_numpy(),
            "not_gamed_baseline": True,
        }
    )


def logloss_continuous(
    y_true: np.ndarray, y_pred: np.ndarray, true_prob: np.ndarray, true_sample_weight: np.ndarray
) -> float:
    """Return glm_winrate.logloss_continuous: the weighted log loss against the soft labels, for model selection."""
    target = np.where(y_true == 1, true_prob, 1 - true_prob)
    p = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return float(-np.mean((target * np.log(p) + (1 - target) * np.log(1 - p)) * true_sample_weight))


# AlpacaEval's own arguments (fit_LogisticRegressionCV), which scikit-learn 1.5.2 takes unchanged.
GLM = {"penalty": "l1", "solver": "liblinear", "fit_intercept": False, "random_state": 123}


def doubled(train: pd.DataFrame, weight: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return the soft-label rows: each row twice, as y=1 and y=0, with that label's probability and its weight."""
    p = train.preference.to_numpy()
    x = pd.concat([features(train)] * 2, ignore_index=True)
    return x, np.repeat([1.0, 0.0], len(p)), np.concatenate([p, 1 - p]), np.concatenate([weight, weight])


def tie_order(n: int) -> np.ndarray:
    """Return numpy's introsort argsort of n equal keys (npysort/quicksort.hpp, aquicksort_), the same on every system.

    Equal keys never compare less, so only the partition's swaps move them, and its insertion sort and heapsort
    fallback never do. numpy's argsort runs this introsort on arm64 but a SIMD sort on x86-64, which breaks ties
    in another order, whatever kind it is asked for. Derived from numpy 2.5.3's numpy/_core/src/npysort/quicksort.hpp
    (BSD-3-Clause, Copyright (c) 2005-2025, NumPy Developers; LICENSES/numpy.txt).
    """
    order, segments = np.arange(n), [(0, n - 1)]
    while segments:
        pl, pr = segments.pop()
        if pr - pl <= 15:
            continue
        pm = pl + (pr - pl) // 2
        order[[pm, pr - 1]] = order[[pr - 1, pm]]
        order[pl + 1 : pr - 1] = order[pl + 1 : pr - 1][::-1].copy()  # the pairs swapped until the two ends meet
        pi = pl + 1 + (pr - pl - 2) // 2
        order[[pi, pr - 1]] = order[[pr - 1, pi]]
        segments += [(pl, pi - 1), (pi + 1, pr)]
    return order


def group_folds(n: int, k: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return GroupKFold(k)'s splits of n groups of two rows (row i and row n + i), dealt in introsort's tie order.

    GroupKFold deals the groups, largest first, to the lightest fold. Every group here has two rows, so the order of
    the tie decides the folds; introsort's order reproduces AlpacaEval's leaderboard, another one does not.
    """
    order = tie_order(n)[::-1]
    fold = np.empty(n, dtype=int)
    fold[order] = np.arange(n) % k
    row_fold = np.tile(fold, 2)
    return [(np.flatnonzero(row_fold != f), np.flatnonzero(row_fold == f)) for f in range(k)]


def fitted(train: pd.DataFrame, weight: np.ndarray) -> LogisticRegressionCV:
    """Fit glm_winrate.fit_LogisticRegressionCV: C chosen over GroupKFold(5)'s folds, each row in the fold of its copy."""
    x, y, true_prob, true_weight = doubled(train, weight)
    scorer = make_scorer(logloss_continuous, response_method="predict_proba", greater_is_better=False)
    with sklearn.config_context(enable_metadata_routing=True):
        model = LogisticRegressionCV(
            cv=group_folds(len(train)),
            scoring=scorer.set_score_request(true_sample_weight=True, true_prob=True),
            **GLM,
        )
        model.set_fit_request(sample_weight=True)
        model.fit(
            x,
            y,
            sample_weight=true_prob * true_weight,
            true_sample_weight=true_weight,
            true_prob=true_prob,
        )
    return model


def fitted_at(train: pd.DataFrame, weight: np.ndarray, c: float) -> LogisticRegression:
    """Fit the same model at a fixed C, as the cross-validated fit refits every row at the C it picks."""
    x, y, true_prob, true_weight = doubled(train, weight)
    return LogisticRegression(C=c, **GLM).fit(x, y, sample_weight=true_prob * true_weight)


def lc_win_rate(rows: pd.DataFrame, gamed: pd.DataFrame, c: float | None = None) -> tuple[float, float, float]:
    """Return AlpacaEval's LC win rate (length_controlled_v1), its standard error, and C: cross-validated, or c."""
    mine = ours(rows, gamed)
    train = pd.concat([gamed.drop(columns=["model"]), mine], ignore_index=True)
    weight = np.where(train.not_gamed_baseline.astype(bool), 1.0, 0.2 / 2)  # lambda 0.2 over the two gamed baselines
    kept = train.preference.notna().to_numpy()
    train, weight = train[kept].reset_index(drop=True), weight[kept]
    if c is None:
        model = fitted(train, weight)
        c = float(model.C_[0])
    else:
        model = fitted_at(train, weight, c)
    predicted = model.predict_proba(features(mine.assign(std_delta_len=0.0)))[:, 1]  # as if both answers were as long
    return predicted.mean() * 100, pd.Series(predicted).sem() * 100, c
