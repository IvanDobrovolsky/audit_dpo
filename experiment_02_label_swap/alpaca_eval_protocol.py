"""AlpacaEval 2.0's judging rules as its code at the pinned commit runs them: prompt, order, preference, win rates."""

import math
import random

import numpy as np
import pandas as pd
import sklearn
from pydantic import JsonValue
from sklearn.linear_model import LogisticRegressionCV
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
    difficulty = gamed.drop_duplicates("index")["instruction_difficulty"]  # looked up by label, as glm_winrate does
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


# GroupKFold orders the groups with an unstable sort, and every group here has two rows, so which fold a row lands in
# depends on the numpy build, and with it the C the cross-validation picks: on AlpacaEval's published judgments of
# Qwen1.5-1.8B-Chat, numpy 1.26.4's order picks C=1e4 and gives their leaderboard's LC (2.588499), numpy 2.5.3's picks
# C=2.78 and gives 2.646385; the two C score within 5e-6. folds() fixes the order numpy 2.5.3 gives.
def folds(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return GroupKFold(5)'s split of n rows, each with its copy, with the tied groups in a fixed order."""
    fold = np.tile((n - 1 - np.arange(n)) % 5, 2)  # GroupKFold deals equal-sized groups out last first
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5)]


def fitted(train: pd.DataFrame, weight: np.ndarray) -> LogisticRegressionCV:
    """Fit glm_winrate.fit_LogisticRegressionCV on soft labels: each row twice, as y=1 and y=0, weighted p and 1-p."""
    p = train.preference.to_numpy()
    x = pd.concat([features(train)] * 2, ignore_index=True)
    y = np.concatenate([np.ones(len(p)), np.zeros(len(p))])
    true_prob = np.concatenate([p, 1 - p])
    true_weight = np.concatenate([weight, weight])
    scorer = make_scorer(logloss_continuous, response_method="predict_proba", greater_is_better=False)
    with sklearn.config_context(enable_metadata_routing=True):
        model = LogisticRegressionCV(
            cv=folds(len(p)),
            scoring=scorer.set_score_request(true_sample_weight=True, true_prob=True),
            penalty="l1",  # AlpacaEval's own arguments, which scikit-learn 1.5.2 takes unchanged
            solver="liblinear",
            fit_intercept=False,
            random_state=123,
        )
        model.set_fit_request(sample_weight=True)
        model.fit(x, y, sample_weight=true_prob * true_weight, true_sample_weight=true_weight, true_prob=true_prob)
    return model


def lc_win_rate(rows: pd.DataFrame, gamed: pd.DataFrame) -> tuple[float, float]:
    """Return AlpacaEval's length-controlled win rate and its standard error (glm_winrate, length_controlled_v1)."""
    mine = ours(rows, gamed)
    train = pd.concat([gamed.drop(columns=["model"]), mine], ignore_index=True)
    weight = np.where(train.not_gamed_baseline.astype(bool), 1.0, 0.2 / 2)  # lambda 0.2 over the two gamed baselines
    kept = train.preference.notna().to_numpy()
    model = fitted(train[kept].reset_index(drop=True), weight[kept])
    predicted = model.predict_proba(features(mine.assign(std_delta_len=0.0)))[:, 1]  # as if both answers were as long
    return predicted.mean() * 100, pd.Series(predicted).sem() * 100
