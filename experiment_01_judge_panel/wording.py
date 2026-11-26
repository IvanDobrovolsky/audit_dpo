"""Wording check (PAID): send the audit pairs under the two rewordings, then score each prompt against the authors."""

import logging
import sys

import numpy as np
import pandas as pd
from pydantic import JsonValue

import audit_dpo.log
from experiment_01_judge_panel import config, panel, reliability, score

logger = logging.getLogger(__name__)


def audit_items(key: pd.DataFrame) -> pd.DataFrame:
    """Return the panel pairs in the audit, in the key's order."""
    return panel.panel_pairs().set_index("item_key").loc[key.item_key].reset_index()


def prompt_verdicts(items: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return each prompt's verdict codes on the audit pairs (pairs x judge-order runs), the panel prompt first."""
    prompts = ["main", *sorted(config.REWORDINGS)]
    return {
        p: score.pair_table(items, score.complete_job_table(items, p))[score.VERDICT_COLUMNS].to_numpy()
        for p in prompts
    }


def judge_columns(judge: str) -> list[int]:
    """Return the positions of a judge's two verdict columns."""
    return [score.VERDICT_COLUMNS.index(f"v_{judge}_{o}") for o in config.ORDERS]


def alpha_across_prompts(by_prompt: dict[str, np.ndarray]) -> dict[str, reliability.Stat]:
    """Return Krippendorff's alpha with the prompts as raters, over all judges and for each judge."""
    stacked = np.stack(list(by_prompt.values()), axis=-1)
    parts = {"all": stacked} | {j: stacked[:, judge_columns(j), :] for j in config.JUDGES}
    return {
        name: reliability.krippendorff_alpha_nominal(
            reliability.count_matrix(a.reshape(-1, len(by_prompt)), score.PREFERENCES)
        )
        for name, a in parts.items()
    }


def majority_agreement(
    by_prompt: dict[str, np.ndarray], majority: np.ndarray
) -> dict[str, dict[str, reliability.Stat]]:
    """Return, per prompt, the share of valid verdicts that match the author majority, overall and per judge."""
    out: dict[str, dict[str, reliability.Stat]] = {}
    for prompt, v in by_prompt.items():
        hits, valid = v == majority[:, None], v != score.X
        per_judge = {j: score.share(hits[:, judge_columns(j)], valid[:, judge_columns(j)]) for j in config.JUDGES}
        out[prompt] = {"all": score.share(hits, valid), **per_judge}
    return out


def flip_check_stability(by_prompt: dict[str, np.ndarray], flip_check: np.ndarray) -> dict[str, JsonValue]:
    """Return, per prompt, the Part F pairs still reversed by all six verdicts and by most of their valid verdicts."""
    out: dict[str, JsonValue] = {}
    for prompt, v in by_prompt.items():
        runs = v[flip_check]
        reversed_, valid = (runs == score.R).sum(axis=1), (runs != score.X).sum(axis=1)
        out[prompt] = {
            "all_six": score.share(reversed_ == runs.shape[1]),
            "most_valid": score.share(reversed_ > valid / 2),
        }
    return out


def result_files() -> dict[str, str]:
    """Return results/wording.json: alpha across the prompts and each prompt's agreement with the author majority."""
    key = score.labelled_key()
    by_prompt = prompt_verdicts(audit_items(key))
    report = {
        "prompts": list(by_prompt),
        "pairs": len(key),
        "coding": f"{score.CODING}; alpha: unit = audit pair x judge x order, raters = prompts; agreement: share of "
        "valid verdicts that match the author majority; stability: Part F pairs, drawn as six of six reversed under "
        "the main prompt, still reversed by all six verdicts and by most valid verdicts",
        "alpha_across_prompts": alpha_across_prompts(by_prompt),
        "agreement_with_author_majority": majority_agreement(by_prompt, score.author_codes(key).majority.to_numpy()),
        "flip_check_stability": flip_check_stability(by_prompt, (key.part == "F").to_numpy()),
    }
    return {"wording.json": score.json_text(report)}


def main() -> None:
    """Send every rewording job not done for the audit pairs, log the status, and write results/wording.json."""
    if len(config.REWORDINGS) < 2:
        sys.exit("wording: config.REWORDINGS needs the two rewordings the team approved")
    items = audit_items(score.labelled_key())
    jobs = [(key, order, prompt) for key in items.item_key for prompt in config.REWORDINGS for order in config.ORDERS]
    panel.send(jobs, panel.texts_of(items))
    panel.log_status(jobs)
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "wording.json").write_bytes(result_files()["wording.json"].encode("utf-8"))
    logger.info("report in %s", config.RESULTS / "wording.json")


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
