"""Wording check (PAID): the audit pairs under config.REWORDINGS, sent like the panel run; it never changes a flip."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from audit_dpo import results, ultrafeedback
from audit_dpo.config import JSON
from experiment_01_judge_panel import audit, config, openrouter, panel, reliability, score
from experiment_01_judge_panel.panel import PREFERENCES

RESULT = "wording.json"
CODING = (
    f"{panel.VERDICT_CODING}; alpha: unit = audit pair x judge x order, raters = prompts (main = the panel run's "
    "verdicts); agreement: share of valid verdicts that match the author majority"
)


def rewording_names() -> list[str]:
    """Return the rewording names, sorted; raise ValueError if config.REWORDINGS has fewer than two."""
    if len(config.REWORDINGS) < 2:
        raise ValueError("config.REWORDINGS needs the two rewordings the team approved; it has fewer")
    return sorted(config.REWORDINGS)


def author_majority() -> pd.Series:
    """Return the author majority (C or R) by item_key, once every filled sheet is back."""
    key, labels = audit.read_labelled_audit(config.AUDIT_DIR)
    majority = score.author_codes(key, labels).majority
    return pd.Series(majority.to_numpy(), index=key.item_key.to_numpy()).sort_index()


def wording_jobs(item_keys: Sequence[str]) -> list[panel.Job]:
    """Return one job per audit pair, rewording and order."""
    return [
        {"item_key": k, "order": o, "prompt": p} for k in item_keys for p in rewording_names() for o in config.ORDERS
    ]


def prompt_verdicts(items: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return each prompt's verdict codes on the audit pairs (pairs x judge-order runs), the panel prompt first."""
    folders = {"main": (config.PANEL_DIR, None)} | {p: (config.WORDING_DIR, p) for p in rewording_names()}
    return {name: panel.load_pairs(d, items, p)[panel.VERDICT_COLUMNS].to_numpy() for name, (d, p) in folders.items()}


def judge_columns(judge: str) -> list[int]:
    """Return the positions of a judge's two verdict columns."""
    return [panel.VERDICT_COLUMNS.index(f"v_{judge}_{o}") for o in config.ORDERS]


def alpha_across_prompts(by_prompt: dict[str, np.ndarray]) -> dict[str, JSON]:
    """Return Krippendorff's alpha with the prompts as raters, over all judges and for each judge."""
    stacked = np.stack(list(by_prompt.values()), axis=-1)
    parts = {"all": stacked} | {j: stacked[:, judge_columns(j), :] for j in config.JUDGES}
    return {
        name: reliability.krippendorff_alpha_nominal(
            reliability.count_matrix(a.reshape(-1, len(by_prompt)), PREFERENCES)
        )
        for name, a in parts.items()
    }


def majority_agreement(by_prompt: dict[str, np.ndarray], majority: np.ndarray) -> dict[str, JSON]:
    """Return, per prompt, the share of valid verdicts that match the author majority, overall and per judge."""
    out: dict[str, JSON] = {}
    for prompt, v in by_prompt.items():
        hits, valid = v == majority[:, None], v != panel.X
        per_judge = {j: score.share(hits[:, judge_columns(j)], valid[:, judge_columns(j)]) for j in config.JUDGES}
        out[prompt] = {"all": score.share(hits, valid), **per_judge}
    return out


def report(items: pd.DataFrame, majority: pd.Series) -> dict[str, JSON]:
    """Return the wording report: alpha across prompts and each prompt's agreement with the author majority."""
    by_prompt = prompt_verdicts(items)
    return {
        "prompts": ["main", *rewording_names()],
        "pairs": len(items),
        "coding": CODING,
        "alpha_across_prompts": alpha_across_prompts(by_prompt),
        "agreement_with_author_majority": majority_agreement(by_prompt, majority.to_numpy()),
    }


def audit_items(majority: pd.Series) -> pd.DataFrame:
    """Return the panel pairs in the audit, sorted by item_key."""
    pairs = panel.panel_pairs(ultrafeedback.load_ranked_pairs()[0])
    return pairs[pairs.item_key.isin(majority.index)].sort_values("item_key").reset_index(drop=True)


def compute() -> dict[Path, str]:
    """Return results/wording.json as text from runs/wording/; raise ValueError until every label is back."""
    majority = author_majority()
    return {config.RESULTS / RESULT: results.as_text(report(audit_items(majority), majority))}


def main() -> int:
    """Send the open wording jobs to runs/wording/, then write results/wording.json once every job is final."""
    try:
        rewording_names()
        majority = author_majority()
    except ValueError as e:
        sys.exit(f"wording: {e}")
    items = audit_items(majority)
    texts = panel.texts_of(items)
    api_key = openrouter.read_api_key()

    def message(job: panel.Job) -> str:
        return panel.render(config.REWORDINGS[job["prompt"]], texts[job["item_key"]], job["order"])

    jobs = wording_jobs(items.item_key)
    reason = panel.run_jobs(
        config.WORDING_DIR, config.WORDING_BUDGET_USD, jobs, message, openrouter.http_transport(api_key), api_key
    )
    if reason != "complete":
        print(f"wording: {reason}; run it again to continue")
        return int(reason in ("halt", "error"))
    results.write(compute())
    print(f"wording: report in {config.RESULTS / RESULT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
