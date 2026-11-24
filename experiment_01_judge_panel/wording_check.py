"""Wording check: the audit pairs under the rewordings in config.REWORDINGS. PAID: it sends requests.

Run: nice .venv/bin/python -B experiment_01_judge_panel/wording_check.py
Each run takes the next step. With no runs/<config.WORDING_RUN>/ it builds the run (no API call). Then it sends the
open requests under the run's newest approvals/NN.json. Once every request has a final answer, it writes
results/wording.json. It never changes a flip.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import agreement
import audit_labels
import build_requests
import census_verdicts
import config
import score_audit
import score_census
import send_requests
from audit_dpo import pipeline
from audit_dpo.hashspec import JSON, file_sha256

CODE_FILE = "experiment_01_judge_panel/wording_check.py"
RESULT = "wording.json"
CODES = (census_verdicts.C, census_verdicts.R)
BUILD_FILES = ("items.csv", "requests.jsonl", "manifest.json", "approval_template.json")
CODING = (
    "C prefers UF-chosen, R prefers UF-rejected, X has no value; alpha: unit = audit pair x judge x order, raters = "
    "prompts (main = the census verdicts); agreement: share of valid verdicts that match the author majority"
)


def rewording_names() -> list[str]:
    """Return the rewording names, sorted.

    Raises:
        ValueError: If config.REWORDINGS has fewer than two.
    """
    if len(config.REWORDINGS) < 2:
        raise ValueError("config.REWORDINGS needs the two rewordings the team approved; it has fewer")
    return sorted(config.REWORDINGS)


def author_majority(audit_dir: Path) -> tuple[Path, pd.Series]:
    """Return the census folder and the author majority (C or R) by item_key, once the audit passes the gate."""
    census_dir = config.RUNS / config.CENSUS_RUN
    audit = audit_labels.read_labelled_audit(audit_dir, census_dir)
    majority = score_audit.author_codes(audit.key, audit.labels).majority
    return census_dir, pd.Series(majority.to_numpy(), index=audit.key.item_key.to_numpy()).sort_index()


def audit_items(census_dir: Path, item_keys: Sequence[str]) -> pd.DataFrame:
    """Return the census items of the audit pairs, in rank order.

    Raises:
        ValueError: If a pair is not in the census.
    """
    items = census_verdicts.load_items(census_dir)
    out = items[items.item_key.isin(set(item_keys))]
    if len(out) != len(set(item_keys)):
        raise ValueError("the audit key names pairs that are not in the census items")
    return out.sort_values("rank").reset_index(drop=True)


def build_wording_run(wording_dir: Path, audit_dir: Path) -> dict[str, JSON]:
    """Build the wording run on the audit pairs, one job per pair and rewording, and return its manifest."""
    names = rewording_names()
    census_dir, majority = author_majority(audit_dir)
    items = audit_items(census_dir, majority.index)
    fr, _ = pipeline.load_frame()
    texts = build_requests.texts_for(fr.frame, items.item_key)
    rows = build_requests.request_rows(wording_dir.name, [(k, p) for k in items.item_key for p in names], texts)
    code_files = (*build_requests.SEND_CODE, CODE_FILE)
    return build_requests.write_run(wording_dir, "wording", items, rows, texts, code_files=code_files)


def read_wording_manifest(wording_dir: Path) -> dict[str, JSON]:
    """Return the manifest of a whole wording run of the current rewordings.

    Raises:
        ValueError: If the folder is partly built, changed since the build or built for other rewordings.
    """
    try:
        m = json.loads((wording_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        m = None
    whole = isinstance(m, dict) and all((wording_dir / f).is_file() for f in BUILD_FILES)
    if not whole or m.get("requests_sha256") != file_sha256(wording_dir / "requests.jsonl"):
        raise ValueError(f"{wording_dir} is partly built or changed since the build: set a new config.WORDING_RUN")
    prompts = {p: build_requests.sha256_text(build_requests.prompt_text(p)) for p in rewording_names()}
    if m.get("kind") != "wording" or m.get("prompt_sha256") != prompts:
        raise ValueError(f"{wording_dir.name} is not a wording run of the current config.REWORDINGS")
    return m


def prompt_verdicts(
    census_dir: Path, wording_dir: Path, names: Sequence[str], keys: list[str]
) -> dict[str, np.ndarray]:
    """Return each prompt's verdict codes on the audit pairs (pairs x judge-order runs), the census prompt first."""
    runs = {"main": (census_dir, "main"), **{p: (wording_dir, p) for p in names}}
    columns = census_verdicts.VERDICT_COLUMNS
    return {
        p: census_verdicts.load_pairs(d, prompt).set_index("item_key").loc[keys, columns].to_numpy()
        for p, (d, prompt) in runs.items()
    }


def judge_columns(judge: str) -> list[int]:
    """Return the positions of a judge's two verdict columns."""
    return [census_verdicts.VERDICT_COLUMNS.index(f"v_{judge}_{o}") for o in census_verdicts.ORDERS]


def alpha_across_prompts(verdicts: dict[str, np.ndarray]) -> dict[str, JSON]:
    """Return Krippendorff's alpha with the prompts as raters, over all judges and for each judge."""
    stacked = np.stack(list(verdicts.values()), axis=-1)
    parts = {"all": stacked} | {j: stacked[:, judge_columns(j), :] for j in config.JUDGES}
    return {
        name: agreement.krippendorff_alpha_nominal(agreement.count_matrix(a.reshape(-1, len(verdicts)).tolist(), CODES))
        for name, a in parts.items()
    }


def majority_agreement(verdicts: dict[str, np.ndarray], majority: np.ndarray) -> dict[str, JSON]:
    """Return, per prompt, the share of valid verdicts that match the author majority, overall and per judge."""
    out: dict[str, JSON] = {}
    for prompt, v in verdicts.items():
        hits, valid = v == majority[:, None], v != census_verdicts.X
        per_judge = {j: agreement.share(hits[:, judge_columns(j)], valid[:, judge_columns(j)]) for j in config.JUDGES}
        out[prompt] = {"all": agreement.share(hits, valid), **per_judge}
    return out


def score_wording_run(wording_dir: Path, audit_dir: Path) -> dict[str, JSON]:
    """Return the wording report: alpha across prompts and each prompt's agreement with the author majority."""
    m = read_wording_manifest(wording_dir)
    census_dir, majority = author_majority(audit_dir)
    verdicts = prompt_verdicts(census_dir, wording_dir, rewording_names(), majority.index.tolist())
    return {
        "wording_run_id": wording_dir.name,
        "census_run_id": census_dir.name,
        "audit_run_id": audit_dir.name,
        "prompt_sha256": {"main": config.PROMPT_SHA256, **m["prompt_sha256"]},
        "pairs": len(majority),
        "coding": CODING,
        "alpha_across_prompts": alpha_across_prompts(verdicts),
        "agreement_with_author_majority": majority_agreement(verdicts, majority.to_numpy()),
    }


def run_next_step(wording_dir: Path, audit_dir: Path) -> int:
    """Build the run if it does not exist, else send its open requests, then score it once none is open."""
    rewording_names()
    if not wording_dir.exists():
        print(build_requests.describe(build_wording_run(wording_dir, audit_dir), wording_dir))
        return 0
    read_wording_manifest(wording_dir)
    if census_verdicts.open_request_count(wording_dir):
        code = send_requests.run_paid(wording_dir)
        left = census_verdicts.open_request_count(wording_dir)
        if code or left:
            print(f"wording_check: {left} requests still open; add an approval file and run again")
            return code
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    score_census.write_result(config.RESULTS / RESULT, score_wording_run(wording_dir, audit_dir))
    print(f"wording_check: {wording_dir.name} is complete; report in {config.RESULTS / RESULT}")
    return 0


def main() -> int:
    """Take the next step of runs/<config.WORDING_RUN>/ on the audit runs/<config.AUDIT_RUN>/."""
    try:
        return run_next_step(config.RUNS / config.WORDING_RUN, config.RUNS / config.AUDIT_RUN)
    except ValueError as e:
        sys.exit(f"wording_check: {e}")


if __name__ == "__main__":
    sys.exit(main())
