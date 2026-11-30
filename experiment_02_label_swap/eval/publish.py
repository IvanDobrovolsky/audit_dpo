"""Publish Experiment 2's replies, judge calls and per-pair losses on Hugging Face (token in /etc/secrets/hf)."""

import logging
import re
from pathlib import Path

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface
from experiment_02_label_swap import config
from experiment_02_label_swap.eval import jobs

logger = logging.getLogger(__name__)

CARD = """---
license: other
configs:
- config_name: replies
  data_files: "*/*/seed*/generations.jsonl"
- config_name: judge_logs
  data_files: "eval/*/*.jsonl"
---
# Experiment 2 (label-swap training): replies, judgments and per-pair losses

The benchmark replies of Experiment 2 in https://github.com/IvanDobrovolsky/audit_dpo, every call to its judges
({judges}), and the per-pair DPO losses its agreement with Selective DPO is computed from. A run is a trained model, an
arm (the SFT model or a DPO method) and a seed. The files keep their paths under `runs/exp2/`; `make
experiment2:reproduce` recomputes every file in `experiment_02_label_swap/results/` from this revision. The
length-controlled win rate depends on numpy, scikit-learn and the platform, which `benchmarks.csv` records.

The replies repeat each benchmark's prompts under its own licence: AlpacaEval 2.0 (`tatsu-lab/alpaca_eval`,
CC BY-NC 4.0), MT-Bench (`lm-sys/FastChat`, Apache-2.0) and Arena-Hard-Auto v0.1 (`lmarena-ai/arena-hard-auto-v0.1`,
Apache-2.0), at the revisions the repository pins.

| File | One line or row per | Holds |
|---|---|---|
| `<model>/<arm>/seed<k>/generations.jsonl` | benchmark item (AlpacaEval 2.0, MT-Bench, Arena-Hard) | its prompts, the run's replies, how each reply ended and its tokens |
| `<model>/<arm>/seed<k>/gen_summary.json` | run | the checkpoint that answered, the token cap and the reply lengths |
| `<model>/full_dpo/seed<k>/pair_losses_train.parquet` | training pair | its DPO loss when DPO first met it, with the log-probs and reward margin |
| `<model>/hardness_2fold/seed<k>/pair_losses_heldout.parquet` | training pair | its DPO loss under the 2-fold check's model that did not train on it |
| `eval/<judge>/<model>_<arm>_seed<k>.jsonl` | call attempt | every attempt logged; a call's last line counts; `smoke.jsonl` is the smoke run on a stand-in reply; the account's user id is removed |

{table}
"""


def run_files(runs: list[str]) -> list[Path]:
    """Return each pulled run's replies and, if written, its generation summary."""
    folders = [config.RUNS_DIR / run for run in runs]
    names = ("generations.jsonl", "gen_summary.json")
    return [folder / name for folder in folders for name in names if (folder / name).exists()]


def loss_files() -> list[Path]:
    """Return each trained model's per-pair loss files that the agreement with Selective DPO reads, if pulled."""
    paths = [
        config.RUNS_DIR / model / relative
        for model in config.TRAINED_MODELS
        for relative in config.PER_PAIR_LOSSES.values()
    ]
    return [path for path in paths if path.exists()]


def eval_files() -> list[Path]:
    """Return every judge log, runs/exp2/eval/<judge>/*.jsonl; the scored tables are recomputed from them."""
    return sorted(config.EVAL.glob("*/*.jsonl"))


def check_no_account_id(files: dict[str, bytes]) -> None:
    """Stop before a public upload if any judge log still holds the OpenRouter account's user id."""
    leaked = [path for path, data in files.items() if re.search(rb"user_id\W+user_", data)]  # quoted or escaped
    if leaked:
        raise SystemExit(f"publish: an account user id in {leaked}; remove it before publishing")


def card(runs: list[str]) -> str:
    """Return the dataset card: the judges, the files, and per pulled run the attempts each judge logged."""
    judges = " and ".join(f"`{name}` ({pin['model']})" for name, pin in config.JUDGES.items())
    rows = [[run, *(len(jobs.read_calls(run, judge)) for judge in config.JUDGES)] for run in runs]
    table = pd.DataFrame(rows, columns=["Run", *(f"{judge} attempts" for judge in config.JUDGES)])
    return CARD.format(judges=judges, table=huggingface.markdown_table(table))


def main() -> None:
    """Upload the replies, per-pair losses, judge logs and card in one commit; run it only while no judge writes."""
    runs = list(jobs.pulled())  # stops on a run whose replies lack items
    paths = run_files(runs) + loss_files() + eval_files()
    if not paths:
        raise SystemExit(f"publish: no pulled replies or judge logs under {config.RUNS_DIR} to publish")
    files = {path.relative_to(config.RUNS_DIR).as_posix(): path.read_bytes() for path in paths}
    check_no_account_id(files)
    commit = huggingface.upload(config.OUTPUTS_REPO, {"README.md": card(runs), **files})
    repo = f"{audit_dpo.config.HF_ORG}/{config.OUTPUTS_REPO}"
    logger.info("published %s files of %s pulled runs to %s at commit %s", len(files), len(runs), repo, commit)
    logger.info('pin revision="%s" of %s in audit_dpo.config.REVISIONS for make experiment2:reproduce', commit, repo)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
