"""Publish Experiment 2's benchmark replies and judge logs on Hugging Face (token in /etc/secrets/hf)."""

import logging
import re
from pathlib import Path

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface
from experiment_02_label_swap import benchmark_jobs, config, judge_benchmarks

logger = logging.getLogger(__name__)

CARD = """---
license: other
configs:
- config_name: replies
  data_files: "*/*/seed*/generations.jsonl"
- config_name: judge_logs
  data_files: "eval/*/*.jsonl"
---
# Benchmark replies and judgments

The benchmark replies of Experiment 2 in https://github.com/IvanDobrovolsky/audit_dpo and every call to its judges:
{judges}. A run is a trained model, an arm (the SFT model or a DPO method) and a seed. The files keep their paths
under `runs/exp2/` on the machine that judged them: downloaded into `runs/exp2/`, they let
`make experiment2:score_benchmarks` recompute `experiment_02_label_swap/results/benchmarks.csv`, whose rows record the
numpy, scikit-learn and platform the length-controlled win rate depends on.

The replies repeat each benchmark's prompts under its own licence: AlpacaEval 2.0 (`tatsu-lab/alpaca_eval`,
CC BY-NC 4.0), MT-Bench (`lm-sys/FastChat`, Apache-2.0) and Arena-Hard-Auto v0.1 (`lmarena-ai/arena-hard-auto-v0.1`,
Apache-2.0), at the revisions the repository pins.

| File | One line or row per | Holds |
|---|---|---|
| `<model>/<arm>/seed<k>/generations.jsonl` | benchmark item (AlpacaEval 2.0, MT-Bench, Arena-Hard) | its prompts, the run's replies, how each reply ended and its tokens |
| `<model>/<arm>/seed<k>/gen_summary.json` | run | the checkpoint that answered, the token cap and the reply lengths |
| `eval/<judge>/<model>_<arm>_seed<k>.jsonl` | call attempt | every attempt logged; a call's last line counts; `smoke.jsonl` is the smoke run on a stand-in reply; the account's user id is removed |

{table}
"""


def run_files(runs: list[str]) -> list[Path]:
    """Return each pulled run's replies and, if written, its generation summary."""
    folders = [config.RUNS_DIR / run for run in runs]
    names = ("generations.jsonl", "gen_summary.json")
    return [folder / name for folder in folders for name in names if (folder / name).exists()]


def eval_files() -> list[Path]:
    """Return every judge log, runs/exp2/eval/<judge>/*.jsonl; the scored tables are recomputed from them."""
    return sorted(config.EVAL.glob("*/*.jsonl"))


def check_no_account_id(files: dict[str, bytes]) -> None:
    """Stop before a public upload if any judge log still holds the OpenRouter account's user id."""
    leaked = [path for path, data in files.items() if re.search(rb"user_id\W+user_", data)]  # quoted or escaped
    if leaked:
        raise SystemExit(f"publish_benchmarks: an account user id in {leaked}; remove it before publishing")


def card(runs: list[str]) -> str:
    """Return the dataset card: the judges, the files, and per pulled run the attempts each judge logged."""
    judges = " and ".join(f"`{name}` ({pin['model']})" for name, pin in config.JUDGES.items())
    rows = [[run, *(len(judge_benchmarks.read_calls(run, judge)) for judge in config.JUDGES)] for run in runs]
    table = pd.DataFrame(rows, columns=["Run", *(f"{judge} attempts" for judge in config.JUDGES)])
    return CARD.format(judges=judges, table=huggingface.markdown_table(table))


def main() -> None:
    """Upload the replies, the judge logs and the card in one commit; run it only while no judge writes."""
    runs = list(benchmark_jobs.pulled())  # stops on a run whose replies lack items
    paths = run_files(runs) + eval_files()
    if not paths:
        raise SystemExit(f"publish_benchmarks: no pulled replies or judge logs under {config.RUNS_DIR} to publish")
    files = {path.relative_to(config.RUNS_DIR).as_posix(): path.read_bytes() for path in paths}
    check_no_account_id(files)
    commit = huggingface.upload(config.BENCHMARKS_REPO, {"README.md": card(runs), **files})
    repo = f"{audit_dpo.config.HF_ORG}/{config.BENCHMARKS_REPO}"
    logger.info("published %s files of %s pulled runs to %s at commit %s", len(files), len(runs), repo, commit)
    logger.info('pin revision="%s" of %s in audit_dpo.config.INPUTS to rebuild the benchmark results', commit, repo)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
