"""Publish the benchmark replies, judge calls and per-pair losses on Hugging Face (token in /etc/secrets/hf)."""

import logging
from pathlib import Path

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface, pins
from audit_dpo.eval import config, jobs

logger = logging.getLogger(__name__)

REPO = "eval"

CARD = """---
license: cc-by-nc-4.0
configs:
- config_name: replies
  data_files: "*/*/seed*/generations.jsonl"
- config_name: judge_logs
  data_files: "eval/*/*.jsonl"
---
# Benchmark replies, judgments and per-pair losses

The benchmark replies of the trained models in https://github.com/IvanDobrovolsky/audit_dpo, every call to its judges
({judges}), and the per-pair DPO losses its agreement with Selective DPO is computed from. A run is a trained model, an
arm (the SFT model or a DPO method) and a seed. The files keep their paths under `runs/`; `make
reproduce` recomputes `results/eval_benchmarks.csv` and the `analysis_*` files from this revision. The
length-controlled win rate depends on numpy and scikit-learn, which `eval_benchmarks.csv` records.

GPT-6 Luna is called on OpenAI's own API, on its Flex tier. That is not zero data retention: OpenAI keeps
abuse-monitoring logs for up to 30 days, though no completion is stored (`store` false). Its `cost_usd` is computed
from each call's tokens and OpenAI's Flex prices.
The other judges are called through OpenRouter on one pinned zero-data-retention endpoint each, and their `cost_usd` is
OpenRouter's. OpenAI shuts `gpt-4o-2024-08-06` down on 2027-01-14 and names GPT-6 Luna its replacement, so GPT-4o
is deprecated: it judges no new calls, and its logged calls stay published and are still scored, but the project's
tables and figures leave them out.

Licence: CC BY-NC 4.0, as the AlpacaEval 2.0 prompts it repeats (`tatsu-lab/alpaca_eval`, CC BY-NC 4.0); the
MT-Bench prompts are Apache-2.0 (`lm-sys/FastChat`), and so are the Arena-Hard-Auto v0.1 questions
(`lmarena-ai/arena-hard-auto-v0.1`), all at the revisions the repository pins.

| File | One line or row per | Holds |
|---|---|---|
| `<model>/<arm>/seed<k>/generations.jsonl` | benchmark item (AlpacaEval 2.0, MT-Bench and, where run, Arena-Hard-Auto v0.1) | its prompts, the run's replies, how each reply ended and its tokens |
| `<model>/<arm>/seed<k>/gen_summary.json` | run | the checkpoint that answered, the token cap and the reply lengths |
| `<model>/<arm>/seed<k>/gen_summary_arena_hard.json` | run with Arena-Hard-Auto replies | the session that generated them: its checkpoint, GPU, decoding and reply lengths |
| `<model>/full_dpo/seed<k>/pair_losses_train.parquet` | training pair | its DPO loss when DPO first met it, with the log-probs and reward margin |
| `<model>/hardness_2fold/seed<k>/pair_losses_heldout.parquet` | training pair | its DPO loss under the 2-fold check's model that did not train on it |
| `eval/<judge>/<model>_<arm>_seed<k>.jsonl` | call attempt | every attempt logged; a call's last line counts; OpenRouter's account user id and OpenAI's organization and project ids are removed |

In both per-pair loss tables, `chosen_tokens` and `rejected_tokens` count the whole answer plus 3 tokens
(`<|im_end|>`, a newline and EOS), before truncation to 1,024 tokens.

{table}
"""


def run_files(runs: list[str]) -> list[Path]:
    """Return each pulled run's replies and, if written, its generation summary and its Arena-Hard session's."""
    folders = [audit_dpo.config.RUNS_DIR / run for run in runs]
    return [folder / name for folder in folders for name in jobs.RUN_FILES if (folder / name).exists()]


def loss_files() -> list[Path]:
    """Return each trained model's per-pair loss files that the agreement with Selective DPO reads, if pulled."""
    return [path for path in (audit_dpo.config.RUNS_DIR / name for name in jobs.loss_files()) if path.exists()]


def eval_files() -> list[Path]:
    """Return the judges' logs, runs/eval/<judge>/*.jsonl; the scored tables are recomputed from them."""
    return sorted(path for judge in config.JUDGES for path in (config.EVAL / judge).glob("*.jsonl"))


def card(runs: list[str]) -> str:
    """Return the dataset card: the judges, the files, and per pulled run the attempts each judge logged."""
    names = [
        f"`{name}` ({pin['model']}{', deprecated' * (name in config.RETIRED)})" for name, pin in config.JUDGES.items()
    ]
    judges = ", ".join(names[:-1]) + " and " + names[-1]
    rows = [
        [run, *(len(jobs.read_calls(audit_dpo.config.RUNS_DIR, run, judge)) for judge in config.JUDGES)] for run in runs
    ]
    table = pd.DataFrame(rows, columns=["Run", *(f"{judge} attempts" for judge in config.JUDGES)])
    return CARD.format(judges=judges, table=huggingface.markdown_table(table))


def replaced_judges() -> list[str]:
    """Return the judge-log folders of the pinned revision whose judge is no longer in config.JUDGES."""
    pinned = audit_dpo.config.REVISIONS[REPO].folder / "eval"
    return sorted(f"eval/{folder.name}/" for folder in pinned.glob("*/") if folder.name not in config.JUDGES)


def read_back(commit: str, files: dict[str, str | bytes], deleted: list[str]) -> None:
    """Download a published revision; stop unless it holds each file as uploaded and none of the deleted folders."""
    pinned = audit_dpo.config.REVISIONS[REPO]
    folder = huggingface.download_revision(audit_dpo.config.Revision(repo=pinned.repo, revision=commit))
    sent = {path: x.encode("utf-8") if isinstance(x, str) else x for path, x in files.items()}
    wrong = [path for path, x in sent.items() if not (folder / path).is_file() or (folder / path).read_bytes() != x]
    if wrong := wrong + [path for path in deleted if (folder / path).exists()]:
        raise SystemExit(f"publish: {pinned.repo}@{commit} does not hold {wrong} as uploaded; nothing pinned")


def main() -> str:
    """Upload the replies, losses, judge logs and card, drop replaced judges' logs, in one commit; read back, pin it."""
    jobs.check_extends_pinned(audit_dpo.config.RUNS_DIR)
    runs = list(jobs.pulled(audit_dpo.config.RUNS_DIR))  # stops on a run whose replies lack items
    paths = run_files(runs) + loss_files() + eval_files()
    if not paths:
        raise SystemExit(f"publish: no pulled replies or judge logs under {audit_dpo.config.RUNS_DIR} to publish")
    files = {path.relative_to(audit_dpo.config.RUNS_DIR).as_posix(): path.read_bytes() for path in paths}
    files = {"README.md": card(runs), **files}
    replaced = replaced_judges()
    logger.info("publishing %s files of %s pulled runs, deleting %s", len(files) - 1, len(runs), replaced or "nothing")
    commit = huggingface.upload(REPO, files, replaced, audit_dpo.config.REVISIONS[REPO].revision)
    read_back(commit, files, replaced)
    pins.pin_eval(commit)
    return commit


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
