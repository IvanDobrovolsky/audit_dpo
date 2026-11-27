"""Publish the panel answers, the pair table and the audit table on Hugging Face (token in /etc/secrets/hf)."""

import logging

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface
from experiment_01_judge_panel import config, openrouter, panel, score

logger = logging.getLogger(__name__)

REPO = "panel"
CARD = """---
license: mit
configs:
- config_name: answers
  data_files: panel.parquet
- config_name: pairs
  data_files: pairs.parquet
- config_name: audit
  data_files: audit.parquet
---
# Judge panel

The judge panel of Experiment 1 in https://github.com/IvanDobrovolsky/audit_dpo: three LLM judges on every H50 and E20
pair of UltraFeedback-binarized (train_prefs), in both A/B orders (`o1`: the UF-chosen answer is A).

| File | One row per | Holds |
|---|---|---|
| `panel.parquet` | call attempt | every judge answer; a job's last row counts; `item_key` is the `prompt_id`; the account's user id is removed from error texts |
| `pairs.parquet` | H50 and E20 pair | its six verdicts (C: UF-chosen, R: UF-rejected, X: none), `f` (the share R), its class, and `flip` (1: Audit DPO flips its label) |
| `audit.parquet` | audit pair | its part (F: flip check, A: active sample), inclusion probability `pi`, the panel's `f` and class, the three authors' codes and their majority |

{table}
"""


def table() -> pd.DataFrame:
    """Return every judge's answers as one table, judge first, each judge's rows oldest first."""
    answers = pd.concat([panel.read_answers(j).assign(judge=j) for j in config.JUDGES], ignore_index=True)
    return answers[panel.TABLE.names]


def summary(answers: pd.DataFrame) -> pd.DataFrame:
    """Return per judge: the model, the jobs, their final statuses, the answers that are not A or B, and the cost."""
    rows = []
    for name, judge in config.JUDGES.items():
        mine = answers[answers.judge == name]
        last = mine.drop_duplicates(panel.JOB, keep="last")
        ok = last[last.status == "ok"]
        rows.append(
            {
                "Judge": name,
                "Model": judge.model,
                "Jobs": f"{len(last):,}",
                "ok": f"{len(ok):,}",
                "rejected": int((last.status == "rejected").sum()),
                "not A or B": int(ok.text.map(openrouter.verdict_from_text).isna().sum()),
                "Cost (USD)": f"{mine.cost_usd.sum():.2f}",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Once the panel run and the labels are complete, upload the answers, both tables and the card in one commit."""
    answers = table()
    _, tables = score.outputs()
    card = CARD.format(table=huggingface.markdown_table(summary(answers)))
    files = {"README.md": card, "panel.parquet": huggingface.parquet(answers, panel.TABLE), **tables}
    commit = huggingface.upload(REPO, files)
    logger.info("published %s/%s at commit %s", audit_dpo.config.HF_ORG, REPO, commit)
    logger.info('set revision="%s" for the three auditdpo/panel pins in audit_dpo/config.py, then make data', commit)
    logger.info("the logs in %s are then in the table and can be deleted", config.NEW_ANSWERS)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
