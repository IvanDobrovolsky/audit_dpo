"""Publish every panel answer as one table on Hugging Face (token in /etc/secrets/hf) and log the revision to pin."""

import logging

import pandas as pd

import audit_dpo.config
import audit_dpo.log
from audit_dpo import huggingface
from experiment_01_judge_panel import config, openrouter, panel

logger = logging.getLogger(__name__)

REPO = "panel"
CARD = """---
license: mit
---
# Panel

Every answer of the judge panel in Experiment 1 of https://github.com/IvanDobrovolsky/audit_dpo, as one table
(`panel.parquet`). Three judges judged each H50 and E20 pair of UltraFeedback-binarized (train_prefs; `item_key` is
the `prompt_id`) in both A/B orders (`o1`: the UF-chosen answer is A). One row per call attempt; a job's last row
counts. The account's user id is removed from error texts.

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
    """Upload the table and its card in one commit, and log the commit to pin."""
    answers = table()
    card = CARD.format(table=huggingface.markdown_table(summary(answers)))
    commit = huggingface.upload(REPO, {"README.md": card, "panel.parquet": huggingface.parquet(answers, panel.TABLE)})
    logger.info("published %s/%s at commit %s", audit_dpo.config.HF_ORG, REPO, commit)
    logger.info('set revision="%s" in INPUTS["panel"] in audit_dpo/config.py and run make data', commit)
    logger.info("the logs in %s are then in the table and can be deleted", config.NEW_ANSWERS)


if __name__ == "__main__":
    audit_dpo.log.setup()
    main()
