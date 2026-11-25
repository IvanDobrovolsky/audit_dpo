"""Publish the panel answers with a short card on Hugging Face (token in /etc/secrets/hf) and print the revision to pin."""

import pandas as pd

import audit_dpo.config
from audit_dpo import huggingface
from experiment_01_judge_panel import config, openrouter, panel

REPO = "panel-answers"
CARD = """---
license: mit
---
# Panel answers

Every answer of the judge panel in Experiment 1 of https://github.com/IvanDobrovolsky/audit_dpo. Three judges judged
each H50 and E20 pair of UltraFeedback-binarized (train_prefs, keyed by prompt_id) in both A/B orders: one JSON line
per call attempt, and a job's last line counts. The account's user id is removed from error texts.

{table}
"""


def summary() -> pd.DataFrame:
    """Return per judge: the model, the jobs, their final statuses, the answers that are not A or B, and the cost."""
    rows = []
    for name, judge in config.JUDGES.items():
        answers = panel.read_answers(name)
        last = answers.drop_duplicates(panel.JOB, keep="last")
        ok = last[last.status == "ok"]
        rows.append(
            {
                "Judge": name,
                "Model": judge.model,
                "Jobs": f"{len(last):,}",
                "ok": f"{len(ok):,}",
                "rejected": int((last.status == "rejected").sum()),
                "not A or B": int(ok.text.map(openrouter.verdict_from_text).isna().sum()),
                "Cost (USD)": f"{answers.cost_usd.sum():.2f}",
            }
        )
    return pd.DataFrame(rows)


def markdown_table(table: pd.DataFrame) -> str:
    """Return a table as GitHub markdown."""
    lines = [list(table.columns), ["---"] * len(table.columns), *table.astype(str).to_numpy().tolist()]
    return "\n".join("| " + " | ".join(cells) + " |" for cells in lines)


def main() -> None:
    """Upload the three answers files and the card in one commit, and print the commit to pin."""
    files = {
        f"{judge}.jsonl": (config.ANSWERS / f"{judge}.jsonl").read_text(encoding="utf-8") for judge in config.JUDGES
    }
    commit = huggingface.upload(REPO, {"README.md": CARD.format(table=markdown_table(summary())), **files})
    print(f"published {audit_dpo.config.HF_ORG}/{REPO} at commit {commit}")
    print(f'set revision="{commit}" in the panel_answers pins of INPUTS in audit_dpo/config.py, then run make data')


if __name__ == "__main__":
    main()
