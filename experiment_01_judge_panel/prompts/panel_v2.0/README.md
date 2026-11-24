# Judge prompts, v2.0

Status: **frozen** (approved by Ivan, 2026-11-09). These files never change; a new wording gets a new version
folder. Their SHA-256 hashes are pinned in `audit_dpo/constants.yaml` under `panel_prompts`.

| File | Use |
|---|---|
| `system.txt` | System message for every request. Same text as Experiment 1. |
| `pairwise_main.txt` | The plan's rubric-free question (§3.3): "which response better answers" the instruction. The census uses only this prompt, and only its verdicts can flip a label. The author audit shows the authors its task, rules and question verbatim, with `system.txt`. |
| `pairwise_reword_1.txt`, `pairwise_reword_2.txt` | Wording check only (after the census, on up to 1,000 H50 census pairs, with `pairwise_main` run again). Same rules, tags and answer format; only the first and last lines differ. It reports how many pairs keep their census class and never changes a flip. |

Rules every file follows:
- no leading or trailing whitespace, so the file's SHA-256 is the message's SHA-256;
- the placeholders `{{INSTRUCTION}}`, `{{RESPONSE_A}}` and `{{RESPONSE_B}}`, each exactly once, filled in one pass
  by `audit_dpo/prompts.py`;
- the judge must answer with one letter, A or B, with no reasoning and no tie (a forced choice, as the course staff
  advised on 2026-11-08). Every pair is judged in both answer orders.

`audit_dpo/prompts.py` loads the files, checks each hash against its pin and checks the placeholders;
`tests/test_prompts.py` tests this.

Decided at freezing (2026-11-09): the line "Do not favor a response for being longer or shorter" stays in every
prompt, and the wording check uses two rewordings. The 2026-11-22 prompt review (`runs/prompt-review-2026-11-22/`,
git-ignored) kept `pairwise_main.txt` unchanged.
