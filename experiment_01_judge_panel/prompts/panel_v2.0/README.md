# Judge-panel prompts, v2.0

Status: **frozen** (approved by Ivan, 2026-11-09). These files never change; a new wording gets a new version
folder.

| File | Use (`docs/protocol.md`) |
|---|---|
| `system.txt` | System message for every request. Same text as Experiment 1. |
| `pairwise_main.txt` | Primary question: rubric-free, as the submitted plan commits (§4). Used in every stage. |
| `pairwise_reword_1.txt`, `pairwise_reword_2.txt` | Wording arm (§2.5): same rules, tags and answer format; only the question wording changes. |
| `../uf4_pairwise_v1.0/user_pairwise.txt` | Rubric arm (§2.5): Experiment 1's prompt, which restates UltraFeedback's four aspects. Reused unchanged. |
| `pointwise_main.txt` | Rating-frame arm (§2.5): scores one response alone, 1 to 10, rubric-free. |
| `padding_filler.txt` | Padding probe (§2.4): content-free text appended to one response. |

Rules every file follows:
- no leading or trailing whitespace, so the file's SHA-256 is the message's SHA-256;
- placeholders `{{INSTRUCTION}}`, `{{RESPONSE_A}}`, `{{RESPONSE_B}}` (pairwise) or `{{RESPONSE}}` (pointwise), each
  exactly once, filled in one pass by `dpoaudit/render.py`;
- the judge must answer with one letter (A or B) or one integer (1 to 10), with no reasoning.

`dpoaudit/prompts.py` loads the files, checks each hash against its pin in `constants.yaml` and checks the
placeholders; `tests/test_prompts.py` tests this.

Decided at freezing (2026-11-09): the line "Do not favor a response for being longer or shorter" stays in every
prompt, and the wording arm uses two rewordings.
