# Experiment 1: judge panel

**Question.** Among the UltraFeedback pairs Selective DPO drops (H50), how many does a panel of three LLM judges
reverse, confirm or leave contested, compared with the easiest pairs (E20)?

**Status.** Not run yet. The design is in [`docs/protocol.md`](../docs/protocol.md); the commands and their order are
in §9.

| Path | Contents |
|---|---|
| `judge_panel.py` | Command line: `build`, `run` (paid), `audit-sheet`, `score`, `audit-score` |
| `panel/` | Request building, the OpenRouter client, verdict parsing, scoring, agreement, the author audit |
| `config.yaml` | Judges and their pins, the prompt pin, census slices, caps, audit settings |
| `prompts/pairwise_main.txt` | The judges' prompt |
