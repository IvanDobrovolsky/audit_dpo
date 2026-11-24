# Experiment 1: judge panel

**Question.** Among the UltraFeedback pairs Selective DPO drops (H50), how many does a panel of three LLM judges
reverse, confirm or leave contested, compared with the easiest pairs (E20)?

**Status.** Not run yet. The design is in [`docs/protocol.md`](../docs/protocol.md); the steps and their order are
in §9. Every script takes no arguments.

| Path | Contents |
|---|---|
| `config.py` | Judges and their pins, the prompt and its hash, run ids, census slices, caps, audit settings |
| `build_requests.py` | Step 1: builds the census run folder (items, requests, manifest, approval template); no API call |
| `send_requests.py` | Step 2 (**paid**): sends a run's open requests under its newest approval file |
| `approvals.py` | Checks before a paid run sends anything: its build and the approval file in force |
| `openrouter.py` | Pinned request bodies, the verdict rule (`verdict_from_text`), final codes, costs and raw logs |
| `ledger.py` | The spend ledger: the hard cap, a reservation before each attempt and a settlement after it |
| `census_verdicts.py` | Each request's final code and its verdict recomputed from the raw text, and the pair table |
| `draw_audit.py` | Step 3: draws Parts F and A from the complete census and writes the blinded sheets and the key |
| `audit_labels.py` | The blinding gate (audit drawn from this census, key unchanged, every label A or B) and the labels |
| `score_census.py` | Step 5: pair classes, Q1, judge agreement, the length baseline, splits and the flip list |
| `agreement.py` | Wilson and Newcombe intervals, Fleiss' κ, Krippendorff's α, Gwet's AC1, Cohen's κ, bootstrap |
| `wording_check.py` | Step 6 (**paid**): builds, sends and scores the two rewordings on the audit pairs |
| `score_audit.py` | Step 7: author agreement, the TA's precision and the active PPI estimates |
| `active_ppi.py` | Part A's sequential Poisson draw and the PPI estimators |
| `results/` | Final small outputs (CSV and JSON), tracked and byte-stable; run folders stay in `runs/` |

## Rules

- **Final codes** (protocol §9): VALID (A or B) and INVALID (any other answer) are final. REJECTED (HTTP 400, 413
  or 422) is final too, and the request is never sent again. INVALID and REJECTED both give a missing verdict X.
  HALT (the served model or provider is not the pin, or HTTP 401, 402, 403 or 404) stops the run. API_ERROR (HTTP 408,
  429 or 5xx, a transport error, or a reply with no choices) is retried up to `config.MAX_ATTEMPTS` times.
- **Complete census:** every request's last final record is VALID, INVALID or REJECTED. HALT and API_ERROR requests
  are sent again on the next session.
- **Resume:** run `send_requests.py` again. Each request body is rebuilt and checked against its hash in
  `requests.jsonl` before it is sent. Edits to `config.py` or the runner that leave the bodies unchanged do not block
  a resume. A new `config.CENSUS_RUN` builds a new census that sends and pays for every request again, so it changes
  only on purpose.
- **Verdicts:** every script that scores recomputes verdicts from the raw answer text with
  `openrouter.verdict_from_text`, the same rule the run records.
- **Blinding:** `score_census.py` and `wording_check.py` refuse until the audit was drawn from this census and all
  three authors' label files have A or B on every row.
- **Author audit:** Part F takes up to 50 panel-reversed H50 pairs; Part A takes 50 from all of H50, plus Part F's
  shortfall, so the audit always makes 100 draws.
- **Stops:** every stop writes a status line to `checkpoints.jsonl` with the spend and the account balance read from
  OpenRouter at that moment.
