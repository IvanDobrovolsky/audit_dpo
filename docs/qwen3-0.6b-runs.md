# Qwen3-0.6B runs, then Arena-Hard-Auto

`make eval-state` reads where each model stands from `runs/` and the pins, and gives the one command for its next
step. `make pipeline` does that step and checks it.

## Accounts and keys

Each key is a file. The code reads it from there, never from an environment variable. Never print a key or paste it
into a chat.

| File | Account | Make it at | Read by |
|---|---|---|---|
| `/etc/secrets/openai` | OpenAI, prepaid credit, auto-recharge off | platform.openai.com/api-keys | the GPT-6 Luna judge (`PAY=True`) |
| `/etc/secrets/open-router` | OpenRouter, a credit limit on the key; check the account's credit too | openrouter.ai/settings/keys | the DeepSeek V4.1 Flash and Hy4 Flash judges (`PAY=True`) |
| `/etc/secrets/hf` | Hugging Face, write role in the `auditdpo` organization | huggingface.co/settings/tokens | `PUBLISH=True`; the GPU host's checkpoint uploads |

Also needed: write access to the GitHub repository, and a Vast.ai account (cloud.vast.ai) with an SSH key.

`PAY=True` needs both judge key files, even when one judge owes nothing.

On macOS, copy a key, then:

```bash
sudo mkdir -p /etc/secrets && sudo chown "$USER" /etc/secrets && chmod 700 /etc/secrets
pbpaste > /etc/secrets/openai && chmod 600 /etc/secrets/openai
```

On Linux or WSL, `read -rs KEY && printf %s "$KEY" > /etc/secrets/openai && unset KEY`, then the same `chmod`.

On a rented GPU host, before its run:

```bash
ssh -p <port> root@<address> 'mkdir -p /etc/secrets && chmod 700 /etc/secrets'
scp -P <port> /etc/secrets/hf root@<address>:/etc/secrets/
```

A run that trains stops before it starts if the host has no `/etc/secrets/hf`.

## What is left

Each item is the next command `make eval-state` gives, in its order, except the run of the 0.6B Arena-Hard-Auto
replies.

- [x] Publish the 1.7B Arena-Hard-Auto replies, from the machine that collected them:
  `make pipeline MODEL=qwen3-1.7b PUBLISH=True`. It judges none of them.
- [x] Train Qwen3-0.6B's Confirmed DPO and Confirmed+Flipped DPO, and judge every 0.6B run: done on 2026-12-30.
  Rent a host with one NVIDIA A100-SXM4-80GB, the GPU of the other 0.6B runs (the host stops on another). Copy the
  keys there, then run:

  ```bash
  caffeinate -i make pipeline MODEL=qwen3-0.6b HOST=root@<address>:<port> CONFIG=qwen3-0.6b \
    METHODS="confirmed_dpo confirmedflipped_dpo" PAY=True
  ```

  The laptop waits for the host's run and backs it up; `caffeinate -i` keeps a Mac awake. `make train-dashboard-ui`
  shows the training curves at http://127.0.0.1:5001 (pick Model training at the top of MLflow's sidebar), updated
  after each 5-minute copy. If it stops, run the same command again: it finds the host's run, and sends only the calls
  not done. Destroy the instance once the pipeline has copied its outputs.
- [x] Publish the 0.6B runs: `make pipeline MODEL=qwen3-0.6b PUBLISH=True` (published on 2026-12-30 as
  `auditdpo/eval@8d305e3`). Then commit `audit_dpo/train/gpu/pins.json`, `results/` and `docs/overview.md`, and add
  the two new models to the README's released models.
- [x] Arena-Hard-Auto for 1.7B: judged on 2026-12-30 by GPT-6 Luna and DeepSeek V4.1 Flash, scored and published
  (`results/eval_benchmarks.csv`, `results/analysis_direction.csv`). A model's Arena-Hard-Auto waits only for that
  model's runs.
- [x] Hy4 Flash, the third judge, on the nine 1.7B runs (AlpacaEval and MT-Bench, then Arena-Hard-Auto) and the nine
  0.6B runs (AlpacaEval and MT-Bench): judged on 2026-12-31 UTC, scored, and published with both sizes' logs as
  `auditdpo/eval@69ff974`.
- [x] Answer Arena-Hard-Auto with the nine 0.6B models: done on 2027-01-01 UTC. Rent a host with one NVIDIA
  A100-SXM4-80GB, then run:

  ```bash
  caffeinate -i make pipeline MODEL=qwen3-0.6b HOST=root@<address>:<port> CONFIG=qwen3-0.6b-arena-hard
  ```

  Destroy the instance once the pipeline has copied its outputs.
- [x] Judge those replies, from the machine that collected them: `make pipeline MODEL=qwen3-0.6b PAY=True`. Then publish
  them with their judgments: `make pipeline MODEL=qwen3-0.6b PUBLISH=True`. Done on 2027-01-01 UTC, published as
  `auditdpo/eval@34ae6c0`; the reading is in `docs/overview.md`, Next steps 2.
- [x] Train Qwen3-8B: SFT, then Full, Selective and Audit DPO: done on 2027-01-02 UTC, pinned in
  `audit_dpo/train/gpu/pins.json`. Rent one on-demand NVIDIA B200 with at least 500 GB of disk and a fast upload. Copy
  `/etc/secrets/hf` there, then run:

  ```bash
  caffeinate -i make pipeline MODEL=qwen3-8b HOST=root@<address>:<port> CONFIG=qwen3-8b
  ```

  Every 30 minutes each run saves a checkpoint on the host's disk, which a stopped on-demand instance keeps; only the
  finished models are uploaded. If the host stops (the pipeline stops after 30 minutes without it), start the instance
  again and run the same command, with the instance's new address if it changed: each run resumes from its newest
  checkpoint. Destroy the instance once the pipeline has copied its outputs: a stopped one still bills its disk.
- [ ] Answer AlpacaEval, MT-Bench and Arena-Hard-Auto with the four 8B models, on one GPU of more than 80 GB (a 96 GB
  RTX PRO 6000, for example) and at least 150 GB of disk, and judge every 8B run:
  `caffeinate -i make pipeline MODEL=qwen3-8b HOST=root@<address>:<port> CONFIG=qwen3-8b-replies PAY=True`.
  The host needs no `/etc/secrets/hf`. Destroy the instance once the pipeline has copied its outputs.
- [ ] Publish the 8B runs: `make pipeline MODEL=qwen3-8b PUBLISH=True`.

## Decisions for the team

- [x] Next steps 1's reading, decided 2026-12-30 before any Arena-Hard-Auto judgment: the five pairs as named, each
  pair's Arena-Hard-Auto sign against GPT-6 Luna's LC sign (`docs/overview.md`, Next steps 1).
- [x] Hy4 Flash as a third judge and the compound score (the mean of GPT-6 Luna's, DeepSeek V4.1 Flash's and Hy4
  Flash's scores), decided 2026-12-30 before Hy4 Flash judged; neither decides anything (`docs/overview.md`, step 7).
- [x] The main judge: GPT-6 Luna (`MAIN_JUDGE` in `audit_dpo/eval/config.py`), decided 2026-12-30 once it had judged
  every run; OpenAI shuts GPT-4o's snapshot down on 2027-01-14 (`docs/overview.md`, step 7). GPT-4o is deprecated
  since 2026-12-30: no table or figure shows it, and its calls stay on `auditdpo/eval`.
- [ ] Update step 6's reading (`READING_RUN` in `audit_dpo/analysis/config.py`), which uses the deprecated GPT-4o's LC
- [ ] The compound score in code (`docs/overview.md`, step 7): no table shows it yet. The plain mean, as recorded,
  or each judge's scores standardized first.
- [x] A reading rule for the 0.6B Confirmed runs: none from before their results is recorded, so they are reported as
  estimates only (Next steps 2).
- [ ] Whether the paper reports the check of GPT-4o's answer order (`docs/overview.md`, Rules for every step).
- [ ] Whether the paper reports the leaderboard check of GPT-4 Turbo against GPT-6 Luna (`docs/overview.md`,
  Results).
- [x] Arena-Hard-Auto for 0.6B, decided 2026-12-30 after Next steps 1's reading: all nine models, judged by the same
  rules as 1.7B (`docs/overview.md`, Next steps 2).
- [x] A reading rule for 0.6B's Arena-Hard-Auto, fixed on 2027-01-01 UTC before its first judgment: Audit − Selective
  DPO with GPT-6 Luna, by its 95% interval (Next steps 2).
- [ ] A reading rule for the 8B runs, fixed before their results, or they are reported as estimates only.
- [ ] Next steps 3: more seeds, tuning or a larger model; math with verifiable rewards in parallel.
