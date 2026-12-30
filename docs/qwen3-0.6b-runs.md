# Qwen3-0.6B runs, then Arena-Hard-Auto

`make eval-state` reads where each model stands from `runs/` and the pins, and gives the one command for its next
step. `make pipeline` does that step and checks it.

## Accounts and keys

Each key is a file. The code reads it from there, never from an environment variable. Never print a key or paste it
into a chat.

| File | Account | Make it at | Read by |
|---|---|---|---|
| `/etc/secrets/openai` | OpenAI, prepaid credit, auto-recharge off | platform.openai.com/api-keys | the GPT-6 Luna judge (`PAY=True`) |
| `/etc/secrets/open-router` | OpenRouter, a credit limit on the key; check the account's credit too | openrouter.ai/settings/keys | the DeepSeek V4.1 Flash judge (`PAY=True`) |
| `/etc/secrets/hf` | Hugging Face, write role in the `auditdpo` organization | huggingface.co/settings/tokens | `PUBLISH=True`; the GPU host's checkpoint uploads |
| `/etc/secrets/forge` | W&B, a member of the `auditdpo` team | forge.coreweave.com/wandb/authorize | the GPU host's training curves; optional |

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
scp -P <port> /etc/secrets/hf /etc/secrets/forge root@<address>:/etc/secrets/
```

A run that trains stops before it starts if the host has no `/etc/secrets/hf`.

## What is left

Each item is the next command `make eval-state` gives, in its order.

- [ ] Publish the 1.7B Arena-Hard-Auto replies, from the machine that collected them:
  `make pipeline MODEL=qwen3-1.7b PUBLISH=True`. It judges none of them.
- [ ] Train Qwen3-0.6B's Confirmed DPO and Confirmed+Flipped DPO, and judge every 0.6B run. Rent a host with one
  NVIDIA A100-SXM4-80GB, the GPU of the other 0.6B runs (the host stops on another). Copy the keys there, then run:

  ```bash
  caffeinate -i make pipeline MODEL=qwen3-0.6b HOST=root@<address>:<port> CONFIG=qwen3-0.6b \
    METHODS="confirmed_dpo confirmedflipped_dpo" PAY=True
  ```

  The laptop waits for the host's run and backs it up; `caffeinate -i` keeps a Mac awake. If it stops, run the same
  command again: it finds the host's run, and sends only the calls not done. Destroy the instance once the pipeline
  has copied its outputs.
- [ ] Publish the 0.6B runs: `make pipeline MODEL=qwen3-0.6b PUBLISH=True`. Then commit
  `audit_dpo/train/gpu/pins.json`, `results/` and `docs/overview.md`, and add the two new models to the README's
  released models.
- [ ] Arena-Hard-Auto, last. Once the team has decided the reading below, add `qwen3-1.7b` to `ARENA_HARD_MODELS` in
  `audit_dpo/eval/config.py`, then run `make pipeline MODEL=qwen3-1.7b PAY=True`, then `PUBLISH=True`. The judge
  refuses its calls while a run of either model lacks replies or any other call is owed.
- [ ] W&B: create the `auditdpo` team, move the earlier runs into it (artifacts stay behind), and add the two 1.7B
  Confirmed runs from their published logs.

## Decisions for the team

- [ ] Next steps 1's reading. It counts "the five pairs whose LC and MT-Bench differences have the same sign". With
  GPT-4o, 5 of the 6 pairs have the same sign; with GPT-6 Luna, which gives the reading, 2 of 6; with DeepSeek V4.1
  Flash, 4 of 6 [verified: `results/analysis_direction.csv`, `lc_as_mt`, 1.7B]. Decide which pairs it reads before
  Arena-Hard-Auto is judged; a change is reported as a deviation.
- [ ] The main judge: `MAIN_JUDGE` in `audit_dpo/eval/config.py` is GPT-4o, whose snapshot OpenAI shuts down on
  2027-01-14 (`docs/overview.md`, step 7).
- [ ] A reading rule for the 0.6B Confirmed runs, fixed before their results, or they are reported as estimates only
  (Next steps 2).
- [ ] Whether the paper reports the check of GPT-4o's answer order (`docs/overview.md`, Rules for every step).
- [ ] Arena-Hard-Auto for 0.6B, after Next steps 1's reading. It needs a `qwen3-0.6b-arena-hard` configuration in
  `audit_dpo/train/gpu/config.py` and a GPU run.
- [ ] Next steps 3: more seeds, tuning or a larger model; math with verifiable rewards in parallel.
