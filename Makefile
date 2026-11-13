# Run every target from the repo root. Targets cost $0: paid API stages never run from make.
# Only `data` uses the network, to download public files.
RUN_ID ?= dryrun-2026-10-04
PY := nice .venv/bin/python
RUFF := .venv/bin/ruff
E1 := experiment_01_judge_panel
E3 := experiment_03_length_vs_hardness

.PHONY: data check lint format test dryrun ledger reproduce length subsets

data:  ## download the pinned public datasets into data/ and check their SHA-256 (no keys)
	$(PY) -m dpoaudit.fetch_data

check: lint test  ## everything that must pass before a commit

lint:  ## style and docstring checks (Google style via ruff); changes nothing
	$(RUFF) check .
	$(RUFF) format --check .

format:  ## apply ruff formatting and safe fixes
	$(RUFF) format .
	$(RUFF) check --fix .

test:  ## unit tests: sampler, parser, renderer, formulas, tokenizer, pinned-data checks
	$(PY) -m pytest -q --junitxml=runs/$(RUN_ID)/pytest_stage2.xml

dryrun: check  ## judge-panel calibration dry run (offline): frame -> sample -> render -> lengths, into runs/$(RUN_ID)/
	$(PY) $(E1)/prepare_dryrun.py --run-id $(RUN_ID)

ledger:  ## judge-panel calibration token counts and cost ledger from runs/$(RUN_ID)/ (offline)
	$(PY) $(E1)/prepare_ledger.py --run-id $(RUN_ID)

reproduce:  ## Experiment 1 (judge panel): recompute metrics from the raw logs and compare with results/ (no API calls)
	$(PY) $(E1)/analyze_panel.py --check
	$(PY) $(E1)/analyze_crosscheck.py --check
	$(PY) $(E1)/analyze_loss.py --check

length:  ## Experiment 3 (length vs hardness): recount length vs hardness from released files (no training, no API calls)
	$(PY) -B $(E3)/length_vs_hardness.py

subsets:  ## Experiment 3: build the training subsets for the length arms into runs/length-subsets-v1/ (no training, no API calls)
	$(PY) -B $(E3)/build_subsets.py
