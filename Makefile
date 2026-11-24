# Run every target from the repo root. Targets cost $0: paid API runs never start from make.
# Only `data` uses the network, to download public files.
PY := nice .venv/bin/python
RUFF := .venv/bin/ruff
E1 := experiment_01_judge_panel
E3 := experiment_03_length_vs_hardness
# Code checked for typing.Any. audit_dpo/subsets.py still uses it and is skipped until it is fixed.
NO_ANY := audit_dpo $(E1)/judge_panel.py tests

.PHONY: data check lint format test reproduce length subsets

data:  ## download the pinned public datasets into data/ and check their SHA-256 (no keys)
	$(PY) -m audit_dpo.fetch_data

check: lint test  ## everything that must pass before a commit

lint:  ## style, docstring and no-Any checks (Google style via ruff); changes nothing
	$(RUFF) check .
	$(RUFF) format --check .
	@hits=$$(grep -rnw --include='*.py' Any $(NO_ANY) | grep -v '^audit_dpo/subsets\.py:'); \
	if [ -n "$$hits" ]; then \
		echo "$$hits"; echo "lint: the lines above use Any; use a precise type (docs/code-guidelines.md)"; exit 1; \
	fi

format:  ## apply ruff formatting and safe fixes
	$(RUFF) format .
	$(RUFF) check --fix .

test:  ## unit tests: sampling, frame, prompts, parser, ledger, judge-panel scoring and audit, agreement statistics
	$(PY) -m pytest -q -p no:cacheprovider

reproduce:  ## Experiment 1 (judge panel): recompute metrics from the raw logs and compare with results/ (no API calls)
	$(PY) $(E1)/analyze_panel.py --check
	$(PY) $(E1)/analyze_crosscheck.py --check
	$(PY) $(E1)/analyze_loss.py --check

length:  ## Experiment 3 (length vs hardness): recompute from the released files (no training or API calls)
	$(PY) -B $(E3)/length_vs_hardness.py

subsets:  ## Experiment 3: write the length arms' training subsets to runs/length-subsets-v1/ (no training or API calls)
	$(PY) -B $(E3)/build_subsets.py
