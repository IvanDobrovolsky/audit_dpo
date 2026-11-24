PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff
E1 := experiment_01_judge_panel
E3 := experiment_03_length_vs_hardness

.PHONY: data check format reproduce

data:
	$(PY) -m audit_dpo.huggingface

check:
	$(RUFF) check .
	$(RUFF) format --check .
	$(PY) -m pytest -q -p no:cacheprovider

format:
	$(RUFF) format .
	$(RUFF) check --fix .

# Recomputes every result in memory and compares it with results/ and the published table; writes and sends nothing.
reproduce:
	$(PY) -m $(E3).reproduce
	$(PY) -m $(E1).reproduce
