PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce

# Downloads every input pinned in audit_dpo/config.py into data/; needs no token.
data:
	$(PY) -m audit_dpo.huggingface

check:
	$(RUFF) check .
	$(RUFF) format --check .
	$(PY) -m pytest -q -p no:cacheprovider

format:
	$(RUFF) format .
	$(RUFF) check --fix .

# Recomputes every result from data/ and the tracked answers and labels, and compares it byte for byte with results/
# and the published table. Needs no token; writes and sends nothing.
reproduce:
	$(PY) -m experiment_03_length_vs_hardness.reproduce
	$(PY) -m experiment_01_judge_panel.reproduce
