PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff
E1 := experiment_01_judge_panel
E3 := experiment_03_length_vs_hardness

.PHONY: data check format reproduce

data:
	$(PY) -m audit_dpo.fetch_data

check:
	$(RUFF) check .
	$(RUFF) format --check .
	$(PY) -m pytest -q -p no:cacheprovider

format:
	$(RUFF) format .
	$(RUFF) check --fix .

reproduce:
	$(PY) $(E1)/analyze_panel.py --check
	$(PY) $(E1)/analyze_crosscheck.py --check
	$(PY) $(E1)/analyze_loss.py --check
	$(PY) $(E3)/length_vs_hardness.py --check
	$(PY) $(E3)/build_subsets.py --check
