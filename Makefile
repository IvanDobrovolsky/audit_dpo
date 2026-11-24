PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff
E1 := experiment_01_judge_panel
E3 := experiment_03_length_vs_hardness
RESULTS := $(E3)/results $(E1)/results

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

# Reruns every free step, then fails if any file under a results folder differs from HEAD or is new. It never sends a
# request.
reproduce:
	$(PY) $(E3)/length_vs_hardness.py
	$(PY) $(E3)/build_subsets.py
	if [ -f $(E1)/results/q1.json ]; then $(PY) $(E1)/score_census.py; fi
	if [ -f $(E1)/results/audit.json ]; then $(PY) $(E1)/score_audit.py; fi
	@changed="$$(git status --porcelain --untracked-files=all -- $(RESULTS))" || exit 1; \
	if [ -n "$$changed" ]; then echo "results differ from HEAD:"; echo "$$changed"; exit 1; fi; \
	echo "results match HEAD"
