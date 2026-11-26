PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce FORCE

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

# Make cannot list a target with a colon as a prerequisite, so reproduce calls them.
reproduce: data
	@$(MAKE) --no-print-directory experiment3:reproduce
	@$(MAKE) --no-print-directory experiment1:reproduce

experiment1\:panel: FORCE
	$(PY) -m experiment_01_judge_panel.panel

experiment1\:publish: FORCE
	$(PY) -m experiment_01_judge_panel.publish

experiment1\:audit: FORCE
	$(PY) -m experiment_01_judge_panel.audit

experiment1\:rater: FORCE
	$(PY) -m experiment_01_judge_panel.rater.rater

experiment1\:score: FORCE
	$(PY) -m experiment_01_judge_panel.score

experiment1\:wording: FORCE
	$(PY) -m experiment_01_judge_panel.wording

experiment1\:reproduce: FORCE
	$(PY) -m experiment_01_judge_panel.reproduce

experiment3\:length_vs_hardness: FORCE
	$(PY) -m experiment_03_length_vs_hardness.length_vs_hardness

experiment3\:build_subsets: FORCE
	$(PY) -m experiment_03_length_vs_hardness.build_subsets

experiment3\:publish_subsets: FORCE
	$(PY) -m experiment_03_length_vs_hardness.publish_subsets

experiment3\:reproduce: FORCE
	$(PY) -m experiment_03_length_vs_hardness.reproduce

FORCE:
