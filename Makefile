PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce

# Downloads every input pinned in audit_dpo/config.py that is not in data/ yet; needs no token.
# Every experiment target runs it first.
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
reproduce:
	@$(MAKE) --no-print-directory experiment3:reproduce
	@$(MAKE) --no-print-directory experiment1:reproduce

experiment1\:panel: data
	$(PY) -m experiment_01_judge_panel.panel

experiment1\:publish: data
	$(PY) -m experiment_01_judge_panel.publish

experiment1\:audit: data
	$(PY) -m experiment_01_judge_panel.audit

experiment1\:rater: data
	$(PY) -m experiment_01_judge_panel.labelling.rater

experiment1\:score: data
	$(PY) -m experiment_01_judge_panel.score

experiment1\:reproduce: data
	$(PY) -m experiment_01_judge_panel.reproduce

experiment2\:bundle: data
	$(PY) -m experiment_02_label_swap.bundle

experiment2\:publish: data
	$(PY) -m experiment_02_label_swap.publish

experiment2\:publish_sft: data
	$(PY) -m experiment_02_label_swap.publish_sft

experiment2\:hardness: data
	$(PY) -m experiment_02_label_swap.hardness

experiment3\:length_vs_hardness: data
	$(PY) -m experiment_03_length_vs_hardness.length_vs_hardness

experiment3\:build_subsets: data
	$(PY) -m experiment_03_length_vs_hardness.build_subsets

experiment3\:publish_subsets: data
	$(PY) -m experiment_03_length_vs_hardness.publish_subsets

experiment3\:reproduce: data
	$(PY) -m experiment_03_length_vs_hardness.reproduce
