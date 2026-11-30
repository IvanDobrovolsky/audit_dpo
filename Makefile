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
	@$(MAKE) --no-print-directory experiment2:reproduce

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

experiment2\:reproduce: data
	$(PY) -m experiment_02_label_swap.reproduce

experiment2\:bundle: data
	$(PY) -m experiment_02_label_swap.bundle

experiment2\:publish: data
	$(PY) -m experiment_02_label_swap.publish

experiment2\:analysis\:agreement: data
	$(PY) -m experiment_02_label_swap.analysis.agreement

# Paid: the smoke run sends 16 calls on a stand-in reply (more if a judgment needs its second attempt); the full run
# judges every pulled run.
experiment2\:eval\:judge_smoke: data
	$(PY) -m experiment_02_label_swap.eval.judge smoke

experiment2\:eval\:judge: data
	$(PY) -m experiment_02_label_swap.eval.judge all

experiment2\:eval\:score: data
	$(PY) -m experiment_02_label_swap.eval.score

experiment2\:analysis\:comparison: data
	$(PY) -m experiment_02_label_swap.analysis.comparison

experiment2\:analysis\:training_sets: data
	$(PY) -m experiment_02_label_swap.analysis.training_sets

# Publishes to Hugging Face (needs the team lead's go-ahead): the pulled replies and the judge logs.
experiment2\:eval\:publish: data
	$(PY) -m experiment_02_label_swap.eval.publish

experiment3\:length_vs_hardness: data
	$(PY) -m experiment_03_length_vs_hardness.length_vs_hardness

experiment3\:build_subsets: data
	$(PY) -m experiment_03_length_vs_hardness.build_subsets

experiment3\:publish_subsets: data
	$(PY) -m experiment_03_length_vs_hardness.publish_subsets

experiment3\:reproduce: data
	$(PY) -m experiment_03_length_vs_hardness.reproduce
