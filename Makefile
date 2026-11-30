PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce

# Downloads every input pinned in audit_dpo/config.py that is not in data/ yet; needs no token.
# Every experiment target runs it first.
data:
	$(PY) -m audit_dpo.huggingface
	$(PY) -m audit_dpo.raw_files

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

experiment2\:agreement_with_selective_dpo: data
	$(PY) -m experiment_02_label_swap.agreement_with_selective_dpo

experiment2\:estimate_judging_cost: data
	$(PY) -m experiment_02_label_swap.estimate_judging_cost

# Paid: the smoke run sends 12 calls on a stand-in reply; the full run judges every pulled run.
experiment2\:judge_smoke: data
	$(PY) -m experiment_02_label_swap.judge_benchmarks smoke

experiment2\:judge_benchmarks: data
	$(PY) -m experiment_02_label_swap.judge_benchmarks all

experiment2\:score_benchmarks: data
	$(PY) -m experiment_02_label_swap.score_benchmarks

experiment2\:compare_benchmark_arms: data
	$(PY) -m experiment_02_label_swap.compare_benchmark_arms

# Publishes to Hugging Face (needs the team lead's go-ahead): the pulled replies, the judge logs and the scored tables.
experiment2\:publish_benchmarks: data
	$(PY) -m experiment_02_label_swap.publish_benchmarks

experiment3\:length_vs_hardness: data
	$(PY) -m experiment_03_length_vs_hardness.length_vs_hardness

experiment3\:build_subsets: data
	$(PY) -m experiment_03_length_vs_hardness.build_subsets

experiment3\:publish_subsets: data
	$(PY) -m experiment_03_length_vs_hardness.publish_subsets

experiment3\:reproduce: data
	$(PY) -m experiment_03_length_vs_hardness.reproduce
