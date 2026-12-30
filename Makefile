PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce panel-judge panel-audit panel-rater panel-score panel-publish length-difficulty \
	length-subsets length-publish train-publish train-bundle train-host eval-pull eval-judge eval-score eval-publish \
	analysis-agreement analysis-comparison analysis-composition analysis-readings analysis-direction figures pipeline

.venv/bin/python:
	@echo "make: no .venv here; run uv sync first" && exit 1

# Downloads every input pinned in audit_dpo/config.py that is not in data/ yet; needs no token.
data: .venv/bin/python
	$(PY) -m audit_dpo.huggingface

check: .venv/bin/python
	$(RUFF) check .
	$(RUFF) format --check .
	$(PY) -m pytest -q -p no:cacheprovider

format: .venv/bin/python
	$(RUFF) format .
	$(RUFF) check --fix .

reproduce: data
	$(PY) -m audit_dpo.reproduce

# Paid: the judge panel on every H50 and E20 pair.
panel-judge: data
	$(PY) -m audit_dpo.panel.judge

panel-audit: data
	$(PY) -m audit_dpo.panel.audit

panel-rater: data
	$(PY) -m audit_dpo.panel.rater

panel-score: data
	$(PY) -m audit_dpo.panel.score

# Publishes to Hugging Face (needs the team lead's go-ahead), as every *-publish target.
panel-publish: data
	$(PY) -m audit_dpo.panel.publish

length-difficulty: data
	$(PY) -m audit_dpo.length.difficulty

length-subsets: data
	$(PY) -m audit_dpo.length.subsets

length-publish: data
	$(PY) -m audit_dpo.length.publish

train-publish: data
	$(PY) -m audit_dpo.train.publish

train-bundle: data
	$(PY) -m audit_dpo.train.bundle

# GPU: runs a train/gpu configuration on a rented host and copies its outputs into runs/ (HOST=user@address:port
# CONFIG=qwen3-1.7b-arena-hard); it waits while the run goes on there.
train-host: train-bundle  # METHODS="confirmed_dpo confirmedflipped_dpo" trains only the new methods named
	$(PY) -m audit_dpo.train.host $(HOST) $(CONFIG) $(METHODS)

eval-pull: data
	$(PY) -m audit_dpo.eval.pull

# Paid: judges every pulled run.
eval-judge: data  # MODEL=qwen3-1.7b judges only that model's runs
	$(PY) -m audit_dpo.eval.judge $(MODEL)

eval-score: data
	$(PY) -m audit_dpo.eval.score

eval-publish: data
	$(PY) -m audit_dpo.eval.publish

analysis-agreement: data
	$(PY) -m audit_dpo.analysis.agreement

analysis-comparison: data
	$(PY) -m audit_dpo.analysis.comparison

analysis-composition: data
	$(PY) -m audit_dpo.analysis.composition

analysis-readings: .venv/bin/python
	$(PY) -m audit_dpo.analysis.readings

analysis-direction: .venv/bin/python
	$(PY) -m audit_dpo.analysis.direction

# The study for one model as a Metaflow flow (MODEL=qwen3-1.7b); PAY=True sends the judge calls owed (paid), and
# HOST and CONFIG run a train/gpu configuration on a GPU host first. Each step skips the work done.
pipeline: .venv/bin/python
	$(PY) -m audit_dpo.pipeline run --model $(or $(MODEL),qwen3-1.7b) --pay $(or $(PAY),False) \
		$(if $(HOST),--host $(HOST) --gpu-config $(CONFIG)) $(if $(METHODS),--methods "$(METHODS)")

figures: .venv/bin/python
	$(PY) -m audit_dpo.figures.overview
	$(PY) -m audit_dpo.figures.difficulty_map
	$(PY) -m audit_dpo.figures.length
	$(PY) -m audit_dpo.figures.audit
	$(PY) -m audit_dpo.figures.eval_table
	$(PY) -m audit_dpo.figures.rank_agreement
	$(PY) -m audit_dpo.figures.docs_tables
