PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce panel-judge panel-audit panel-rater panel-score panel-publish length-difficulty \
	length-subsets length-publish train-publish train-bundle train-host eval-pull eval-judge eval-score eval-publish eval-state \
	analysis-agreement analysis-comparison analysis-composition analysis-readings analysis-direction figures pipeline \
	train-dashboard train-dashboard-ui notebooks report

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

# Publishes runs/ as a new auditdpo/eval revision, reads it back and pins it in audit_dpo/train/gpu/pins.json.
eval-publish: data
	$(PY) -m audit_dpo.eval.publish

# Where each model's runs stand, and the one command that does its next step (MODEL=qwen3-0.6b: that model only).
eval-state: data
	$(PY) -m audit_dpo.eval.state $(MODEL)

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

# The study for one model as a Metaflow flow (MODEL=qwen3-1.7b); PAY=True sends the judge calls owed (paid),
# HOST and CONFIG run a train/gpu configuration on a GPU host first, and PUBLISH=True publishes runs/ at the end and
# pins the revision. Each step skips the work done; the last logs the model's next step, as make eval-state.
pipeline: .venv/bin/python
	$(PY) -m audit_dpo.pipeline run --model $(or $(MODEL),qwen3-1.7b) --pay $(or $(PAY),False) \
		--publish $(or $(PUBLISH),False) \
		$(if $(HOST),--host $(HOST) --gpu-config $(CONFIG)) $(if $(METHODS),--methods "$(METHODS)")

# The MLflow dashboards in runs/mlflow/ of every pinned training run and those in the GPU hosts' copies (MODEL=
# qwen3-0.6b: that model only); make pipeline refreshes its model's, and with HOST= after each 5-minute copy.
train-dashboard: .venv/bin/python
	$(PY) -m audit_dpo.train.dashboard $(MODEL)

# Serves the dashboards at http://127.0.0.1:5001, without MLflow's usage reports or its job runners.
train-dashboard-ui: export MLFLOW_DISABLE_TELEMETRY = true
train-dashboard-ui: export MLFLOW_SERVER_ENABLE_JOB_EXECUTION = false
train-dashboard-ui: .venv/bin/python
	.venv/bin/mlflow ui --backend-store-uri sqlite:///runs/mlflow/mlflow.db --port 5001

figures: .venv/bin/python
	$(PY) -m audit_dpo.figures.overview
	$(PY) -m audit_dpo.figures.engineering
	$(PY) -m audit_dpo.figures.difficulty_map
	$(PY) -m audit_dpo.figures.length
	$(PY) -m audit_dpo.figures.audit
	$(PY) -m audit_dpo.figures.eval_table
	$(PY) -m audit_dpo.figures.rank_agreement
	$(PY) -m audit_dpo.figures.docs_tables

# Opens every notebook in notebooks/ in the browser; make report opens the report alone.
notebooks: data
	$(PY) -m marimo edit notebooks

# Opens the report in the browser: what is out of date, then docs/overview.md with every result.
report: data
	$(PY) -m marimo edit notebooks/report.py
