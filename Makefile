PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce panel-judge panel-audit panel-rater panel-score panel-publish length-hardness \
	length-subsets length-publish train-publish train-bundle eval-judge eval-score eval-publish \
	analysis-agreement analysis-comparison analysis-composition \
	figures figures-overview figures-hardness_map figures-length figures-audit figures-eval_table figures-rank_agreement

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

length-hardness: data
	$(PY) -m audit_dpo.length.hardness

length-subsets: data
	$(PY) -m audit_dpo.length.subsets

length-publish: data
	$(PY) -m audit_dpo.length.publish

train-publish: data
	$(PY) -m audit_dpo.train.publish

train-bundle: data
	$(PY) -m audit_dpo.train.bundle

# Paid: judges every pulled run.
eval-judge: data
	$(PY) -m audit_dpo.eval.judge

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

figures: figures-overview figures-hardness_map figures-length figures-audit figures-eval_table figures-rank_agreement

figures-overview: data
	$(PY) -m audit_dpo.figures.overview

figures-hardness_map: data
	$(PY) -m audit_dpo.figures.hardness_map

figures-length: data
	$(PY) -m audit_dpo.figures.length

figures-audit: data
	$(PY) -m audit_dpo.figures.audit

figures-eval_table: data
	$(PY) -m audit_dpo.figures.eval_table

figures-rank_agreement: data
	$(PY) -m audit_dpo.figures.rank_agreement
