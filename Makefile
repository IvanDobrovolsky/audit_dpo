PY := nice .venv/bin/python -B
RUFF := .venv/bin/ruff

.PHONY: data check format reproduce panel-judge panel-audit panel-rater panel-score panel-publish length-hardness \
	length-subsets length-publish train-publish train-bundle eval-smoke eval-judge eval-score eval-publish \
	analysis-agreement analysis-comparison analysis-composition

# Downloads every input pinned in audit_dpo/config.py that is not in data/ yet; needs no token.
data:
	$(PY) -m audit_dpo.huggingface

check:
	$(RUFF) check .
	$(RUFF) format --check .
	$(PY) -m pytest -q -p no:cacheprovider

format:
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

# Paid: the smoke run sends 16 calls on a stand-in reply (more if a judgment needs its second attempt); eval-judge
# judges every pulled run.
eval-smoke: data
	$(PY) -m audit_dpo.eval.judge smoke

eval-judge: data
	$(PY) -m audit_dpo.eval.judge all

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
