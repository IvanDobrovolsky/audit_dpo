# $0 targets only; paid API stages are never run from make. Only `data` uses the network (public files).
RUN_ID ?= dryrun-2026-10-04
PY := nice .venv/bin/python

.PHONY: data check dryrun ledger reproduce

data:  ## download the pinned public datasets into data/ and check their SHA-256 (no keys)
	$(PY) code/fetch_data.py

check:  ## unit tests: sampler, parser, renderer, formulas, tokenizer, pinned-data checks
	$(PY) -m pytest -q --junitxml=runs/$(RUN_ID)/pytest_stage2.xml

dryrun: check  ## S0 preparation dry run (offline): frame -> sample -> render -> lengths, into runs/$(RUN_ID)/
	$(PY) code/prepare_dryrun.py --run-id $(RUN_ID)

ledger:  ## S0 token counts and cost ledger from runs/$(RUN_ID)/ and the Experiment 1 log (offline)
	$(PY) code/prepare_ledger.py --run-id $(RUN_ID)

reproduce:  ## recompute Experiment 1 (judge panel) metrics from raw/ and compare with results/ (no API calls)
	$(PY) code/analyze_panel.py --check
	$(PY) code/analyze_crosscheck.py --check
	$(PY) code/analyze_loss.py --check
