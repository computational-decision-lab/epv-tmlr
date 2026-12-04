PYTHON ?= python3
BUILD ?= build

.PHONY: test audit agentdojo certification pdf

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s study/tests
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s audit -p 'test_mini_wob.py'
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s audit/certification -p 'test_audit.py'

audit:
	$(PYTHON) agentdojo/recompute_missing_aware_bounds.py

agentdojo: audit

certification:
	mkdir -p $(BUILD)
	$(PYTHON) -m study.run_certification_simulation \
		--protocol study/certification_protocol.json \
		--output $(BUILD)/certification-simulation.json

pdf:
	latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=$(BUILD) manuscript/main.tex
