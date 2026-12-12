PY      ?= .venv/bin/python
UVICORN ?= .venv/bin/uvicorn
TRIALS  ?= 40
GRAPH   ?= graphsage

.PHONY: help setup data train train-pca ml api web seed dev test test-ml test-api test-web lint build clean

help:            ## show targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:           ## create .venv (Python 3.12), install services and web deps
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -e "services/ml[dev]" -e "services/api[dev]"
	uv pip install --python $(PY) torch --index-url https://download.pytorch.org/whl/cpu
	npm --prefix apps/web ci

data:            ## generate the synthetic 60,000-applicant dataset
	cd services/ml && ../../$(PY) -m creditai_ml.cli generate

train:           ## run the 8-stage pipeline (TRIALS=40 GRAPH=graphsage|pca)
	cd services/ml && ../../$(PY) -m creditai_ml.cli train --trials $(TRIALS) --graph $(GRAPH)

train-pca:       ## reproduce the paper's reported run (PCA fallback, no relational signal)
	$(MAKE) train GRAPH=pca TRIALS=20

ml:              ## ML service on :8001
	$(UVICORN) app.main:app --app-dir services/ml --port 8001 --reload

api:             ## API gateway on :8000
	cd services/api && ../../$(UVICORN) app.main:app --port 8000 --reload

web:             ## web app on :5173
	npm --prefix apps/web run dev

seed:            ## staff accounts + 450 back-test applications (needs ml running)
	cd services/api && ../../$(PY) -m app.seed --applications 450 --days 60

dev:             ## run ml, api and web together
	./scripts/dev.sh

test: test-ml test-api test-web  ## all test suites

test-ml:
	cd services/ml && ../../$(PY) -m pytest -q

test-api:
	cd services/api && ../../$(PY) -m pytest -q

test-web:
	npm --prefix apps/web run typecheck && npm --prefix apps/web test

lint:            ## ruff + tsc
	.venv/bin/ruff check services/ml services/api
	npm --prefix apps/web run typecheck

build:           ## production web bundle
	npm --prefix apps/web run build

clean:           ## remove caches and build output (keeps data and trained models)
	rm -rf apps/web/dist .pytest_cache services/*/.pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
