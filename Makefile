# Short commands for everything. `make help` lists them.
CONFIG ?= configs/config.yaml
TRAIN_CONFIG ?= configs/train_verifier.yaml
PY ?= python

.PHONY: help install weights data sample train train-seeds sweep eval extras reanalysis annotation negation-review tables report demo demo-offline mcp test lint docker docker-full docker-run clean

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/ :/'

install: ## install the dependencies and the package
	pip install -r requirements-dev.txt && pip install -e .

weights: ## download my fine-tuned verifier from the Hugging Face hub (sha256 checked)
	$(PY) scripts/download_weights.py

data: ## download SciFact + Climate-FEVER, preprocess, build the contrast set
	$(PY) data/scripts/download.py
	$(PY) data/scripts/preprocess.py --raw data/raw/scifact --out data/processed/scifact
	$(PY) data/scripts/build_contrast_set.py --data data/processed/scifact

sample: ## prepare the toy sample (offline mode, tests)
	$(PY) data/scripts/preprocess.py --raw data/sample --out data/processed/sample
	$(PY) data/scripts/build_contrast_set.py --data data/processed/sample

train: ## fine-tune the verifier (1 seed)
	$(PY) scripts/train_verifier.py --config $(TRAIN_CONFIG)

train-seeds: ## fine-tune with the 3 seeds of the config
	$(PY) scripts/train_verifier.py --config $(TRAIN_CONFIG) --all-seeds

sweep: ## hyperparameter grid search
	$(PY) scripts/train_verifier.py --config $(TRAIN_CONFIG) --sweep

eval: ## main experiments: retrieval, baselines, pipeline + ablations, calibration, errors
	$(PY) scripts/evaluate.py retrieval --config $(CONFIG)
	$(PY) scripts/evaluate.py baselines --config $(CONFIG)
	$(PY) scripts/evaluate.py calibration --config $(CONFIG)
	$(PY) scripts/evaluate.py pipeline --config $(CONFIG)
	$(PY) scripts/evaluate.py errors --config $(CONFIG)

extras: ## stress tests: contrast set, French bank set, Climate-FEVER, efficiency
	$(PY) scripts/evaluate.py given --dataset contrast --config $(CONFIG)
	$(PY) scripts/evaluate.py given --dataset french --config $(CONFIG)
	$(PY) scripts/evaluate.py given --dataset climate --config $(CONFIG)
	$(PY) scripts/evaluate.py efficiency --config $(CONFIG)

reanalysis: ## CPU re-analyses of the saved predictions (aggregation, oracle groups, overlap, abstention)
	$(PY) scripts/reanalysis.py
	$(PY) scripts/abstention_transfer.py

annotation: ## error analysis tables + kappa from results/annotation/pass1.xlsx and pass2.xlsx
	$(PY) scripts/annotation_kit.py tables
	$(PY) scripts/annotation_kit.py kappa

negation-review: ## score the negation/direction edits judged valid in results/negation_review.xlsx
	$(PY) scripts/negation_review.py score

tables: ## markdown tables + figures from results/
	$(PY) scripts/make_tables.py
	$(PY) scripts/make_figures.py

report: ## report/report_draft.md -> report.pdf (needs pandoc + Chrome)
	$(PY) scripts/build_report.py

demo: ## Gradio demo on http://localhost:7860
	$(PY) app.py

demo-offline: sample ## demo without any model download (rule-based baseline)
	CLAIMGUARD_CONFIG=configs/offline.yaml $(PY) app.py

mcp: ## start the MCP server (stdio)
	$(PY) -m claimguard.mcp_server

test: sample ## unit tests with coverage
	$(PY) -m pytest --cov=claimguard --cov-report=term-missing

lint: ## code style
	ruff check .

docker: ## build the light image (offline baseline)
	docker build -t claimguard .

docker-full: ## build the full image (downloads SciFact, my verifier and the retrieval models)
	docker build -t claimguard-full --build-arg FULL=1 .

docker-run: ## run the demo in Docker
	docker run --rm -p 7860:7860 claimguard

clean: ## caches and logs only (results/ is versioned and never deleted by make)
	rm -rf .pytest_cache .ruff_cache logs/*.jsonl
