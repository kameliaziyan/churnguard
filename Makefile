# Shortcuts for every common task. Run `make help` to list them.
PYTHON := .venv/bin/python

.PHONY: help install db data etl train index setup backend frontend test lint evals clean-db

help: ## Show this help
	@grep -E '^[a-z-]+:.*##' Makefile | awk -F ':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

install: ## Create the virtualenv and install backend and frontend packages
	cd backend && python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
	cd frontend && npm ci

db: ## Start PostgreSQL in Docker and wait until it is ready
	docker compose up -d --wait

data: ## Generate the synthetic CSV files
	cd backend && $(PYTHON) ../data/generator/generate.py

etl: ## Load, clean and build features
	cd backend && $(PYTHON) -m app.etl.pipeline

train: ## Train the churn model and score all customers
	cd backend && $(PYTHON) -m app.ml.train

index: ## Chunk and embed the playbooks into pgvector
	cd backend && $(PYTHON) -m app.rag.index

setup: db data etl train index ## Everything above, in the right order

backend: ## Start the API on http://localhost:8000
	cd backend && $(PYTHON) -m uvicorn app.main:app --reload --port 8000

frontend: ## Start the web app on http://localhost:5173
	cd frontend && npm run dev

test: ## Run the backend tests
	cd backend && $(PYTHON) -m pytest -q

lint: ## Check the Python code style
	cd backend && $(PYTHON) -m ruff check . ../data/generator ../evals

evals: ## Run the 30 evaluation questions
	cd backend && $(PYTHON) ../evals/run_evals.py

clean-db: ## Stop PostgreSQL and DELETE all of its data
	docker compose down --volumes
