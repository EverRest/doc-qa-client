.PHONY: run-backend run-frontend run test lint format clean help up down

help:
	@echo "make up            — Start all services in Docker"
	@echo "make down          — Stop all services"
	@echo "make run-backend   — Run FastAPI backend locally"
	@echo "make run-frontend  — Run Streamlit frontend locally"
	@echo "make test          — Run tests"
	@echo "make lint          — Lint with ruff"
	@echo "make format        — Format with ruff"

up:
	docker compose up -d --build

down:
	docker compose down

run-backend:
	PYTHONPATH=src uvicorn api.main:app --reload --port 8000

run-frontend:
	PYTHONPATH=src API_URL=http://localhost:8000 streamlit run src/ui/streamlit_app.py

test:
	PYTHONPATH=src python -m pytest tests/ -v

lint:
	ruff check src/ tests/

format:
	ruff check --fix src/ tests/
	ruff format src/ tests/

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
