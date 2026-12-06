.PHONY: lint typecheck test check

lint:
	cd backend && .venv/bin/ruff check .
	cd frontend && pnpm lint

typecheck:
	cd backend && .venv/bin/mypy app
	cd frontend && pnpm typecheck

test:
	cd backend && .venv/bin/pytest
	cd frontend && pnpm test

check: lint typecheck test
