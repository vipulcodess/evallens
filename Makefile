.PHONY: lint typecheck test build build-cloudflare check

lint:
	cd backend && .venv/bin/ruff check .
	cd frontend && pnpm lint

typecheck:
	cd backend && .venv/bin/mypy app
	cd frontend && pnpm typecheck

test:
	cd backend && .venv/bin/pytest
	cd frontend && pnpm test

build:
	cd frontend && pnpm build

build-cloudflare:
	cd frontend && pnpm build:cloudflare && pnpm exec wrangler deploy --dry-run

check: lint typecheck test
