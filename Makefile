# Run from an activated virtual environment. Targets call `python -m ...` so they work
# the same on Linux, macOS and Windows (Git Bash).

PYTHON ?= python
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu
UV_COMPILE := $(PYTHON) -m uv pip compile pyproject.toml --universal --python-version 3.10 \
	--quiet --custom-compile-command "make lock"

.DEFAULT_GOAL := help
.PHONY: help install lock lint format format-check typecheck test test-slow check security clean

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

install: ## Install pinned dev dependencies, the package (editable) and git hooks
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install --extra-index-url $(TORCH_CPU_INDEX) -r requirements/dev.txt
	$(PYTHON) -m pip install --no-deps -e .
	$(PYTHON) -m pre_commit install --install-hooks

lock: ## Regenerate requirements/*.txt from pyproject.toml (needs uv)
	$(UV_COMPILE) -o requirements/runtime.txt
	$(UV_COMPILE) --extra dev -o requirements/dev.txt

lint: ## Ruff lint
	$(PYTHON) -m ruff check .

format: ## Apply ruff formatting and safe fixes
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

format-check: ## Fail if formatting would change any file
	$(PYTHON) -m ruff format --check .

typecheck: ## mypy --strict on src/ (and the git hook scripts)
	$(PYTHON) -m mypy

test: ## Fast tests with coverage gate (no slow; aws skipped unless RUN_AWS_TESTS=1)
	$(PYTHON) -m pytest -m "not slow"

test-slow: ## Only tests marked slow
	$(PYTHON) -m pytest -m slow --no-cov

check: lint format-check typecheck test ## Everything CI runs

security: ## bandit on src/ and pip-audit on the locked dev set (needs network)
	$(PYTHON) -m bandit -c pyproject.toml -r src scripts
	$(PYTHON) -m pip_audit -r requirements/dev.txt --extra-index-url $(TORCH_CPU_INDEX)

clean: ## Remove caches and build output (keeps .venv and data/)
	$(PYTHON) -c "import pathlib, shutil; \
	[shutil.rmtree(p, ignore_errors=True) for pat in ('build', 'dist', '.pytest_cache', \
	'.mypy_cache', '.ruff_cache', 'htmlcov', '.hypothesis', '**/__pycache__', 'src/*.egg-info') \
	for p in pathlib.Path('.').glob(pat) if '.venv' not in p.parts]; \
	[p.unlink() for p in pathlib.Path('.').glob('.coverage*') if p.is_file()]"
