# Run from an activated virtual environment. Targets call `python -m ...` so they work
# the same on Linux, macOS and Windows (Git Bash).

PYTHON ?= python
TORCH_CPU_INDEX := https://download.pytorch.org/whl/cpu
UV_COMPILE := $(PYTHON) -m uv pip compile pyproject.toml --universal --python-version 3.10 \
	--quiet --custom-compile-command "make lock"

.DEFAULT_GOAL := help
.PHONY: help install install-ci lock lint format format-check typecheck test test-slow check \
	security citations clean ci-local ci-lint ci-typecheck ci-test ci-security ci-infra-lint \
	ci-notebook hygiene

# Base ref for `make hygiene`; CI passes the PR's base SHA instead.
HYGIENE_BASE ?= main
REPORTS := reports
# Seconds one notebook cell may take in `make ci-notebook` (the whole dry run takes ~2 min).
NB_CELL_TIMEOUT ?= 600

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

install: ## Install pinned dev dependencies, the package (editable) and git hooks
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install --extra-index-url $(TORCH_CPU_INDEX) -r requirements/dev.txt
	$(PYTHON) -m pip install --no-deps -e .
	$(PYTHON) -m pre_commit install --install-hooks

install-ci: ## Like install, without git hooks (used by CI)
	$(PYTHON) -m pip install --extra-index-url $(TORCH_CPU_INDEX) -r requirements/dev.txt
	$(PYTHON) -m pip install --no-deps -e .

lock: ## Regenerate requirements/*.txt from pyproject.toml (needs uv)
	$(UV_COMPILE) -o requirements/runtime.txt
	$(UV_COMPILE) --extra dev -o requirements/dev.txt

lint: ## Ruff lint and the report's citation check
	$(PYTHON) -m ruff check .
	$(PYTHON) scripts/check_citations.py docs/report/report.md

citations: ## APA citation check on docs/report/report.md (add the source list locally)
	$(PYTHON) scripts/check_citations.py docs/report/report.md \
		$(if $(wildcard docs/design/assignment.md),--sources docs/design/assignment.md) \
		$(if $(wildcard docs/report/report.docx),--docx docs/report/report.docx)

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

check: lint format-check typecheck test ## Fast local gate (see ci-local for the full CI set)

security: ci-security ## Alias for ci-security (needs network)

# --- CI jobs: .github/workflows/ci.yml runs exactly these targets ---------------------

ci-local: ci-lint ci-typecheck ci-test ci-security ci-infra-lint ci-notebook hygiene ## Every CI job, locally

ci-lint: ## CI lint job: ruff, citations, shellcheck, nbstripout --verify, actionlint
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
	$(PYTHON) scripts/check_citations.py docs/report/report.md
	@files="$$(find scripts -type f -name '*.sh' | sort)"; \
	if [ -n "$$files" ]; then echo "shellcheck" $$files; shellcheck $$files; \
	else echo "no shell scripts under scripts/; skipping shellcheck"; fi
	@nbs="$$(find notebooks -type f -name '*.ipynb' -not -path '*/.ipynb_checkpoints/*')"; \
	if [ -n "$$nbs" ]; then $(PYTHON) -m nbstripout --verify $$nbs; \
	else echo "notebooks/ has no notebooks; skipping nbstripout --verify"; fi
	actionlint

ci-typecheck: ## CI typecheck job: mypy --strict (src/ and scripts/)
	$(PYTHON) -m mypy

ci-test: ## CI test job: no slow/aws markers, coverage gate, JUnit + coverage XML
	mkdir -p $(REPORTS)
	$(PYTHON) -m pytest -m "not slow and not aws" \
		--junitxml=$(REPORTS)/junit.xml --cov-report=xml:$(REPORTS)/coverage.xml

ci-notebook: ## CI notebook job: run every notebook with DRY_RUN=1 (nbmake, no AWS)
	DRY_RUN=1 $(PYTHON) -m pytest --nbmake --nbmake-kernel=python3 \
		--nbmake-timeout=$(NB_CELL_TIMEOUT) -p no:cacheprovider -o addopts="" notebooks

ci-security: ## CI security job: bandit (medium+) on src/, pip-audit on the runtime lock
	$(PYTHON) -m bandit -r src -ll
	mkdir -p $(REPORTS)
	@# The +cpu local label hides torch from PyPI's advisory lookup; audit the base version.
	sed 's/+cpu//' requirements/runtime.txt > $(REPORTS)/runtime-audit.txt
	$(PYTHON) -m pip_audit -r $(REPORTS)/runtime-audit.txt --no-deps --disable-pip \
		--progress-spinner off

ci-infra-lint: ## CI infra-lint job: cfn-lint on infra/**/*.yaml (skips when none exist)
	@tpls="$$(find infra -type f -name '*.yaml' -o -type f -name '*.yml' | sort)"; \
	if [ -n "$$tpls" ]; then cfn-lint $$tpls; \
	else echo "no CloudFormation templates under infra/; skipping cfn-lint"; fi

hygiene: ## Commit hygiene: current branch versus $(HYGIENE_BASE) (override HYGIENE_BASE=...)
	$(PYTHON) scripts/ci/check_commit_hygiene.py --base $(HYGIENE_BASE) --head HEAD

clean: ## Remove caches and build output (keeps .venv and data/)
	$(PYTHON) -c "import pathlib, shutil; \
	[shutil.rmtree(p, ignore_errors=True) for pat in ('build', 'dist', '.pytest_cache', \
	'.mypy_cache', '.ruff_cache', 'htmlcov', '.hypothesis', 'reports', '**/__pycache__', 'src/*.egg-info') \
	for p in pathlib.Path('.').glob(pat) if '.venv' not in p.parts]; \
	[p.unlink() for p in pathlib.Path('.').glob('.coverage*') if p.is_file()]"
