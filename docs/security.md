# Security and repository hygiene

What is scanned, where the scans run, and every finding with its fix or the reason it is
accepted. The last full review was for release 1.0.0, on 2026-12-19.

## Checks

| Check | Tool | Runs in | Fails when |
| --- | --- | --- | --- |
| Static analysis | `bandit -r src scripts -ll` | `make ci-security`, CI `security` | A medium or high finding |
| Known vulnerabilities | `pip-audit` on `requirements/runtime.txt` (Python 3.10, 3.11, 3.12) | `make ci-security`, CI `security` | An advisory against a pinned runtime package that is not listed under [Accepted findings](#accepted-findings) |
| Secrets in history | `gitleaks git --log-opts=--all` | `make ci-secrets`, CI `secrets` | A secret in any commit on any branch or tag |
| Secrets in a commit | gitleaks pre-commit hook | `git commit` | A secret in the staged changes |
| Credentials in a commit | `detect-private-key`, `detect-aws-credentials` hooks | `git commit` | A private key or AWS key |
| Forbidden tracked files | `scripts/ci/check_tracked_files.py` | `make lint`, `make ci-lint`, CI `lint` | git tracks `data/`, `results/`, model binaries, `.env*`, `kaggle.json` or a key file |
| SBOM | CycloneDX (`cyclonedx-py requirements`) | `make sbom`, CD `build` | The lock cannot be read |

The CI job pins gitleaks to a release and checks its SHA-256 before running it. The
pre-commit hook builds the same version from source (pre-commit installs Go if needed).
Locally, `make ci-secrets` needs a `gitleaks` binary on `PATH`, or
`make ci-secrets GITLEAKS=/path/to/gitleaks`.

Every release carries `rl_inventory-<version>-sbom.cdx.json`, a CycloneDX 1.6 SBOM of the
runtime lock with every per-Python-version pin, as a release asset.

## Results of the 1.0.0 review

- **gitleaks 8.30.1** over every commit on every ref (`--log-opts=--all`; it scanned the
  37 commits that change files, about 2.1 MB of diffs): no leaks.
- **bandit 1.9.4** on `src/` and `scripts/`: no findings at any severity after the
  fixes below.
- **pip-audit 2.10.1** on the runtime lock: no advisories on Python 3.12 (run locally) or
  on Python 3.11 (the last CI run that reached pip-audit). On Python 3.10, two packages
  have advisories with no fix that installs there (accepted below); they failed the CI
  `security (py3.10)` job on `main`. On the dev lock: one package (accepted below).
- **Tracked files**: none of the forbidden kinds among the 221 tracked files.

### Fixed

| Finding | Where | Fix |
| --- | --- | --- |
| B701 `jinja2_autoescape_false` (high) | `src/rl_inventory/report/render.py` | `select_autoescape(("html", "htm", "xml"), default=False)`: escaping is on for HTML and XML templates. The report template is Markdown, where HTML escaping would corrupt `&`, `<` and quotes. This finding failed the CI `security` job on `main` after the report was merged |
| B101 `assert_used` | `src/rl_inventory/report/docx.py` | Replaced by an `if` |
| B314, B405 XML parsing (medium, low) | `scripts/check_citations.py` | Marked `# nosec`: it parses only the `.docx` that `report build` wrote on the same machine |
| B404, B603, B607 subprocess (low) | `report/docx.py`, `scripts/ci/*.py`, `scripts/setup_branch_protection.py`, `scripts/reproduce.py` | Marked `# nosec` with the reason: each call passes a fixed argv list (`git`, `gh`, `pandoc` or the project's own CLI), never a shell or user text |

### Accepted findings

The audit leaves out exactly the lock lines in `requirements/audit-exceptions.txt`. A
line matches only while the lock pins that version, so a changed pin is audited again.

| Package | Pin | Advisories | Why it stays |
| --- | --- | --- | --- |
| filelock | 4.1.0, Python 3.10 only | 44 (fixed in 4.2.1 to 4.3.0) | Every fixed release requires Python 3.11 or later. torch depends on filelock to lock its cache files. The advisories are races and permission handling on lock files: they need another local account that can write to the lock's directory, or they affect lock classes (soft and read-write locks) that torch does not use |
| pillow | 12.3.0, Python 3.10 only | 42 (fixed in 13.0.0) | 13.0.0 requires Python 3.11 or later. matplotlib and tensorboard use pillow to write PNGs. The advisories are in decoders for crafted input files (TIFF, GIF, PDF, EPS, BMP and others); the project opens only PNGs it wrote itself |
| virtualenv (dev lock) | 21.14.5 | 13 (fixed in 21.14.7 to 21.14.10) | Every fixed release requires `packaging>=26.3`, and `sagemaker<3` requires `packaging<25`. virtualenv is used only by pre-commit to build hook environments, on a developer's machine. CI audits the runtime lock only |

**Removing the exceptions.** Python 3.10 reached end of life in October 2026. It stays
supported because the SageMaker notebook's `conda_pytorch` kernel runs Python 3.10
(`docs/aws.md`, Notebook). Dropping Python 3.10 (`requires-python = ">=3.11"`, the CI
matrices and `make lock`) removes the filelock and pillow exceptions. Moving to
`sagemaker>=3` (ADR-041) removes the virtualenv one.

## Data and credentials

- **Never committed:** the M5 data (`data/`), run outputs (`results/`, except
  `.gitkeep`), model binaries (`.zip`, `.pt`, `.pkl`, `.tar.gz` and others), `.env.aws`,
  `kaggle.json` and Kaggle's `access_token`. `.gitignore` keeps them out of `git add`;
  the tracked-file guard catches a forced add.
- **AWS:** CI never holds AWS credentials (`docs/ci-cd.md`, "Why CI is AWS-free"). The
  manual training workflow uses GitHub OIDC and a short-lived role. Locally, credentials
  stay in the AWS CLI profile; `.env.aws` holds only resource names and ARNs.
- **Kaggle:** the API token stays in `~/.kaggle/`, outside the repository.

## Reporting a problem

Open a private security advisory on the repository (Security > Advisories > Report a
vulnerability) rather than a public issue.
