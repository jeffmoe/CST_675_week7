# CI/CD

Two GitHub Actions workflows live in `.github/workflows/`:

- `ci.yml` checks every pull request into `main`, every push to `main`, and manual runs
  (`workflow_dispatch`).
- `cd.yml` builds the package on every push to `main`, and publishes a GitHub Release
  for every `vX.Y.Z` tag.

Each CI job runs one Makefile target, so `make ci-local` runs the same commands on your
machine.

## CI jobs

| Job | Make target | What it checks | Fails when |
| --- | --- | --- | --- |
| `lint` | `ci-lint` | `ruff check`, `ruff format --check`, the report's citation check (`scripts/check_citations.py`), relative doc links (`scripts/ci/check_doc_links.py`), the tracked-file guard (`scripts/ci/check_tracked_files.py`), `shellcheck` on `scripts/**/*.sh`, `nbstripout --verify` on `notebooks/**/*.ipynb`, `actionlint` on the workflows | Any lint or format error; a citation problem; a broken relative link or anchor; a tracked data, results, model or credential file; a notebook with outputs; a workflow error |
| `typecheck` | `ci-typecheck` | `mypy --strict` on `src/` and `scripts/` | Any type error |
| `test (py3.10)`, `test (py3.11)` | `ci-test` | pytest without the `slow` and `aws` markers, coverage gate from `pyproject.toml` (85%). Uploads `coverage.xml` and `junit.xml` as the `test-reports-py*` artifacts | A test fails or coverage drops below 85% |
| `security (py3.10/3.11/3.12)` | `ci-security` | `bandit -r src scripts -ll` (medium severity and up), `pip-audit` on `requirements/runtime.txt` without the accepted lines in `requirements/audit-exceptions.txt` | A medium or high bandit finding, or a known vulnerability in a pinned runtime package that is not accepted in `docs/security.md` |
| `secrets` | `ci-secrets` | `gitleaks git --log-opts=--all` over a full-history checkout, with a pinned gitleaks release whose SHA-256 is checked | A secret in any commit on any branch or tag |
| `infra-lint` | `ci-infra-lint` | `cfn-lint` on `infra/**/*.yaml` and `*.yml` (now `infra/stack.yaml`, see `docs/aws.md`) | A template error. Skips cleanly when `infra/` has no templates |
| `notebook` | `ci-notebook` | `notebooks/*.ipynb` executed with nbmake and `DRY_RUN=1` on Python 3.10 (synthetic data, no AWS; up to `NB_CELL_TIMEOUT` = 600 s a cell, 20 min in all; see `docs/aws.md`, *Notebook*) | A cell that raises or runs too long |
| `commit-hygiene` | `hygiene` | Every commit in the PR (`base..head`, full history checkout), plus the PR title and body | Any `Co-authored-by` trailer, a "Generated with" or "Created with/by" line naming an AI tool, or the robot emoji |
| `ci-pass` | none | The gate, described below | Any job above failed, was cancelled, or was skipped when it should have run |

Notes:

- **Security runs on three Python versions.** The universal lock pins different
  versions for Python 3.10, 3.11 and 3.12, and pip-audit only reads the lines whose
  markers match the running interpreter. Running it on all three covers every pin.
  The `+cpu` local label is removed from the torch pin before auditing, because PyPI's
  advisory lookup does not recognise local versions.
- **Commit hygiene uses the commit-msg hook's patterns.** Both
  `scripts/hooks/reject_ai_trailers.py` and `scripts/ci/check_commit_hygiene.py` share
  one set of rules. The CI check also reads `#` lines, because in a PR body they are
  Markdown headings, not git comments. It re-runs when the PR title or body is edited.
  PR text reaches the script only through environment variables, never through the
  shell command line.
- **Hardening.** Every job has `timeout-minutes`. The workflow token is read-only
  (`permissions: contents: read`). Checkouts do not keep credentials. Every
  third-party action is pinned to a full commit SHA, with its version in a trailing
  comment. Pip downloads are cached, keyed on `requirements/*.txt`. A new push to a PR
  cancels that PR's older run; runs on `main` are never cancelled.
- **Accepted audit findings.** `requirements/audit-exceptions.txt` lists exact lock lines
  that pip-audit skips, each explained in `docs/security.md`. A line matches only while
  the lock pins that version, so a new pin is audited again.
- **Pinned tool versions.** Light jobs install only their tools, with
  `pip install -c requirements/dev.txt <tool>`, so the versions match the dev lock.
  `typecheck` and `test` install the full lock with `make install-ci`.

## The `ci-pass` gate

`ci-pass` depends on every other job and always runs (`if: always()`). It reads each
job's result:

- `success` passes.
- `skipped` passes only for jobs listed in `PR_ONLY_JOBS` (now just `commit-hygiene`),
  and only on events other than `pull_request`. Anywhere else, a skip is treated as an
  error.
- `failure` or `cancelled` fails the gate.

Branch protection requires only `ci-pass`. Adding a job, renaming one, or changing a
matrix (for example adding Python 3.12 to `test`) never needs a branch-protection
change. Add the job to `ci-pass`'s `needs:` list and it is enforced.

## Protecting `main`

`scripts/setup_branch_protection.py` configures the repository through the `gh` CLI.
It needs `gh auth login` as a repository admin. Always preview first:

```bash
python scripts/setup_branch_protection.py --dry-run               # prints every payload, calls nothing
python scripts/setup_branch_protection.py                         # repo from `gh repo view`
python scripts/setup_branch_protection.py --repo owner/name --approvals 1 --no-enforce-admins
```

On `main` it applies these rules:

- A pull request is required to merge.
- `--approvals` approving reviews are required (default 0), and stale approvals are
  dismissed when new commits are pushed.
- Code-owner review is required when `--approvals` is 1 or more. Replace the
  placeholder owner in `.github/CODEOWNERS` first; the script warns if you haven't.
- `ci-pass` must pass on a branch that is up to date with `main`. Only GitHub Actions
  can satisfy the check (app id 15368).
- Review conversations must be resolved, and history must be linear.
- Force pushes and branch deletion are blocked.
- Admins are bound by the rules by default (`--no-enforce-admins` lets them bypass).

It also sets the repository's merge options: squash merge only, squash commit titled
with the PR title, head branches deleted on merge, and auto-merge allowed.

The script prefers a **repository ruleset** named `protect-main`, and updates it in
place on re-runs. If GitHub answers 403 or 404 (rulesets are unavailable, for example
on a private repository on the Free plan), it falls back to **classic branch
protection**. It prints which method it used. Other errors stop the script without a
fallback.

## Cutting a release

1. On a branch, move the `## [Unreleased]` entries in `CHANGELOG.md` under a new
   heading, `## [X.Y.Z] - YYYY-MM-DD`. Bump `version` in `pyproject.toml` to `X.Y.Z`,
   then merge the PR.
2. Tag the merge commit on `main` and push the tag:

   ```bash
   git switch main && git pull --ff-only
   git tag -a vX.Y.Z -m "vX.Y.Z"
   git push origin vX.Y.Z
   ```

3. `cd.yml` then builds the sdist and wheel and runs `twine check --strict`. It fails
   if the tag doesn't match the `pyproject.toml` version. It also writes a CycloneDX
   SBOM of `requirements/runtime.txt` (`make sbom`), `rl_inventory-X.Y.Z-sbom.cdx.json`.
   Next it creates the GitHub Release with the sdist, the wheel and the SBOM attached,
   using the `## [X.Y.Z]` section of `CHANGELOG.md` as the notes
   (`scripts/ci/changelog_section.py`). A missing or empty section fails the release.
   Only this release job has `contents: write`.

Nothing is published to PyPI.

## Why CI is AWS-free

- **Cost and safety.** A CI run must never be able to start a training job or leave an
  endpoint billing. Pull requests, including ones from forks, run untrusted code, and
  that code must never reach cloud credentials.
- **Determinism.** Tests that need AWS behaviour use [moto](https://docs.getmoto.org/)
  to mock S3, IAM, SageMaker and CloudFormation in memory. That makes them fast and
  repeatable, and they work offline.
- **Enforcement.** The workflow sets dummy credentials (`AWS_ACCESS_KEY_ID=testing`,
  and so on), turns off the instance-metadata lookup, and sets `RUN_AWS_TESTS=0`. Tests
  marked `aws` are therefore skipped, and an accidental real call fails to
  authenticate instead of reaching an account. No AWS secrets are stored in the
  repository.
- **Real AWS work stays manual and separate.** The manual workflow
  `train-sagemaker.yml` (`workflow_dispatch` only) starts a SageMaker training job. It
  runs in the `aws-training` environment, which can require your approval, and
  authenticates through GitHub OIDC to a short-lived IAM role, not stored keys. It does
  nothing until that role and the bucket variables are configured (`docs/aws.md`,
  "Training from GitHub"). Tear down afterwards with `scripts/deprovision.sh`.

## Running CI locally

```bash
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
make ci-local                      # lint, typecheck, test, security, secrets, infra-lint, notebook, hygiene
make hygiene HYGIENE_BASE=origin/main
```

`shellcheck` and `actionlint` come from the `shellcheck-py` and `actionlint-py` dev
dependencies, so no system packages are needed. `ci-security` needs network access for
pip-audit. `ci-secrets` needs a `gitleaks` binary on `PATH` (or `GITLEAKS=/path/to/it`);
the pre-commit hook builds its own copy.
