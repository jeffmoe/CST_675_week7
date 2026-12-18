# Contributing

## Workflow

1. Start from an up-to-date `main`: `git switch main && git pull --ff-only`.
2. Create a branch with one of these prefixes:

   | Prefix | Use for |
   | --- | --- |
   | `feat/` | New behaviour (simulator, policies, training, ...) |
   | `fix/` | Bug fixes |
   | `chore/` | Tooling, dependencies, repo housekeeping |
   | `ci/` | CI configuration |
   | `docs/` | Documentation only |
   | `infra/` | CloudFormation and other AWS infrastructure |
   | `exp/` | Experiments and sensitivity runs |

3. Run `make check` (and `make test-slow` if you touched anything they cover) before
   pushing. `make ci-local` runs everything CI runs, and `make hygiene` scans your
   branch's commits.
4. Open a pull request against `main` using the template. **Nothing is pushed directly
   to `main`.** The `ci-pass` check must be green before merging (see
   [docs/ci-cd.md](docs/ci-cd.md)).
5. Pull requests are **squash-merged**. The squash commit message must follow
   Conventional Commits.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>(<optional scope>): <imperative summary, at most 72 characters>

<optional body: what and why>
```

Types: `feat`, `fix`, `chore`, `ci`, `docs`, `refactor`, `test`, `perf`, `build`,
`revert`. Breaking changes use `!` after the type or a `BREAKING CHANGE:` footer.

## No AI attribution

Commits and pull requests carry **no AI attribution**: no `Co-authored-by` trailers,
no "Generated with" or "Created with/by" lines naming an AI tool, and no tool or
assistant names. The `reject-ai-trailers` commit-msg hook
(`scripts/hooks/reject_ai_trailers.py`) enforces this for commit messages. `make install`
installs it. The same rule applies by hand to PR titles and descriptions.

## Code standards

- Type hints everywhere; `mypy --strict` must pass on `src/`.
- Google-style docstrings on public modules, classes and functions.
- Use `logging` in library code, never `print`.
- Pass seeds explicitly; no hidden global randomness.
- Prefer small, pure functions; keep I/O at the edges.
- Every modelling value comes from `configs/*.yaml`, never a literal in a module.
- Coverage on `src/rl_inventory` must stay at or above 85%.

## Changelog

Add a line under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for every
user-visible change.
