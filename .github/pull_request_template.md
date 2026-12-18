## Summary

<!-- What changes and why, in a few sentences. -->

## Plan section implemented

<!-- Section(s) of docs/design/plan.md this PR implements, e.g. "2.4 Allocation and supplier smoothing". Write "n/a (tooling)" if none. -->

## Test evidence

<!-- Paste the tail of `make check` (coverage line included) and any extra runs, e.g. `make test-slow` or RUN_AWS_TESTS=1. -->

```text

```

## AWS cost impact

<!-- New or changed billable resources (instance types, endpoints, storage), expected cost per run, and how they are torn down. Write "None" if nothing touches AWS. -->

## Checklist

- [ ] Branch uses a valid prefix (`feat/`, `fix/`, `chore/`, `ci/`, `docs/`, `infra/`, `exp/`)
- [ ] PR title follows Conventional Commits
- [ ] `make check` passes locally
- [ ] New modelling values live in `configs/*.yaml`, not in code
- [ ] Tests added or updated; coverage at or above 85%
- [ ] `CHANGELOG.md` updated under `[Unreleased]`
- [ ] Any AWS resources created are torn down (`scripts/deprovision.sh`) or listed above
- [ ] No secrets, credentials, `kaggle.json` or data files committed
