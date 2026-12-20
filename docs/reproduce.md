# Reproducing the results

Two parts. Part 1 runs on a laptop, without AWS, on the small smoke configuration and
checks that every step of the pipeline works. Part 2 adds the SageMaker steps and the
sample-mode runs behind the numbers in [docs/report/report.md](report/report.md).

Runtimes marked *measured* come from the runs behind release 1.0.0 (a Windows workstation,
32 logical CPUs, for the local steps; `ml.c5.xlarge` spot and `ml.m5.large` for AWS). Others are
the estimates in [docs/aws.md](aws.md).

## Before you start

- Python 3.10 to 3.12, GNU make and the activated `.venv` with `make install`
  ([README](../README.md#quickstart)).
- A Kaggle API token in `~/.kaggle/`, with the M5 competition rules accepted
  ([docs/data.md](data.md)). `data download` skips files that already match
  `data/raw/MANIFEST.json`.
- For part 2: an AWS account with quota for `ml.c5.xlarge` spot training, and the AWS
  CLI profile you will pass as `--profile` ([docs/aws.md](aws.md)).

## Part 1: local, no AWS

```bash
make reproduce-local --dry-run    # list the 12 steps and their full commands
make reproduce-local              # run them, stopping at the first failure
```

`make reproduce-local` runs `scripts/reproduce.py` with `configs/smoke.yaml` (9 items at
10 stores, a 28-day holdout, a 38,400-timestep training run). Every output goes under
`results/reproduce/` through `--set` overrides, so a reproduction never touches
`data/processed/`, the real results or the tracked `configs/calibrated.yaml`. Choose
another config or folder with `make reproduce-local REPRO_CONFIG=... REPRO_DIR=...`;
resume at a step with `python scripts/reproduce.py --from-step "baselines tune"`.

| # | Step | Command (plus the shared `--config` and `--set` arguments) | Measured |
| --- | --- | --- | --- |
| 1 | Download | `rl-inventory data download` | 4 s (files present) |
| 2 | Prepare | `rl-inventory data prepare` | 39 s |
| 3 | Validate | `rl-inventory data validate` | 14 s |
| 4 | Sample | `rl-inventory data sample` | 12 s |
| 5 | De-censor | `rl-inventory decensor` | 5 s |
| 6 | Demand model | `rl-inventory demand fit` | 6 s |
| 7 | Gate A | `rl-inventory demand gate-a` (exits 3 if it fails) | 4 s |
| 8 | Order cost K | `rl-inventory baselines calibrate-k` | 8 s |
| 9 | Baselines | `rl-inventory baselines tune` | 32 s |
| 10 | Train | `rl-inventory train` | 9 s |
| 11 | Evaluate | `rl-inventory evaluate --model results/reproduce/training/smoke/model --run-id smoke --stress` | 110 s |
| 12 | Report | `rl-inventory report build` with `report.aws_inputs=false` | 4 s |

About 4 minutes in all. A first download of the M5 files adds a few minutes, depending
on the connection.

- **Smoke Gate A.** The smoke config does not gate the SNAP uplift: over 28 days and 9
  items the uplift is noise. The weekly MAPE and KS checks still apply
  (`configs/smoke.yaml`).
- **The local report** is `results/reproduce/report/report.md`. It leaves out the
  SageMaker job, CloudWatch, endpoint and round 2 parts, says so at the top, and takes
  every number from the smoke run. Smoke numbers are not the release results.

## Part 2: the full results, with SageMaker

The sample-mode steps run locally with the default config (`configs/base.yaml`: 180
items at 10 stores, the holdout year 2015-05-24 to 2016-05-22). Training, monitoring,
serving and the sweep run on SageMaker. Commands are from [docs/aws.md](aws.md).

### 1. Data, demand model and baselines (local, sample mode)

```bash
rl-inventory data download
rl-inventory data prepare
rl-inventory data validate
rl-inventory data sample
rl-inventory decensor
rl-inventory demand fit
rl-inventory demand gate-a
rl-inventory baselines calibrate-k
rl-inventory baselines tune
```

Not timed for the release run. `baselines tune` is the slow step: it ran out of memory
with one worker per CPU, so run it with fewer workers
(`--set baselines.tuning.n_jobs=<n>`); the cache key leaves the worker count out.

### 2. AWS stack

```bash
scripts/provision.sh --profile <p> --budget-email you@example.com   # writes .env.aws
scripts/aws_status.sh --profile <p>
```

Stack creation takes a few minutes. The notebook instance stops itself after 60 idle
minutes.

### 3. Training on SageMaker

```bash
rl-inventory aws train --config configs/smoke.yaml --dry-run   # the plan, no AWS calls
rl-inventory aws train --config configs/smoke.yaml             # smoke job
rl-inventory aws train --config configs/ppo.yaml --no-wait     # full job, 20M timesteps
rl-inventory aws monitor --job <job>                           # status, CloudWatch metrics
rl-inventory aws fetch --job <job>                             # results/training/<job>/
rl-inventory plot-training results/training/<job>
```

| Job | Measured or estimated |
| --- | --- |
| Smoke job | About 5 to 10 minutes from start to end (estimate, docs/aws.md) |
| Full job `rl-inventory-ppo-20261219-224211` | Measured: 1,631 s training, 556 s billed (spot), 20,152,320 timesteps |

Run `aws monitor` again after the job completes, so `cloudwatch_metrics.csv` and the
CloudWatch figure cover the whole run; the report reads both.

### 4. Holdout evaluation (local)

```bash
rl-inventory evaluate --config configs/ppo.yaml \
    --model results/training/<job>/model --run-id <job> --stress
```

Not timed for the release run. It runs 7 policies in 10 replications for the base case,
the floor grid and 23 stress scenarios.

### 5. Endpoint

```bash
rl-inventory aws deploy-eval --job <job> --config configs/ppo.yaml --samples 200
```

Measured: the endpoint lived 476.5 s (about 8 minutes) on one `ml.m5.large`, and the
command deleted the endpoint, its config and the model. `scripts/aws_status.sh` should
show no endpoint afterwards.

### 6. Tuning round 2 (optional)

```bash
rl-inventory aws sweep --dir configs/experiments/round2-short
rl-inventory experiments compare --dir configs/experiments/round2-short \
    --reference-job <control job> --fetch
```

Measured: 6 spot jobs at once, 3,524 s of training and 1,329 s billed in total; the
longest trained for about 10 minutes. The planned 15-job sweep in
`configs/experiments/round2/` was not run.

### 7. Report

```bash
rl-inventory report build --config configs/report.yaml --docx
make citations
```

Set `report.run_id` in `configs/report.yaml` to your job. The build fails if any input,
number or figure is missing, and names the command that writes it
([docs/report/README.md](report/README.md)).

### 8. Teardown

Follow the [final teardown checklist](aws.md#final-teardown-checklist):
`scripts/deprovision.sh --profile <p> --region <r>`, then `scripts/aws_status.sh`, then
the Billing console.

## What will differ

- **Seeds.** Every step takes its seed from `config.seed`, so reruns with the same
  library versions should match closely. Training is not guaranteed to be bit-for-bit
  identical: PyTorch CPU results can change with the machine and thread count, and a
  spot job resumed from a checkpoint follows a different path.
- **Data.** The M5 files are checked against `data/raw/MANIFEST.json`; a changed
  download fails the check.
- **AWS images.** Training uses `pytorch:2.15.0-cpu-amzn2023-sagemaker`; the serving
  image installs a newer torch at start-up (docs/aws.md, Serving image).
