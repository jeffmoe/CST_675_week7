# AWS: minimal footprint, provisioning and teardown

The course brief (`docs/design/assignment.md`) asks for a SageMaker notebook, a
SageMaker training job, CloudWatch logs of the training and an inference endpoint. This
page describes the smallest set of AWS resources that covers those steps, how to create
them, and how to remove every billable part afterwards.

Nothing in this repository calls AWS on its own. CI and the test suite use moto
(in-memory AWS) only. You run the three scripts below yourself, with your own
credentials.

> **Cost.** A notebook instance bills by the hour while it is `InService`, and an
> endpoint bills every hour it exists, even when idle. Training jobs bill while they
> run. Run `scripts/deprovision.sh` at the end of every session and check
> `scripts/aws_status.sh`. Prices vary by region and change over time; see the
> [SageMaker pricing page](https://aws.amazon.com/sagemaker/pricing/). No price is
> hardcoded here.

## Architecture

```mermaid
flowchart LR
    dev["You (AWS profile)"] -->|scripts/provision.sh<br/>scripts/deprovision.sh| cfn["CloudFormation stack<br/>rl-inventory"]
    gh["GitHub Actions<br/>environment aws-training"] -. "OIDC (optional)" .-> oidc["IAM role<br/>rl-inventory-github-training"]
    cfn --> bucket[("S3 bucket<br/>rl-inventory-ACCOUNT-REGION<br/>code/ data/ output/ checkpoints/")]
    cfn --> role["IAM role<br/>rl-inventory-sagemaker-execution"]
    cfn --> nb["Notebook instance<br/>rl-inventory-notebook<br/>(idle auto-stop)"]
    cfn -.-> budget["Monthly budget<br/>(optional)"]
    nb -->|assumes| role
    nb -->|"estimator.fit()"| job["Training job<br/>rl-inventory-*<br/>(spot)"]
    oidc -->|"start job, pass role"| job
    job -->|assumes| role
    job <-->|read data, write model and checkpoints| bucket
    job -->|logs and metrics| cw["CloudWatch<br/>/aws/sagemaker/*"]
    nb -->|"estimator.deploy()"| ep["Endpoint<br/>rl-inventory-*<br/>(delete after use)"]
    ep -->|assumes| role
    ep -->|reads model.tar.gz| bucket
```

### Minimum resources

| Resource | Name | Why it exists | Bills |
| --- | --- | --- | --- |
| CloudFormation stack | `rl-inventory` | Creates and deletes everything below as one unit | No |
| S3 bucket | `rl-inventory-<account>-<region>` | Training data (`data/`), code (`code/`), model output (`output/`), spot checkpoints (`checkpoints/`, expire after 14 days) | Storage |
| IAM role | `rl-inventory-sagemaker-execution` | Assumed by the notebook, training jobs and endpoints | No |
| Notebook instance + lifecycle config | `rl-inventory-notebook`, `rl-inventory-autostop` | Brief Step 1. `ml.t3.medium` is enough: the heavy work runs in training jobs. Stops itself after 60 idle minutes | Per hour while running; a small volume while stopped |
| Training jobs | `rl-inventory-*` | Brief Step 2. Created by the SDK, not by the stack. Use spot capacity | Per second while running |
| Endpoint, endpoint config, model | `rl-inventory-*` | Brief Step 3. Created by `deploy()`, not by the stack. Delete straight after evaluating | Per hour while the endpoint exists |
| CloudWatch log groups | `/aws/sagemaker/TrainingJobs`, `/aws/sagemaker/Endpoints/<name>` | Brief Step 2 monitoring. Created by SageMaker. Provisioning sets 14-day retention once they exist | Ingestion and storage |
| GitHub OIDC provider and role (optional) | `rl-inventory-github-training` | Lets a manual GitHub workflow start a training job without stored keys | No |
| Budget (optional) | `rl-inventory-monthly` | Emails at 80% of the monthly limit (actual) and 100% (forecast) | No (budgets without actions are free) |

Not used on purpose: VPC, NAT gateway, ECR repositories of our own (training uses the
AWS-managed PyTorch images), KMS keys (SSE-S3 is enough), SageMaker Studio domains, and
hyperparameter tuning jobs.

## Least privilege

The execution role has no AWS managed policy (no `AmazonSageMakerFullAccess`). Its
inline policies allow only:

| Statement | Actions | Resources |
| --- | --- | --- |
| Project bucket | `s3:ListBucket`, `GetBucketLocation`, `ListBucketMultipartUploads`; `GetObject`, `PutObject`, `DeleteObject`, `AbortMultipartUpload`, `ListMultipartUploadParts` | This bucket and its objects |
| Logs | `logs:CreateLogGroup`, `CreateLogStream`, `PutLogEvents`, `DescribeLogStreams`, `GetLogEvents` | `log-group:/aws/sagemaker/*` and its streams |
| Metrics | `cloudwatch:PutMetricData` | `*`, with condition `cloudwatch:namespace` like `/aws/sagemaker/*` |
| Image pull | `ecr:GetAuthorizationToken` | `*` |
| | `ecr:BatchGetImage`, `GetDownloadUrlForLayer`, `BatchCheckLayerAvailability` | Repositories of `763104351884`, the AWS Deep Learning Containers account, in this region |
| SageMaker | Create, describe, stop and delete training jobs; create, describe and delete models, endpoint configs and endpoints; `InvokeEndpoint`; `AddTags`, `ListTags` | ARNs whose names start with `rl-inventory` |
| Notebook reads | `sagemaker:ListEndpoints` (the notebook's clean-up check); `cloudformation:DescribeStacks` (the bucket and role from the stack outputs) | `*` for the list action; this stack only |
| Own notebook | `DescribeNotebookInstance` (the SDK's `get_execution_role()`), `StopNotebookInstance` (the idle auto-stop) | `notebook-instance/rl-inventory-notebook` |
| Pass role | `iam:PassRole` with `iam:PassedToService = sagemaker.amazonaws.com` | This role only |

Only three statements use `Resource: "*"`, and only because AWS offers no
resource-level permission for these actions:

- `cloudwatch:PutMetricData`, narrowed by the namespace condition;
- `ecr:GetAuthorizationToken`, which only returns a registry login token. The image
  pulls themselves are limited to the AWS-managed images;
- `sagemaker:ListEndpoints`, which returns endpoint names and states and nothing else.

`tests/unit/test_aws_template.py` fails if any statement uses a wildcard action, or
uses `Resource: "*"` for any other action. The trust policy also requires
`aws:SourceAccount` to be this account.

The optional GitHub role can be assumed only by tokens whose `sub` is
`repo:<owner>/<repo>:environment:aws-training` and whose audience is
`sts.amazonaws.com`. It can do only these things:

- upload to `code/` in the bucket;
- create, describe and tag `rl-inventory*` training jobs;
- pass the execution role to SageMaker.

If the account already has a GitHub OIDC provider, pass its ARN with
`--oidc-provider-arn`, because an account can hold only one provider per URL.

### What this means for the SDK

The role is narrow, so SageMaker SDK code must stay inside it:
- every job, model and endpoint name starts with `rl-inventory`;
- code, data, outputs and checkpoints go to the project bucket, not to the SDK's
  default `sagemaker-<region>-<account>` bucket;
- every resource carries the `project` tag.

`rl_inventory.aws.training_job` builds the estimator that way (see [Training](#training)).
For an endpoint, keep the same rules:

```python
predictor = estimator.deploy(1, "ml.m5.large", endpoint_name="rl-inventory-policy")
# ... evaluate ...
predictor.delete_endpoint()  # also deletes the endpoint config
```

`BUCKET` and `ROLE_ARN` are in `.env.aws` after provisioning.

## Provisioning

You need an AWS profile allowed to create IAM roles, S3 buckets, SageMaker resources and
CloudFormation stacks, and the dev environment (`make install`; provisioning runs
cfn-lint from it).

```bash
scripts/provision.sh --profile dev                              # bucket, role, notebook
scripts/provision.sh --profile dev --budget-email you@example.com --budget-limit 25
scripts/provision.sh --profile dev --no-notebook --oidc --github-repo owner/repo
```

| Option | Default | Effect |
| --- | --- | --- |
| `--profile` | default credential chain | AWS profile |
| `--region` | `us-east-1` | Region of every resource |
| `--project` | `rl-inventory` | Name prefix and `project` tag value |
| `--notebook` / `--no-notebook` | notebook on | Create the notebook instance |
| `--notebook-type`, `--idle-minutes` | `ml.t3.medium`, 60 | Notebook size and idle auto-stop |
| `--budget-email`, `--budget-limit` | none, 25 | Monthly budget with email alerts (whole account) |
| `--oidc`, `--github-repo`, `--oidc-provider-arn` | off | GitHub OIDC role (repository required) |

The script runs these steps:

1. It checks the caller with STS, and warns about the root user.
2. It runs cfn-lint on `infra/stack.yaml` and stops on any finding.
3. It creates or updates the stack (`CAPABILITY_NAMED_IAM`, tag `project=<name>`) and
   waits. A stack left in `ROLLBACK_COMPLETE` by a failed first create holds nothing,
   so it is deleted and created again. A stack in progress or in a failed state stops
   the script.
4. It writes the outputs to `.env.aws`, which is gitignored:
   - `RL_BUCKET`, `RL_EXECUTION_ROLE_ARN`, `RL_NOTEBOOK`, `RL_OIDC_ROLE_ARN`;
   - `AWS_PROFILE`, `AWS_REGION`, `RL_PROJECT`, `RL_STACK`.

   Load it with `set -a; . ./.env.aws; set +a`.
5. It sets 14-day retention on `/aws/sagemaker/TrainingJobs` and the project's
   `/aws/sagemaker/Endpoints/<name>` groups. SageMaker creates these groups on first
   use, so run provision again after the first job to apply the retention.

The notebook starts in `InService` and bills from then on. Its lifecycle config installs
a small service that checks the local Jupyter server every 5 minutes. When no kernel
has been busy or active for `--idle-minutes` (or, with no kernels, since the server
started), it stops the instance. An open browser tab does not count as activity. Root
access is disabled. The lifecycle script still runs as root, so the user cannot remove
the auto-stop.

## Teardown

```bash
scripts/deprovision.sh --profile dev --dry-run      # list only
scripts/deprovision.sh --profile dev                # asks, then removes everything
scripts/deprovision.sh --profile dev --yes --delete-logs
scripts/deprovision.sh --profile dev --keep-data    # remove compute, keep bucket and stack
```

`rl-inventory teardown` takes the same options. The script lists what it found,
asks for `yes` (unless `--yes`; without a terminal it refuses), then works in this
order:

1. Stop in-progress training and tuning jobs named `rl-inventory*`, or tagged
   `project=rl-inventory`.
2. Delete endpoints (waiting for each), then endpoint configs, then models, by prefix or
   tag.
3. Stop notebook instances and wait until they have stopped.
4. Empty the bucket: every object version, delete marker and unfinished multipart
   upload.
5. Delete the stack and wait. This removes the bucket, the roles, the notebook and the
   lifecycle config. A notebook or bucket that no stack owns is deleted directly.
6. With `--delete-logs`, delete the project's streams in `/aws/sagemaker/TrainingJobs`
   and `/aws/sagemaker/NotebookInstances`, and the `/aws/sagemaker/Endpoints/rl-inventory*`
   log groups.
7. Verify with direct SageMaker and S3 calls and the Resource Groups Tagging API. It
   prints whatever is still there, and exits 1 if anything billable remains: a running
   job, an endpoint, a notebook, or (without `--keep-data`) the bucket or the stack.

`--keep-data` skips steps 4 and 5. The bucket, the roles and the stopped notebook stay,
and only their storage bills. A failed step is logged and the remaining steps still run,
so one denied call does not leave an endpoint up. The exit code is then 1. Running the
script twice is safe: the second run reports `nothing to do`.

The tagging API can keep listing a deleted resource for a few minutes. Its hits are
printed as warnings but do not change the exit code; the direct calls decide it.

## Status

```bash
scripts/aws_status.sh --profile dev
```

This shows:
- the stack status and the notebook's state;
- live endpoints (as warnings) and running training and tuning jobs;
- the bucket's object count and size;
- the pricing link and a reminder to deprovision.

It changes nothing.

## Training

### Estimator choice

The brief suggests SageMaker's built-in RL support (`sagemaker.rl.RLEstimator`). That
support is frozen:
- its newest images are Ray 1.6.0 with PyTorch 1.8.1, and Coach 1.0.0;
- the [container repository](https://github.com/aws/sagemaker-rl-container) has taken no
  changes since April 2024;
- the [RL guide](https://docs.aws.amazon.com/sagemaker/latest/dg/reinforcement-learning.html)
  lists no current versions.

Training therefore uses the AWS-managed **PyTorch** estimator in script mode, with
Stable-Baselines3 installed from a `requirements.txt` and no custom container.

The pinned v2 SDK knows PyTorch images only up to 2.8.0, which is out of patch support.
So the job names the current
[Amazon Linux 2023 CPU image](https://aws.github.io/deep-learning-containers/reference/available_images/)
directly: `pytorch:2.15.0-cpu-amzn2023-sagemaker` (Python 3.12, supported until
2027-12-07 per the
[support policy](https://aws.github.io/deep-learning-containers/reference/support_policy/)).
The full record is ADR-041 in `docs/design/decisions.md`.

### What `rl-inventory aws train` does

1. It reads `RL_BUCKET`, `RL_EXECUTION_ROLE_ARN`, `AWS_REGION` and `AWS_PROFILE` from
   `.env.aws`. It stops with a message if the file is missing.
2. It uploads the training channel to `s3://<bucket>/data/<dataset_version>/`:
   - `demand_paths.parquet`;
   - `calibrated.yaml` (K);
   - `sample/items.parquet`;
   - `MANIFEST.json` with each file's SHA-256.

   The version defaults to `<sample mode>-<12 hex digits of the content hash>`. A file
   whose hash is already stored on its S3 object is skipped, so a second launch
   uploads nothing.
3. It builds the code bundle (`source_dir`) in a temporary folder, with only these
   files:
   - `train.py`, a small shim that puts `src/` on the path and runs
     `rl_inventory.training.train`;
   - `src/rl_inventory`;
   - `configs/*.yaml`, without `calibrated.yaml`, which comes with the data;
   - `requirements.txt`.

   Data, results, tests and notebooks never go in.
4. It starts a `PyTorch` estimator with these settings:

   | Setting | Value |
   | --- | --- |
   | `entry_point` | `train.py` |
   | `instance_type`, `instance_count` | `ml.c5.xlarge`, 1 (change with `--instance-type`) |
   | Spot | `use_spot_instances=True`; `max_run` and `max_wait` from `sagemaker:` in the config: 8 h and 12 h, or 30 min and 1 h for smoke |
   | `checkpoint_s3_uri` | `s3://<bucket>/checkpoints/<job>` (expires after 14 days) |
   | `output_path` | `s3://<bucket>/output` |
   | `code_location` | `s3://<bucket>/code` |
   | `base_job_name` | `rl-inventory-ppo`; the job is `rl-inventory-ppo-YYYYmmdd-HHMMSS` |
   | Tags | `project=rl-inventory` |
   | Hyperparameters | `config` plus the brief's knobs (`learning_rate`, `gamma`, `total_timesteps`, ...) from the resolved config, as strings |
   | `metric_definitions` | The `METRIC`/`EVAL` regexes from `rl_inventory.training.callbacks` |

   It then calls `estimator.fit({"training": s3_uri}, wait=..., logs=...)`, as the
   brief describes.

A spot interruption resumes from the newest complete checkpoint (`docs/training.md`).

### Commands

Smoke job first. It checks the whole path for a few minutes of billing:

```bash
rl-inventory aws train --config configs/smoke.yaml --dry-run   # no AWS calls: prints the plan
rl-inventory aws train --config configs/smoke.yaml             # uploads, starts, streams logs
rl-inventory aws monitor --job <job-name>
rl-inventory aws fetch --job <job-name>                        # results/training/<job>/
scripts/deprovision.sh --keep-data                             # between sessions
```

Then the full job, started without waiting:

```bash
rl-inventory aws train --config configs/ppo.yaml --no-wait
rl-inventory aws monitor --job <job-name>      # repeat while it runs
rl-inventory aws fetch --job <job-name>
rl-inventory plot-training results/training/<job-name>
```

`fetch` also writes `results/training/<job>/job_summary.json`: status, instance type,
spot or on-demand, training and billable seconds and the spot saving, as `monitor`
prints them. The report build reads it for the cost figures.

Hyperparameters work as for local training:
- `--set ent_coef=0.005` or `--set training.ppo.ent_coef=0.005`;
- `--set gamma=0.95` for the brief's discount.

`--set sagemaker.max_run_seconds=36000` changes a job setting and is not passed to the
container. `--data-uri s3://.../data/<version>/` reuses an uploaded dataset and uploads
nothing.

**Expected duration of the smoke job.** This is an estimate: replace it with what your
first run shows.

| Phase | Time |
| --- | --- |
| Waiting for spot capacity and starting the instance | about 2 to 5 min |
| Pulling the image (several GB) and installing `requirements.txt` | about 2 to 4 min |
| Training: 38,400 timesteps, about 10 s on a laptop CPU | under 1 min |
| Uploading `model.tar.gz` and `output.tar.gz` | under 1 min |

That is about 5 to 10 minutes in all, with less of it billable. `monitor` prints the
billable seconds and the spot saving.

The full job runs 20M timesteps. Project its length from the first `EVAL` lines in the
log (2M timesteps apart). If it would pass `max_run`, raise
`sagemaker.max_run_seconds` or lower `total_timesteps`.

### Reading the CloudWatch metrics

- **Where the metrics come from.** SageMaker applies the `metric_definitions` to the
  job's log. Every finished world-episode logs a `METRIC episode=... reward=... cost=...
  fill_rate=... worst_fill=... breaches=...` line, and every validation run logs an
  `EVAL ...` line. CloudWatch stores the results as `train:reward`, `train:cost`,
  `train:fill_rate`, `train:worst_fill_rate`, `train:floor_breaches`, `train:episode`
  and `validation:*`, in the `/aws/sagemaker/TrainingJobs` namespace with dimension
  `TrainingJobName`.
- **In the console.** Open the job in the SageMaker console (`monitor` prints the link)
  and look under *Monitor > Algorithm metrics*. CloudWatch shows per-minute averages,
  so several episodes in one minute become one point.
- **`rl-inventory aws monitor` writes two files:**
  - `results/training/<job>/cloudwatch_metrics.csv`, with `timestamp` in seconds since
    the start, `metric_name` and `value`;
  - `figures/reward_cloudwatch_vs_history.png`. Its left panel is CloudWatch's
    `train:reward` over minutes. Its right panel is `reward_history.csv` per episode,
    from `output.tar.gz`, which `monitor` downloads once the job has completed.
- **What a good run looks like.**
  - `train:reward` rises and then flattens.
  - `train:fill_rate` stays near or above 0.9.
  - `validation:cost` falls at a stable `validation:fill_rate`.
  - Watch for the failure mode described in `docs/training.md`: reward falling while the
    fill rate stays at 1.0 means the policy is hoarding.
- **Logs.** The log group is `/aws/sagemaker/TrainingJobs`, with streams
  `<job>/algo-1-<timestamp>`. `monitor` prints a direct link.

### Sweeps

`rl-inventory aws sweep` starts every experiment of a sweep folder as spot jobs, one
per seed (ADR-045). The folder holds one YAML file per experiment
(`configs/experiments/round2/`, see `docs/experiments/round-2-diagnosis.md`):

```bash
rl-inventory aws sweep --dir configs/experiments/round2 --dry-run    # job list and count only
rl-inventory aws sweep --dir configs/experiments/round2              # start them, 6 at a time
rl-inventory aws sweep --dir configs/experiments/round2 --only lr-1e-3 --max-parallel 3
rl-inventory experiments compare --dir configs/experiments/round2 \
    --reference-job <current best job> --fetch
```

- **Names and tags.** Jobs are named `<project>-<sweep>-<experiment>-s<n>-<UTC time>`
  and tagged with `project`, `sweep`, `experiment` and `seed`. The prefix matches the
  IAM policies, so no new permission is needed.
- **Parallel limit.** Before each launch the command counts the sweep's jobs still in
  progress and waits `experiments.poll_seconds` while `experiments.max_parallel` (6)
  run. Keep the limit at or below the account's quota for spot training on the
  instance type (`ml.c5.xlarge for spot training job usage`).
- **Record.** Every started job is added to `results/experiments/<sweep>/sweep.json`.
  The command returns after the last job starts; the jobs run on.
- **Compare.** `experiments compare --fetch` downloads finished jobs that are not yet
  in `results/training/` and writes `comparison.md` and `reward_curves.png` to
  `results/experiments/<sweep>/`. It picks the winner on the validation slice of the
  training window only. Add `--before-eval results/eval/<current best>` and
  `--after-eval results/eval/<winner job>` after evaluating the winner on the holdout,
  for the before-vs-after table. `compare` also writes `comparison.json`, the same
  tables as data, which `rl-inventory report build` reads.
- **Cost.** Each job bills like one `aws train` run. `scripts/aws_status.sh` lists the
  jobs still running.

### Training from GitHub (optional)

`.github/workflows/train-sagemaker.yml` starts a job from the Actions tab
(`workflow_dispatch`). Setup:

1. Provision with `--oidc --github-repo <owner>/<repo>`.
2. In the repository settings, create the environment `aws-training`. Add yourself as
   a required reviewer, so every run waits for your approval.
3. In that environment, set the secret or variable `AWS_TRAINING_ROLE_ARN` to
   `RL_OIDC_ROLE_ARN` from `.env.aws`. Also set the variables `RL_BUCKET`,
   `RL_EXECUTION_ROLE_ARN` and `AWS_REGION`.

Until these values are set, the workflow logs a notice and does nothing.

The OIDC role cannot upload data, so upload the dataset from your machine first: a
local `aws train` run does it. Then pass the `s3://<bucket>/data/<version>/` URI as the
`data_uri` input. The workflow assumes the role with
`aws-actions/configure-aws-credentials` (pinned by commit SHA) and runs
`rl-inventory aws train ... --no-wait`. Follow the job locally with `aws monitor`.

### Between sessions

Run `scripts/deprovision.sh --keep-data` when you stop for the day. It stops any
running job and the notebook, and removes endpoints and models. It keeps the bucket
with its data, outputs and checkpoints, so tomorrow's job can reuse the dataset.

## Endpoint

Brief Step 3 deploys the trained policy to a real-time endpoint. Here that is one
command, which deploys, evaluates and deletes:

```bash
rl-inventory aws deploy-eval --job <training-job> --config configs/ppo.yaml --samples 200
rl-inventory aws deploy-eval --model-data s3://<bucket>/output/<job>/output/model.tar.gz \
    --config configs/ppo.yaml
```

There is deliberately no command that leaves an endpoint running.

### What `deploy-eval` does

1. It finds the job's `model.tar.gz` (the job must be `Completed`), downloads it to
   `results/endpoint/<run>/model/` and loads it with the same `model_fn` the endpoint
   uses.
2. It draws `--samples` holdout records (default `sagemaker.endpoint.eval_samples`)
   from the local demand paths. A share (`eval_stale_share`) gets a stale `as_of`, so
   the base-stock fallback runs too. Those records need the tuned base-stock table from
   `rl-inventory baselines tune`; without it no record is stale.
3. It packages a serving bundle: `inference.py`, `src/rl_inventory` and a
   `requirements.txt` pinned from the lock file, without torch. It then deploys a
   `PyTorchModel` to `ml.m5.large` with one instance. This mirrors the brief's
   `rl_estimator.deploy(initial_instance_count=1, instance_type="ml.m5.large")`. The
   model, endpoint config and endpoint are all named
   `rl-inventory-policy-YYYYmmdd-HHMMSS` and tagged `project=rl-inventory`.
4. It sends the records in batches of `eval_batch_size`. Each answer must equal the
   local handler's `k`, `order_qty` and `policy_used` (parity). It records latency p50
   and p95, the error count and the endpoint's lifetime in
   `results/endpoint/<run>/endpoint_eval.json`.
5. `endpoint_session` deletes the endpoint, the endpoint config and the model in a
   `finally` block, whatever happened: a failed deployment, an exception or Ctrl+C.
   Each deletion is logged. If anything could not be deleted, the command exits 1 and
   tells you to run `scripts/deprovision.sh`.

The exit code is 0 only when parity holds.

**Handler signatures.** The inference toolkit passes a `Context` object as an extra last
argument to any handler that declares one more parameter than it is given. An optional
third parameter on `input_fn` therefore received the `Context`, and every request
failed with a 500 (`'Context' object has no attribute 'config'`). The handlers now take
exactly the toolkit's arguments (`model_fn(model_dir)`, `input_fn(body, content_type)`,
`predict_fn(data, model)`, `output_fn(prediction, accept)`), and a unit test checks
their arity. The request parsing with an explicit model lives in `read_request`.

**Expected lifetime: about 8 to 15 minutes.**
- Creation takes 5 to 10 minutes: the instance starts, the image is pulled and the
  requirements are installed. The health check waits up to
  `startup_timeout_seconds` (900).
- 200 records in 4 requests take seconds.
- Deletion takes 1 to 2 minutes.

The measured value is `endpoint_lifetime_seconds` in `endpoint_eval.json`. Run
`scripts/aws_status.sh` afterwards anyway.

### Serving image

The handlers run on the AWS PyTorch inference CPU image 2.6.0 with Python 3.12
(`pytorch-inference:2.6.0-cpu-py312`). That is the last CPU inference image AWS
published, and it is out of support (ADR-042). Torch comes from the image, and the rest
is installed from the bundle's `requirements.txt` when the container starts.

The pinned stable-baselines3 needs torch 2.8 or later, so at start-up pip replaces the
image's torch 2.6 with a newer wheel and its CUDA dependencies. Parity still held on the
CPU instance, but the download lengthens start-up. A serving image whose torch already
meets the pin would remove the step.

### Request and response

`rl_inventory.aws.inference` documents the full schema. Its points:

- **Request.** The body is `application/json` with `records`: one per store-item, with
  `store_id`, `item_id`, `date`, `on_hand`, `in_transit`, `recent_demand` (the raw
  window), `event_types`, `snap`, `price_change_vs_4wk`, `mu`, `mu_hat`, the supplier
  statistics and `warehouse_fill_ratio`. The endpoint builds observations with the
  simulator's own `ObservationBuilder`, so serving and training cannot drift.
- **Errors (400).** Malformed input rejects the whole request with the record index
  and field: unknown keys, wrong types, out-of-range values, ids outside the feature
  vocabulary, or a wrong window length. A content type other than JSON gives 415.
- **Fallback (plan 4.5).** A record with a missing policy input, or inputs older than
  `evaluation.shock_detection.stale_after_days`, gets the tuned base-stock order from
  its `base_stock_days`, with `policy_used: "fallback"` and a `fallback_reason`.
- **Policy.** Every other record gets the deterministic `k` and
  `order_qty = max(0, round(k * mu_hat - IP))`.
- **`allocate: true`** applies the plan 2.4 rule to every item whose records cover
  every store, and returns `shipped_qty`.
- **Response.** It carries `model_version` and `feature_spec_hash`, so a caller can
  tell which model answered.

**Smoothing is not applied by the endpoint.** The supplier smoothing cap needs each
supplier's last 14 days of orders. A stateless endpoint does not have them, so the cap
runs in the ordering service that calls the endpoint, after the allocation.

### Serverless would be cheaper

The policy orders once a day. For one batch a day, [SageMaker Serverless
Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html)
is the cheaper choice: it bills per request and per second of compute, and nothing
while idle. A batch transform job would also work. This project uses a real-time
`ml.m5.large` endpoint only because the brief asks for one, and keeps it up for minutes.

## Notebook

`notebooks/rl_inventory_sagemaker.ipynb` walks through brief Steps 1 to 4 on the
notebook instance. Each section opens with the brief step and the plan section it
covers:

1. setup;
2. the environment;
3. the hyperparameters;
4. training;
5. monitoring;
6. evaluation;
7. the endpoint;
8. strengths and weaknesses;
9. retraining;
10. clean-up.

The cells call `rl_inventory.notebook`, so the logic is tested with the package and
the notebook stays short.

### Open JupyterLab

1. Start the instance if it is stopped: SageMaker console, *Notebook instances*,
   `rl-inventory-notebook`, *Start*. It takes a few minutes to reach `InService`.
2. Choose *Open JupyterLab*. The instance runs the `notebook-al2023-v1` platform
   (JupyterLab 4).
3. Open a terminal (*File > New > Terminal*) and clone the repository into the folder
   that survives a stop and start:

   ```bash
   cd ~/SageMaker
   git clone https://github.com/jeffmoe/CST_675_week7.git
   ```

4. Open `CST_675_week7/notebooks/rl_inventory_sagemaker.ipynb` and pick the
   **`conda_pytorch`** kernel. It has Python 3.10 and PyTorch, so installing the
   project does not download torch again.

Only `~/SageMaker` is kept when the instance stops. Packages installed into the
kernel are not, so section 1 installs them on every run: `sagemaker<3`, `boto3` and the
repository in editable mode. The brief's bare `!pip install sagemaker boto3` would now
pull SDK v3, which this code cannot use (README, *SageMaker SDK pin*).

### Inputs on the instance

- **Bucket, role and region.** The instance has no `.env.aws`. Section 1 reads the
  bucket, role and region from the stack outputs. If the role may not read the stack,
  it derives them from the account and region with the stack's naming rule.
- **Data.** The instance has no M5 data either. Section 1 downloads the newest dataset
  under `s3://<bucket>/data/` and checks it against its manifest. Put a dataset there
  from your laptop first: `rl-inventory aws train --config configs/smoke.yaml` uploads
  it, or upload `data/processed/` and `configs/calibrated.yaml` through JupyterLab.
- **Baselines.** The tuned baselines are computed on the instance (section 2) and cached
  under `results/baselines/`.

The notebook needs two read-only permissions of the execution role:
`cloudformation:DescribeStacks` on this stack, and `sagemaker:ListEndpoints`. A stack
provisioned before they were added lacks them; run `scripts/provision.sh` again to
update it. Without them the notebook still runs: it derives the names, and section 10
tells you to check with `scripts/aws_status.sh` instead.

### Run order

Run the sections top to bottom, as follows:

1. Start with `TRAIN_CONFIG = "configs/smoke.yaml"` in section 1. The smoke job checks
   the data, code, role and logs in a few minutes.
2. Then set `TRAIN_CONFIG = "configs/ppo.yaml"` and run again from section 1.
3. Section 4 blocks while the job runs and streams its log. For a long run, pass
   `wait=False` to `fit` and follow it with `rl-inventory aws monitor --job <name>`.
4. Section 5 reads the training metrics from the job's CloudWatch log streams. It uses
   the regexes of the job's `metric_definitions`, because the role may read the logs
   but not the CloudWatch metrics API.
5. Section 7 keeps an `ml.m5.large` endpoint up for about 8 to 15 minutes, and deletes
   it in a `finally` block.
6. Section 9 is marked *run after Prompt 13 merges*. Until the improved config exists,
   it only shows the first run.
7. Section 10 checks that no endpoint is left, and prints the teardown command. Run
   that command from your laptop: the notebook's role cannot delete the stack.

### Dry run

`DRY_RUN=1` replaces every AWS call with a local one, on synthetic demand paths:
- training runs in the kernel on `configs/smoke.yaml`;
- the evaluation runs on the local model;
- the four inference handlers are called directly, and a stand-in client plays
  SageMaker, so the real teardown code still runs.

Unset, `DRY_RUN` is off on a notebook instance and on everywhere else. The CI job
`notebook` runs `make ci-notebook`, which executes the notebook with nbmake and
`DRY_RUN=1` in about 2 minutes. Each cell may take up to `NB_CELL_TIMEOUT` (600 s), and
the job up to 20 minutes. Outputs stay stripped in git (the `nbstripout` pre-commit
hook, and `nbstripout --verify` in CI).

### Auto-stop

The stack's lifecycle configuration stops the instance after `NotebookIdleMinutes` (60
by default) without kernel activity. It works like this:
- a busy kernel never counts as idle, so a long `fit` in section 4 keeps the instance up;
- an open browser tab does not count as activity;
- with no kernels at all, the instance is idle from the moment the server started.

The auto-stop is a backstop. Stop the instance yourself when you finish (*File > Shut
Down*, or the console). Stopping keeps `~/SageMaker`.

### Export for submission

After the real run, save the notebook (*Ctrl+S*) and open a console on its kernel
(*File > New Console for Notebook*). Then run:

```text
!PYTHON={sys.executable} {REPO}/scripts/export_notebook.sh
```

It writes `results/notebook/rl_inventory_sagemaker.html`, which git ignores; attach it
to the submission. It refuses three kinds of notebook:
- one without outputs;
- one where a cell raised;
- a `DRY_RUN` execution, unless you pass `--allow-dry-run`.

It uses nbconvert. If the kernel lacks it, run `%pip install nbconvert` in the same
console.

## Cost-safety checklist

- [ ] Stop the notebook when you finish (Jupyter: *File > Shut Down*, or the console).
      The auto-stop is a backstop, not the plan.
- [ ] Never leave an endpoint up. `rl-inventory aws deploy-eval` deletes its own. If you
      deploy by hand, call `predictor.delete_endpoint()` as soon as you have the
      numbers, then check `scripts/aws_status.sh`.
- [ ] Use spot training: `use_spot_instances=True`, `max_wait`, and a
      `checkpoint_s3_uri` under `checkpoints/`. Set `max_run` so a stuck job ends.
- [ ] Run `scripts/deprovision.sh` after each session (`--keep-data` if you will
      continue tomorrow), and make sure it exits 0.
- [ ] Set a budget once: `--budget-email`. Budget alerts lag actual spend by hours, so
      they are a safety net only.
- [ ] Look at the billing console the next day.

## Final teardown checklist

Run this when the project is finished, for example after the 1.0.0 release, or before an
account is handed back. It removes everything, bucket and stack included (no
`--keep-data`). Use the profile and region the stack was provisioned with
(`AWS_PROFILE` and `AWS_REGION` in `.env.aws`).

1. **Copy anything you want to keep.** The bucket holds the uploaded data, every job's
   `model.tar.gz` and `output.tar.gz`, checkpoints and notebook exports. The results
   used by the report are already in `results/` locally, after `aws fetch`.

   ```bash
   aws s3 sync "s3://<bucket>/" ./aws-archive/ --profile <p>   # optional; RL_BUCKET in .env.aws
   ```

2. **Preview, then run the full teardown.**

   ```bash
   scripts/deprovision.sh --profile <p> --region <r> --dry-run
   scripts/deprovision.sh --profile <p> --region <r> --delete-logs
   ```

   It asks for `yes`, stops jobs, deletes endpoints, endpoint configs, models and the
   notebook, empties and deletes the bucket, deletes the stack, and verifies. It must
   exit 0. If it exits 1, read the lines it prints for what is left, fix the cause (often
   a permission or a resource that was still stopping) and run it again; a second run is
   safe.

3. **Check that nothing is left.**

   ```bash
   scripts/aws_status.sh --profile <p> --region <r>
   ```

   Expect no training jobs in progress, no endpoints, endpoint configs or models, no
   notebook instance, no `rl-inventory` stack and no bucket. A resource the tagging API
   still lists for a few minutes after deletion shows as a warning only.

4. **Check the Billing console** (AWS console > Billing and Cost Management):
   - *Bills*, current month, service **SageMaker**: no charges accruing for training,
     hosting (endpoints) or notebook instances after the teardown time. Charges already
     incurred stay on the bill.
   - *Cost Explorer*, filtered to SageMaker and S3, daily granularity: the next day's
     cost is zero. Charges appear with a delay of up to a day, so check again the day
     after.
   - The same region you deprovisioned. SageMaker resources in another region are not
     seen by the scripts.
   - If you created the optional budget, it was part of the stack and is gone with it.

5. **Optional, outside the stack:** if the stack was given `ExistingOidcProviderArn`, that
   GitHub OIDC provider was not the stack's and stays; delete it in IAM > Identity
   providers if nothing else uses it. A provider the stack created is gone with it. Remove
   the repository's `train-sagemaker.yml` settings: the `AWS_TRAINING_ROLE_ARN` secret or
   variable and the `RL_BUCKET`, `RL_EXECUTION_ROLE_ARN` and `AWS_REGION` variables.

## Tests

All AWS tests run offline against moto, and CI never holds AWS credentials
(`docs/ci-cd.md`):

- `test_aws_template.py`:
  - cfn-lint passes;
  - no wildcard actions, and `"*"` resources only for the two documented actions;
  - bucket safety settings, tags on every taggable resource;
  - the OIDC trust scope;
  - the notebook settings and the budget thresholds;
  - the notebook's on-start script passes shellcheck, and its idle logic is tested on
    fixed Jupyter states.
- `test_aws_teardown.py`, on a moto account with a stack, a bucket with objects, a
  model, an endpoint config, an endpoint and a notebook:
  - everything is removed;
  - `--dry-run` removes nothing;
  - a second run is a no-op;
  - `--keep-data` keeps the bucket and the stack;
  - versioned objects, delete markers and multipart uploads are removed;
  - tag matching, log deletion, failed steps and the confirmation prompt.
- `test_aws_provision.py`:
  - the stack parameters for each flag combination;
  - create, update, unchanged, `ROLLBACK_COMPLETE`, busy and failed stacks, with
    boto3 mocked;
  - `.env.aws`, log retention.
- `test_aws_status.py`: the status lines, and the three bash wrappers (shellcheck,
  `--help`).
- `test_aws_training_job.py`:
  - `.env.aws` handling;
  - the dataset files, and skip-on-same-hash uploads (moto S3);
  - the container requirements and what the code bundle includes and excludes;
  - that the bundle's `train.py` runs;
  - that the hyperparameters rebuild the same config inside the bundle;
  - the estimator arguments for the smoke and full configs, with a mocked
    `sagemaker.Session`;
  - every metric regex against the line `RewardHistoryCallback` actually logs.
- `test_aws_monitor.py`: spot savings, status lines, safe extraction, fetch (moto S3),
  the metrics CSV and plot, and the `rl-inventory aws` CLI.
- `test_aws_inference.py`, on a model trained in the test (or the local smoke model):
  - the handler round trip `model_fn -> input_fn -> predict_fn -> output_fn`;
  - observations, actions and orders equal the simulator's and the local policy's on
    the same states;
  - missing and stale inputs fall back to base-stock;
  - malformed records give 400, other content types 415;
  - `allocate: true` gives the same shipments as the allocation unit tests.
- `test_aws_endpoint.py`:
  - the serving bundle and the `PyTorchModel` arguments (the image resolves to
    `pytorch-inference:2.6.0-cpu-py312`);
  - `endpoint_session` deletes the endpoint, endpoint config and model when the body
    raises, on Ctrl+C and after a failed deployment, with the SageMaker client mocked;
  - parity, mismatches and errors in `evaluate_endpoint`;
  - a full `deploy-eval` on moto S3, with a fake runtime that runs the local handler;
  - the CLI.
- `test_notebook_runtime.py`, `test_notebook_walkthrough.py`, `test_notebook_export.py`:
  - the `DRY_RUN` switch;
  - the bucket and role from `.env.aws`, the stack outputs or the naming rule;
  - the dataset download with its hash check (moto S3);
  - every notebook section on a tiny dry run, and its SageMaker path with fakes;
  - the METRIC log-line parser against the training callback's own lines;
  - the notebook's layout and stripped outputs, and the export checks.
- `tests/integration/test_aws_training.py` (marked `aws`, opt-in with
  `RUN_AWS_TESTS=1`) launches the smoke job for real and waits for it.
