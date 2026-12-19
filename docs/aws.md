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
| Own notebook | `DescribeNotebookInstance` (the SDK's `get_execution_role()`), `StopNotebookInstance` (the idle auto-stop) | `notebook-instance/rl-inventory-notebook` |
| Pass role | `iam:PassRole` with `iam:PassedToService = sagemaker.amazonaws.com` | This role only |

Only two statements use `Resource: "*"`, and only because AWS offers no resource-level
permission for these actions:

- `cloudwatch:PutMetricData`, narrowed by the namespace condition;
- `ecr:GetAuthorizationToken`, which only returns a registry login token. The image
  pulls themselves are limited to the AWS-managed images.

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

```python
import sagemaker
from sagemaker.pytorch import PyTorch

session = sagemaker.Session(default_bucket=BUCKET)  # not sagemaker-<region>-<account>
estimator = PyTorch(
    entry_point="rl_inventory/training/train.py",
    role=ROLE_ARN,
    base_job_name="rl-inventory",  # names must start with the prefix
    code_location=f"s3://{BUCKET}/code",
    output_path=f"s3://{BUCKET}/output",
    checkpoint_s3_uri=f"s3://{BUCKET}/checkpoints",
    use_spot_instances=True,
    max_run=3600,
    max_wait=7200,
    tags=[{"Key": "project", "Value": "rl-inventory"}],
    sagemaker_session=session,
    # framework_version, py_version, instance_type, ...
)
estimator.fit({"training": f"s3://{BUCKET}/data/"})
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

## Cost-safety checklist

- [ ] Stop the notebook when you finish (Jupyter: *File > Shut Down*, or the console).
      The auto-stop is a backstop, not the plan.
- [ ] Never leave an endpoint up. Call `predictor.delete_endpoint()` as soon as you have
      the evaluation numbers, then check `scripts/aws_status.sh`.
- [ ] Use spot training: `use_spot_instances=True`, `max_wait`, and a
      `checkpoint_s3_uri` under `checkpoints/`. Set `max_run` so a stuck job ends.
- [ ] Run `scripts/deprovision.sh` after each session (`--keep-data` if you will
      continue tomorrow), and make sure it exits 0.
- [ ] Set a budget once: `--budget-email`. Budget alerts lag actual spend by hours, so
      they are a safety net only.
- [ ] Look at the billing console the next day.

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
