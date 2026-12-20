# Runbook

How to operate the policy as the plan intends (plan 4.4, 4.5 and 6.1), and what to do
when AWS resources are left running or a budget alert fires.

**Status for 1.0.0.** PPO failed Gate B in all 9 segments
([docs/model_card.md](model_card.md)), so the Hybrid policy is the forecast newsvendor
everywhere and PPO may run **in shadow mode only**: it recommends, people order. Nothing
in this repository places orders. The "ordering service" below is the chain's own
system that calls the model and sends orders.

## Roles

| Role | Responsibility |
| --- | --- |
| **Planning owner** (named person, plan 6.1) | Signs off every retrain and every change of the Hybrid table; owns the kill switch; reviews overrides weekly |
| Store planners | Place or change orders; every change is logged as an override |
| ML engineer | Runs retraining, evaluation and the gates; keeps the AWS account clean |
| Account owner | Receives budget alerts; can run the teardown |

Write the names here before the first shadow day:

- Planning owner: ______________________
- ML engineer on call: ______________________
- AWS account owner: ______________________

## Daily operation in shadow mode

1. **Inputs (before the order cut-off).** The ordering service builds one request record
   per store-item pair from yesterday's close: on-hand, in transit, the raw demand window,
   events, SNAP flag, price change, the forecast (`mu`, `mu_hat`), supplier statistics,
   the warehouse fill ratio and `base_stock_days` from the tuned base-stock table
   (`rl-inventory baselines tune`). The schema is in `rl_inventory.aws.inference` and
   [docs/aws.md](aws.md#request-and-response).
2. **Recommendation.** It calls the model with `allocate: true`. Each answer has `k`,
   `order_qty`, `shipped_qty`, `policy_used` (`policy` or `fallback`) and
   `fallback_reason`. A record with missing or stale inputs (older than
   `evaluation.shock_detection.stale_after_days`) gets the base-stock order
   automatically.
3. **Smoothing.** The ordering service applies the supplier smoothing cap (±25% over 7
   days) after allocation; the stateless endpoint cannot (docs/aws.md).
4. **Planners order.** Planners place the orders they choose. The recommendation and
   the order placed are both logged per pair, with `model_version` and
   `feature_spec_hash` from the response.
5. **Daily checks** (ML engineer):
   - share of records on `fallback` and the reasons;
   - shock detector: pairs with demand outside the 80% forecast interval for 5 days in a
     row switch to the fallback (plan 4.4); planners are alerted;
   - fill rate per store and on SNAP versus other days, against the 90% floor;
   - errors and latency of the model calls.
6. **Weekly review** (planning owner): overrides and their reasons, fallback counts,
   recommended against placed cost and fill. Overrides are **not** fed into training
   (plan 4.5).

**Serving cost.** A real-time endpoint bills every hour it exists. For one batch a day,
deploy, score and delete in the same run (`rl-inventory aws deploy-eval` shows the
pattern), or use serverless or batch transform (docs/aws.md, "Serverless would be
cheaper"). Never leave an endpoint up between batches.

## Kill switch: return to the fallback policy

The kill switch is in the ordering service, not in the model, so it works when the
endpoint is down or wrong. The planning owner, or anyone on call, can throw it at any
time without sign-off.

1. **Switch.** Stop calling the model. For every pair, order the tuned base-stock
   quantity `max(0, round(base_stock_days * mu - inventory_position))`, the same
   formula the endpoint uses for its fallback. Allocation and smoothing stay on.
2. **Remove serving.** Delete any endpoint left up:

   ```bash
   scripts/aws_status.sh --profile <p> --region <r>
   scripts/deprovision.sh --profile <p> --region <r> --keep-data   # compute only
   ```

3. **Record** who switched, when and why; tell the planners.
4. **Return** only after the cause is fixed and the planning owner signs off, starting
   again in shadow mode.

Throw it when the model returns errors or no answer by the cut-off, when its answers
look wrong (for example many pairs at k = 0 or k = 21), when a store falls below its
floor, after a demand shock across many pairs, or when the inputs cannot be trusted.

## An endpoint or notebook was left running

Endpoints bill per hour while they exist; a notebook instance bills per hour while
`InService`.

1. **See what is running:**

   ```bash
   scripts/aws_status.sh --profile <p> --region <r>
   ```

2. **Remove compute, keep data:**

   ```bash
   scripts/deprovision.sh --profile <p> --region <r> --keep-data
   ```

   This stops jobs, deletes endpoints, endpoint configs and models, and stops the
   notebook. It exits 1 if anything billable remains; run it again after fixing the
   cause.
3. **Only a notebook?** Stopping it is enough: SageMaker console > Notebook instances >
   `rl-inventory-notebook` > *Stop*. The auto-stop after 60 idle minutes is a backstop,
   not the plan.
4. **Check the cost:** Billing console, SageMaker, the current month. Note how long it
   ran for the weekly review.

## Budget alert

The optional budget (`provision.sh --budget-email`) emails at 80% of the monthly limit
(actual) and 100% (forecast). Alerts lag spend by hours.

1. Run `scripts/aws_status.sh` at once. An endpoint, a running notebook or a training
   job still in progress is the usual cause.
2. Remove what should not be running with `scripts/deprovision.sh --keep-data`.
3. Open Cost Explorer, daily, grouped by service and usage type, to find what spent the
   money. Check every region in use: the scripts look at one region.
4. If the spend has no explanation (an unknown resource or region), treat it as a
   possible credential leak: rotate the profile's keys and check CloudTrail.
5. Tell the account owner and record the cause and the cost.

## Retraining

**Cadence: monthly** (plan 4.4), and after a confirmed demand shock, once it is added to
the simulator. Each retrain uses the newest data and the same pipeline
([docs/reproduce.md](reproduce.md), part 2).

Every retrain must pass, in order:

| Gate | Check | Command | On failure |
| --- | --- | --- | --- |
| Data | Schema and invariant checks on the new data | `rl-inventory data validate` | Stop; fix the data |
| Gate A | Simulated demand reproduces the held-out period: weekly MAPE ≤ 15%, daily KS ≤ 0.10, FOODS SNAP uplift error ≤ 5% | `rl-inventory demand gate-a` (exit 3 on failure) | Stop; the simulator is not trusted |
| Training | Job completed; the best validation model has fill no lower than the previous model's | `rl-inventory aws monitor`, `aws fetch` | Keep the current model |
| Gate B | Per segment: lower cost than the best baseline at an equal or higher fill rate, on the holdout base case and every stress scenario | `rl-inventory evaluate --stress` (`gate_b.json`) | The segment stays on its baseline |
| Fairness | Worst store above the floor; SNAP gap not wider than the baseline's | `evaluate` (`metrics.json`, H3 and H5) | Planning owner decides; default is to keep the current model |
| Serving parity | The endpoint answers exactly as the local handler | `rl-inventory aws deploy-eval` (exit 0) | Do not serve the new model |

**Sign-off.** The planning owner reviews the evaluation summary
(`results/eval/<run>/summary.md`), the Gate B table and the model card update, and signs
off in writing before the new model or a new Hybrid table is used, even in shadow mode.
Record the job name, the git SHA (`run_info.json`), the gates' results and the sign-off.

**Rollback.** Keep the previous model's artefacts in S3 until the new one has run a
full week. To roll back, point the ordering service at the previous model, or throw the
kill switch.

## Logs and records

- Every order, override and fallback, with the model version and reason (plan 4.5).
- Training: `run_info.json` (git SHA, timesteps), CloudWatch metrics and the job log
  (`/aws/sagemaker/TrainingJobs`).
- Serving: `endpoint_eval.json` for each deploy-and-test run.
- Each retrain's gate results and its sign-off.
