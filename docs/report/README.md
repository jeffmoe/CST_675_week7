# Implementation report

`report.md` is the implementation report the course brief asks for. It is generated:
edit `report.md.j2`, never `report.md`, and rebuild.

```bash
rl-inventory report build --config configs/report.yaml          # report.md and figures/
rl-inventory report build --config configs/report.yaml --docx   # also report.docx
make citations                                                   # APA check (ADR-046)
```

## What the build reads

`configs/report.yaml` names the template, the output folder and the runs the report
describes. The build reads only files that other commands wrote:

| Input | Written by |
| --- | --- |
| `<evaluation.results_dir>/<run_id>/`: metrics, Gate B, hypotheses, figures | `rl-inventory evaluate` |
| `<sagemaker.results_dir>/<run_id>/`: reward history, validation runs, TensorBoard, `job_summary.json` | `rl-inventory aws fetch` |
| the same folder: `cloudwatch_metrics.csv` | `rl-inventory aws monitor` |
| `<sagemaker.endpoint.results_dir>/<run_id>/`: parity and latency | `rl-inventory aws deploy-eval` |
| `<demand.results_dir>/`: Gate A, forecast metrics, de-censoring report | `demand gate-a`, `demand fit`, `decensor` |
| `<baselines.results_dir>/`: k calibration | `baselines calibrate-k` |
| `<data.processed_dir>/`: prepare and sample summaries | `data prepare`, `data sample` |
| `results/experiments/<sweep>/comparison.json` and each sweep job's training folder (with `sweep_dir`) | `aws sweep`, `experiments compare --fetch` |
| `<evaluation.results_dir>/<after_run_id>/` (with `after_run_id`, the sweep winner) | `rl-inventory evaluate` |

## What makes the build fail

The build writes nothing when any of these happens, and the message names the template
line or the command that writes the missing file:

- an input file is missing;
- the template uses a value that is not in the inputs, or that is null, NaN or infinite;
- a figure the template places has no source PNG;
- a figure or table is placed but never referred to in the text, or the other way round.

Figures and tables are numbered in the order the text first mentions them
(`fig("key")`, `tab("key")`), and placed with an APA caption by `figure("key", "title")`
and `table("key", "title")`. Only the PNGs the report places are copied to `figures/`;
stale ones are removed.

## Word export

`--docx` uses pandoc when it is on `PATH`, with a reference document patched to APA 7
styles: Times New Roman 12 pt, double spacing, centred bold level-1 headings, left bold
level-2 headings, bold italic level-3 headings and a hanging-indent `Reference` style for
the reference list. Without pandoc it falls back to python-docx with the same styles.
`scripts/check_citations.py --docx` checks the hanging indents.

## Citations

Every source must come from the reference list in the course brief. `make lint` and the
CI lint job run `scripts/check_citations.py docs/report/report.md`. `make citations` adds
`--sources docs/design/assignment.md` (the brief is not in the repository) and `--docx`
when those files exist.
