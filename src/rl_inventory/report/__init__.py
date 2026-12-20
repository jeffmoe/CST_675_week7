"""The implementation report: a Jinja2 template rendered from the saved results.

``rl-inventory report build --config configs/report.yaml [--docx]`` reads the evaluation,
training, endpoint and sweep results (:mod:`rl_inventory.report.inputs`), renders
``docs/report/report.md`` with strict number and figure checks
(:mod:`rl_inventory.report.render`), copies the figures it uses to
``docs/report/figures/`` and optionally writes ``report.docx``
(:mod:`rl_inventory.report.docx`).
"""
