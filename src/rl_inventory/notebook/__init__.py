"""Helpers behind ``notebooks/rl_inventory_sagemaker.ipynb`` (brief Steps 1 to 5).

The notebook's cells call these functions and hold almost no logic of their own:

* :mod:`rl_inventory.notebook.runtime`: the ``DRY_RUN`` switch, the repository and AWS
  context, the data and the tuned baselines;
* :mod:`rl_inventory.notebook.walkthrough`: one function per notebook section (the
  environment demo, training, monitoring, evaluation, the endpoint, clean-up).

With ``DRY_RUN=1`` every AWS call is replaced by a local equivalent, so every cell runs
in CI on synthetic data in a few minutes.
"""
