"""Many tools and many steps: 8 tools and 50 steps give 8**50 schedules, and none of them has to be run.

This works because a choice changes neither later rewards nor later observations, apart from the cost of switching.

Run: python examples/additive_tools.py
"""

import numpy as np

from orch2act import additive_values, audit_additive

TOOLS, STEPS, SWITCH = 8, 50, 0.2


def log_runs(n, rng):
    """What every tool would have earned at every step of n runs, and the kind of task that the manager can see."""
    skill = np.random.default_rng(0).normal(size=(4, TOOLS))  # four kinds of task, each with its own best tools
    kind = np.repeat(rng.integers(4, size=(n, STEPS // 10)), 10, axis=1)  # the kind changes every ten steps
    return skill[kind] + rng.normal(size=(n, STEPS, TOOLS)), kind


rng = np.random.default_rng(1)
training, kinds = log_runs(200, rng)
selection, _ = log_runs(200, rng)
evaluation, seen = log_runs(300, rng)

# the manager learns the best tool for each kind of task from the training runs only
tool = np.array([training[kinds == k].mean(axis=0).argmax() for k in range(4)])
value = [float(additive_values(x[None], tool[k], SWITCH)[0]) for x, k in zip(evaluation, seen)]

report = audit_additive(
    evaluation,
    selection,
    margin=2,  # fixed before looking at results
    switch_cost=SWITCH,
    managers={"best tool per kind": value},
)
report.summary()
