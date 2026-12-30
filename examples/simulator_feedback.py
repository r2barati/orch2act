"""Repeated decisions in a simulator: does a manager that watches the run beat every fixed plan?

A queue with three service modes. Fast service costs more. The arrival rate drifts at random, so a manager that sees
the queue can do what no schedule can.

Run: python examples/simulator_feedback.py
"""

import numpy as np

from orch2act import audit_simulator

SERVICE = [1, 4, 8]  # customers that each mode can serve per step
PRICE = [0.0, 2.0, 5.0]  # cost of the mode per step
BLOCKS, STEPS = 4, 5  # a mode is chosen every five steps


def simulate(policy, seed):
    """Total value of one run. All randomness comes from the seed, whatever the policy does."""
    rng = np.random.default_rng(seed)
    busy = rng.random(BLOCKS) < 0.4
    arrivals = rng.poisson(np.where(busy, 6, 1)[:, None], size=(BLOCKS, STEPS))
    queue, value = 0, 0.0
    for block in range(BLOCKS):
        mode = policy(block, {"queue": queue, "busy": bool(busy[block])})  # what the manager may see
        for new in arrivals[block]:
            queue = max(0, queue + new - SERVICE[mode])
            value -= queue + PRICE[mode]
    return value


def by_queue(block, seen):
    """A manager with a hand-written rule. A trained one must not have seen the evaluation or fresh seeds."""
    return 2 if seen["busy"] or seen["queue"] > 10 else 1 if seen["queue"] else 0


report = audit_simulator(
    simulate,
    n_experts=3,
    horizon=BLOCKS,
    experts=["slow", "normal", "fast"],
    margin=5,  # fixed before looking at results
    managers={"by queue": by_queue},
    selection_seeds=range(200),
    evaluation_seeds=range(200, 600),
    fresh_seeds=range(600, 1000),
    paired=True,
)
report.summary()
