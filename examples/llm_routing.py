"""LLM routing with the outcomes of the Orch2Act paper: is there anything to route?

Run: python examples/llm_routing.py [--plot]
"""

import itertools
import sys

import numpy as np

from orch2act import audit, audit_schedules, datasets

data = datasets.load_llm_routing()

# ---------------------------------------------------------------- 1. one model per problem
print("=== One model per problem: correctness minus priced compute ===\n")
rewards, costs = data.one_model("evaluation")
one_shot = audit(rewards, costs, experts=data.models, relative_margin=0.05)
one_shot.summary()

# ---------------------------------------------------------------- 2. a model for each of three segments
print("\n\n=== One model per segment, with a router that reads the last segment's confidence ===\n")
V = data.utility(cost_weight=1.0)
fresh = data.split == "fresh"
train = ~fresh


def confidence_router(theta, first, confident, unsure):
    """Start with `first`; afterwards use `unsure` if the last segment's mean log-probability is below theta.
    Returns the sequence chosen for every problem."""
    pick = lambda column: np.where(data.logprob[np.arange(len(V)), column] < theta, unsure, confident)
    second = pick(np.full(len(V), first))
    third = pick(3 + 3 * first + second)
    return 9 * first + 3 * second + third


# fit the router on training problems only
grid = np.quantile(data.logprob[train][:, :3], np.linspace(0.1, 0.9, 9))
rows = np.arange(len(V))
rules = [(t, *m) for t in grid for m in itertools.product(range(3), repeat=3)]
fitted = {}
for name, allowed in (
    ("confidence router", rules),  # may decide never to switch
    ("switching router", [p for p in rules if p[2] != p[3]]),  # the best one that reacts to the confidence
):
    p = fitted[name] = max(allowed, key=lambda p: V[rows, confidence_router(*p)][train].mean())
    print(
        f"{name}: start with {data.models[p[1]]}, then {data.models[p[2]]} if confident, "
        f"else {data.models[p[3]]} (threshold {p[0]:.3f})"
    )
print()

evaluation, selection = V[data.split == "evaluation"], V[data.split == "selection"]
constant = [0, 13, 26]  # columns of the sequences 000, 111, 222
best_fixed_value = selection[:, constant].mean(axis=0).max()
plan = selection.mean(axis=0).argmax()
report = audit_schedules(
    evaluation,
    selection,
    n_experts=3,
    experts=data.models,
    margin=0.05 * abs(best_fixed_value),
    managers={name: V[rows, confidence_router(*p)][fresh] for name, p in fitted.items()},
    fresh_fixed=V[fresh][:, constant],
    fresh_schedule=V[fresh][:, plan],
)
report.summary()

if "--plot" in sys.argv:
    one_shot.plot().figure.savefig("llm_routing_one_shot.png", dpi=200)
    report.plot().figure.savefig("llm_routing_segments.png", dpi=200)
