"""Seeded synthetic scenarios for the tests."""

import numpy as np

MANAGERS = ("inventory_rule", "sign_rule", "vol_rule", "fitted_q", "anchored_m", "anchored_0", "ppo_mean")


def scenario(i):
    """3 experts, 3 decisions, 7 managers; effect sizes vary so that every answer and verdict occurs."""
    rng = np.random.default_rng(1000 + i)
    n_ev, n_fr = 400, 800
    value = rng.normal(0, rng.choice([0.05, 0.5, 2.0]), 27)
    noise = rng.choice([0.02, 0.3, 2.0])
    J = [value + rng.normal(0, 1, (n_ev, 1)) + rng.normal(0, noise, (n_ev, 27)) for _ in range(2)]
    e, s = int(J[0].mean(0)[[0, 13, 26]].argmax()), int(J[0].mean(0).argmax())
    common = rng.normal(0, 1, n_fr)
    fresh_fixed = value[[0, 13, 26]] + common[:, None] + rng.normal(0, noise, (n_fr, 3))
    fresh_schedule = value[s] + common + rng.normal(0, noise, n_fr)
    if s % 13 == 0:  # a constant sequence is that expert
        fresh_schedule = fresh_fixed[:, s // 13]
    lift = rng.choice([-0.5, 0.0, 0.2, 2.0])
    managers = {m: value.max() + lift * rng.uniform(0.5, 1) + common + rng.normal(0, noise, n_fr) for m in MANAGERS}
    return (
        dict(
            selection=J[0],
            evaluation=J[1],
            managers=managers,
            fresh_fixed=fresh_fixed,
            fresh_schedule=fresh_schedule,
            margin=float(rng.choice([0.1, 0.5, 2.0])),
        ),
        value,
        e,
        s,
    )
