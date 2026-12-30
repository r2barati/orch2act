"""The question "can a schedule gain the margin over the best expert?" against models with known answers."""

import numpy as np
import pytest

from orch2act import additive_values, audit_additive, audit_schedules, enumerate_sequences

SEQUENCES = enumerate_sequences(2, 3)


def rewards(rng, n, gain):
    """Expert 0 earns 1 in every decision; expert 1 earns ``gain`` more in the last one and less before."""
    mean = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0 + gain]])
    return mean + rng.normal(scale=0.6, size=(n, 3, 2))


def census(x):
    return np.stack([additive_values(x, s) for s in SEQUENCES], axis=1)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["census", "additive"])
def test_answers_and_error_rate(kind):
    """The best schedule gains ``gain`` over expert 0, the best expert. Margin 0.2."""

    def ask(gain, seed):
        rng = np.random.default_rng(seed)
        ev, sel = rewards(rng, 300, gain), rewards(rng, 300, gain)
        if kind == "additive":
            return audit_additive(ev, sel, margin=0.2).answers
        return audit_schedules(census(ev), census(sel), margin=0.2, n_experts=2).answers

    rate = lambda gain, answer: np.mean([ask(gain, s)["schedule"] == answer for s in range(120)])
    assert rate(0.19, "yes") < 0.12 and rate(0.21, "no") < 0.08
    assert rate(0.5, "yes") > 0.95 and rate(0.0, "no") > 0.8


def test_a_schedule_shows_opportunity_without_managers():
    rng = np.random.default_rng(0)
    r = audit_additive(rewards(rng, 500, 1), rewards(rng, 500, 1), margin=0.2)
    assert r.schedule == ["expert_0", "expert_0", "expert_1"]
    assert r.answers == {"opportunity": "yes", "schedule": "yes", "feedback": "unresolved", "deploy": "unresolved"}
    assert r.bounds["schedule_gain_low"] < 1 < r.bounds["best_schedule_gain_high"]
    assert any("schedule lost more than" in n for n in r.notes)


def test_the_yes_counts_every_expert():
    """The selected expert is not the best one, so a gain over it alone proves nothing."""
    rng = np.random.default_rng(1)
    ev, sel = census(rewards(rng, 2000, 0.0)), census(rewards(rng, 2000, 0.0))
    ev[:, 7] += 5  # expert 1 alone is best on the evaluation seeds, but the selection seeds prefer expert 0
    ev[:, 1] += 2
    r = audit_schedules(ev, sel, margin=0.2, n_experts=2, schedule=1)
    assert r.fixed == "expert_0" and r.schedule_gain.low > 1 and r.answers["schedule"] != "yes"


def test_rare_losses_and_gains_of_a_schedule():
    rng = np.random.default_rng(2)
    ev, sel = rewards(rng, 200, 1), rewards(rng, 200, 1)
    limits = [audit_additive(ev, sel, margin=0.2, max_loss=m).answers["schedule"] for m in (0.1, 5, 100)]
    assert limits == ["yes", "yes", "unresolved"]  # 0.1 is less than the schedule loses in these runs, so it is raised
    ev, sel = rewards(rng, 2000, 0), rewards(rng, 2000, 0)
    assert audit_additive(ev, sel, margin=0.2, max_gain=5).answers["schedule"] == "no"
    assert audit_additive(ev, sel, margin=0.2, max_gain=1000).answers["schedule"] == "unresolved"
