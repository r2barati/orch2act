"""Decisions when one expert is almost always the best, and how often the audits settle what is true."""

import numpy as np
import pytest

from orch2act import audit, audit_additive, audit_schedules


def nearly_dominant(n, wins, cost=0.0):
    """The first expert fails on a tenth of the tasks. The second is right alone on ``wins`` of these."""
    table = np.stack([np.arange(n) >= n // 10, (np.arange(n) >= n // 10) & (np.arange(n) < 0.7 * n)], axis=1) * 1.0
    table[:wins, 1] = 1
    return table - [0, cost]


@pytest.mark.parametrize("n", [500, 2000, 10000])
@pytest.mark.parametrize("wins", [0, 1, 2, 3, 4, 5, 8])
def test_a_few_exclusive_wins_do_not_hide_a_skip(n, wins):
    table = nearly_dominant(n, wins)
    other = nearly_dominant(n, wins)[::-1]
    margin = 0.05
    assert audit(table, margin=margin).decision == "skip"
    assert audit(table, relative_margin=0.06).decision == "skip"
    assert audit(table, costs=[0, 0.01], margin=margin).decision == "skip"
    assert audit(table, costs=np.tile([0, 0.01], (n, 1)), margin=margin).decision == "skip"
    assert audit_schedules(table, other, margin=margin, n_experts=2).answers["opportunity"] == "no"
    assert audit_additive(table[:, None], other[:, None], margin=margin).answers["opportunity"] == "no"


def test_the_limit_grows_with_the_number_of_wins():
    high = [audit(nearly_dominant(2000, k), margin=0.05).headroom.high for k in range(40)]
    assert (np.diff(high) > -0.002).all() and high[0] < high[10] < high[39]
    assert all(h > k / 2000 for k, h in enumerate(high))


def test_a_known_largest_gain_settles_graded_outcomes():
    """The size of a gain that is seen only a few times says little about the others, so the report asks for it."""
    rng = np.random.default_rng(0)
    a = rng.uniform(0.3, 0.9, 2000)
    b = a - 0.3
    b[:3] = a[:3] + 0.1
    r = audit(np.stack([a, b], axis=1), margin=0.02, max_gain=0.7)
    assert r.decision == "skip"
    r = audit(np.stack([a, b], axis=1), margin=0.00012)
    assert r.decision == "unresolved" and any("pass max_gain" in x for x in r.notes)


def test_a_router_that_almost_never_loses():
    rng = np.random.default_rng(1)
    table = np.zeros((2000, 2))
    side = (rng.random(2000) < 0.3).astype(int)
    table[np.arange(2000), side] = 1
    side[:2] = 1 - side[:2]
    assert audit(table, margin=0.2, routers={"r": side}).decision == "pursue"


def test_two_values_seen_do_not_overrule_max_gain():
    """The rare gain is missing from the table, whose two values are then only a small cost apart."""
    table = np.tile([0.0, -0.02], (100, 1))
    assert audit(table, margin=0.01).decision == "skip"
    assert audit(table, margin=0.01, max_gain=1).decision == "unresolved"
    r = audit_schedules(table, table[:50] + 0, margin=0.01, n_experts=2, max_gain=1)
    assert r.answers["opportunity"] == "unresolved" or r.headroom.high == 0  # constant data: nothing is random


@pytest.mark.slow
@pytest.mark.parametrize(
    "gain, answer, least",
    [(0.0, "skip", 0.99), (0.005, "skip", 0.95), (0.025, "skip", 0.7), (0.075, "pursue", 0.5), (0.1, "pursue", 0.95)],
)
def test_power(gain, answer, least):
    """1000 tasks with right-or-wrong outcomes, one expert ahead, margin 0.05."""
    hits, runs = 0, 60
    for seed in range(runs):
        rng = np.random.default_rng([seed, int(1000 * gain)])
        u = rng.random(1000)
        table = np.stack([u > 0.1 + gain, (u < gain) | ((u > 0.1 + gain) & (u < 0.7))], axis=1) * 1.0
        hits += audit(table, margin=0.05, routers={"best": table.argmax(axis=1)}, seed=seed).decision == answer
    assert hits >= least * runs


@pytest.mark.slow
def test_wrong_skips_stay_rare_when_few_tasks_bring_the_gain():
    """The gain equals the margin and comes from about 6 or 15 of 300 tasks."""
    for expected in (6, 15):
        wrong = 0
        for seed in range(200):
            u = np.random.default_rng([seed, expected]).random(300)
            gain = expected / 300
            table = np.stack([u > 0.1 + gain, (u < gain) | ((u > 0.1 + gain) & (u < 0.7))], axis=1) * 1.0
            wrong += audit(table, margin=gain, seed=seed).decision == "skip"
        assert wrong <= 12  # nominal: 5 of 200
