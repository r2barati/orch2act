"""Rare losses, one test per answer, impossible managers, skewed gains, and settings that do not fit the data."""

import numpy as np
import pandas as pd
import pytest

from orch2act import audit, audit_additive, audit_schedules, audit_simulator


def rare_loss(n, seed, loss=1.0):
    """A manager picks well, except in 1% of the runs, where it loses ``loss``. Its true gain is below 0.015."""
    rng = np.random.default_rng(seed)
    b = np.where(rng.random(n) < 0.5, 0.54, 0.0)
    table = np.stack([np.full(n, 0.5), b], axis=1)
    rare = rng.random(n) < 0.01
    table[rare] = [loss, 0.0]
    return table, np.where(rare, 1, table.argmax(axis=1))


def one_shot(n, seed, **kw):
    table, choice = rare_loss(n, seed)
    return audit(table, routers={"r": choice}, margin=0.015, seed=seed, n_boot=2000, **kw)


def repeated(n, seed, **kw):
    ev, sel = rare_loss(n, [seed, 1])[0], rare_loss(n, [seed, 2])[0]
    fresh, choice = rare_loss(n, [seed, 3])
    value = fresh[np.arange(n), choice]
    plan = sel.mean(axis=0).argmax()
    kw = dict(managers={"m": value}, fresh_fixed=fresh, fresh_schedule=fresh[:, plan], **kw)
    return audit_schedules(ev, sel, margin=0.015, n_experts=2, **kw)


def test_max_loss_keeps_pursue_and_yes_reliable():
    wrong = np.mean([one_shot(200, s, max_loss=1).decision == "pursue" for s in range(150)])
    assert wrong <= 0.03
    wrong = np.mean([repeated(200, s, max_loss=1).answers["deploy"] == "yes" for s in range(300)])
    assert wrong <= 0.03


def test_a_yes_names_the_rare_loss_that_would_change_it():
    side = np.arange(200) % 2
    table = 0.1 * np.eye(2)[side]
    open_, guarded = (audit(table, routers={"r": side}, margin=0.02, max_loss=m) for m in (None, 5))
    assert open_.decision == "pursue" and any("max_loss" in n for n in open_.notes)
    assert guarded.decision == "unresolved" and any("max_loss" in n for n in guarded.notes)
    pair = dict(managers={"m": np.full(200, 0.1)}, fresh_fixed=table, fresh_schedule=table[:, 1])
    open_, guarded = (
        audit_schedules(table, table[1:], margin=0.02, n_experts=2, max_loss=m, **pair) for m in (None, 5)
    )
    assert open_.answers["deploy"] == "yes" and any("max_loss" in n for n in open_.notes)
    assert guarded.answers["deploy"] == "unresolved" and guarded.verdict != "V1" and not guarded.material
    assert any("max_loss" in n for n in guarded.notes)


def test_max_loss_still_allows_a_clear_yes():
    side = np.arange(2000) % 2
    table = np.eye(2)[side]
    assert audit(table[:400], routers={"r": side[:400]}, margin=0.1, max_loss=1).decision == "pursue"
    r = audit_additive(table[:1000, None], table[1000:, None], margin=0.1, managers={"m": np.ones(1000)}, max_loss=1)
    assert r.answers.pop("schedule") == "no" and set(r.answers.values()) == {"yes"}


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf")])
def test_max_loss_is_checked(bad):
    table = np.eye(2)[np.arange(80) % 2]
    with pytest.raises(ValueError, match="max_loss"):
        audit(table, margin=0.1, max_loss=bad)
    with pytest.raises(ValueError, match="max_loss"):
        audit_schedules(table[:40], table[40:] + 1, margin=0.1, n_experts=2, max_loss=bad)


def test_max_loss_needs_the_lower_bound_rule():
    table = np.eye(2)[np.arange(80) % 2]
    with pytest.raises(ValueError, match="deploy_rule"):
        audit_schedules(table[:40], table[40:] + 1, margin=0.1, n_experts=2, max_loss=1, deploy_rule="estimate")


def test_paired_opportunity_is_one_test():
    """A coin before the second decision; always expert 0 is the best fixed expert and the best schedule."""

    def draw(rng, n=400):
        coin = rng.integers(2, size=n)
        J = np.full((n, 4), -50.0)  # sequences 00, 01, 10, 11
        J[:, 0] = 0.0
        J[:, 1] = np.where(coin, 2 * 0.9999, -100.0)
        return J + rng.normal(scale=0.3, size=(n, 1)), coin

    wrong = 0
    for s in range(1500):
        rng = np.random.default_rng(s)
        (ev, ce), (sel, _), (fr, cf) = draw(rng), draw(rng), draw(rng)
        value = lambda J, c: np.where(c, J[:, 1], J[:, 0])
        r = audit_schedules(
            ev,
            sel,
            margin=1,
            n_experts=2,
            managers={"m": value(fr, cf)},
            fresh_fixed=fr[:, [0, 3]],
            fresh_schedule=fr[:, 0],
            evaluation_managers={"m": value(ev, ce)},
        )
        wrong += r.answers["opportunity"] == "yes"
    assert wrong / 1500 <= 0.06


def test_a_manager_above_hindsight_is_an_error():
    rng = np.random.default_rng(0)
    X = rng.random((400, 20, 2))
    with pytest.raises(ValueError, match="switching costs"):
        audit_additive(X[:200], X[200:], margin=3, switch_cost=0.8, managers={"m": X[:200].max(axis=2).sum(axis=1)})
    J, value = X[:, 0], X[:, 0].max(axis=1)
    kw = dict(managers={"m": value[:200]}, fresh_fixed=J[:200], fresh_schedule=J[:200, 0], margin=0.1, n_experts=2)
    with pytest.raises(ValueError, match="hindsight"):
        audit_schedules(J[:200], J[200:], evaluation_managers={"m": value[:200] + 0.1}, **kw)
    audit_schedules(J[:200], J[200:], evaluation_managers={"m": value[:200]}, **kw)


def test_a_no_with_heavy_tails_uses_the_wider_bootstrap_limit():
    rng = np.random.default_rng(1)
    gain = np.where(rng.random(100) < 0.5, np.exp(1.5 * rng.normal(size=100)), 0.0)
    J = np.stack([np.zeros(100), np.where(gain > 0, gain, -99)], axis=1)
    r = audit_schedules(J, J + 1, margin=1, n_experts=2)
    m, se = gain.mean(), gain.std(ddof=1) / 10
    skew = ((gain - m) ** 3).mean() / gain.std() ** 3
    assert r.headroom.high > m + se * (1.96 + skew * (1 + 2 * 1.96**2) / 60) + 0.01
    even = np.where(rng.random(100) < 0.5, 1.0, 0.0)
    J = np.stack([np.zeros(100), 2 * even - 1], axis=1)
    r = audit_schedules(J, J + 1, margin=1, n_experts=2)
    assert r.headroom.high < even.mean() + 0.11


def test_uneven_gains_give_a_note():
    rng = np.random.default_rng(0)
    gain = np.exp(rng.normal(scale=1.5, size=100))
    table = np.stack([np.zeros(100), np.where(rng.random(100) < 0.5, gain, -99)], axis=1)
    assert any("alone carries much of the gain" in n for n in audit(table, margin=20).notes)
    r = audit_schedules(table, table + 1, margin=20, n_experts=2)
    assert r.answers["opportunity"] == "no" and any("few runs" in n for n in r.notes)


def test_few_selection_seeds_give_no_answer():
    noise = np.random.default_rng(0).normal(scale=0.1, size=(203, 1))
    census = np.array([1, 2, 0, 1]) + noise
    r = audit_schedules(census[:200], census[200:], margin=0.2, n_experts=2)
    assert set(r.answers.values()) == {"unresolved"} and any("3 seeds" in n for n in r.notes)


def three_steps(policy, seed):
    return float(sum(policy(t, None) == (seed + t) % 2 for t in range(3)))


@pytest.mark.parametrize("horizon, message", [(2, "horizon is 2"), (4, "3 of the 4 decisions")])
def test_the_horizon_is_checked(horizon, message):
    kw = dict(n_experts=2, margin=0.1, selection_seeds=range(40), evaluation_seeds=range(40, 80))
    with pytest.raises(ValueError, match=message):
        audit_simulator(three_steps, horizon=horizon, **kw)


def test_a_simulator_that_returns_nan_is_named():
    with pytest.raises(ValueError, match="returned nan;"):
        audit_simulator(
            lambda policy, seed: policy(0, None) * float("nan"),
            n_experts=2,
            horizon=1,
            margin=0.1,
            selection_seeds=range(40),
            evaluation_seeds=range(40, 80),
        )


def test_long_plans_are_short_in_text():
    rng = np.random.default_rng(0)
    X = rng.random((80, 100, 10)) + 5 * np.eye(10)[rng.integers(10, size=100)]
    r = audit_additive(X[:40], X[40:], margin=1)
    assert len(r.schedule) == 100 and len(r.recommendation) < 400 and "x1" not in r.recommendation


def test_task_numbers_with_gaps_and_text_columns_are_named():
    rng = np.random.default_rng(0)
    t = pd.DataFrame(rng.random((60, 2)), columns=["a", "b"])
    t.insert(0, "task", np.cumsum(rng.integers(1, 4, 60)))
    assert any("task" in n and "whole number" in n for n in audit(t, margin=0.1).notes)
    t["task"] = [f"q{i}" for i in range(60)]
    with pytest.raises(ValueError, match="column 'task'"):
        audit(t, margin=0.1)
    with pytest.raises(ValueError, match="missing"):
        audit(pd.DataFrame({"a": pd.array([1, pd.NA, 2]), "b": [1, 2, 3]}), margin=0.1)


def test_whole_float_choices_are_accepted():
    table = np.random.default_rng(0).random((60, 2))
    r = audit(table, routers={"r": table.argmax(axis=1).astype(float)}, margin=0.1)
    assert r.routers["r"].value == pytest.approx(r.headroom.value)
