"""Audits without a census: dynamic programming against brute force, and the grouped bound against the truth."""

import numpy as np
import pytest

from orch2act import additive_values, audit_additive, audit_schedules, best_additive_schedule, enumerate_sequences


@pytest.mark.parametrize("seed", range(20))
def test_best_schedule_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    T, K, c = int(rng.integers(1, 6)), int(rng.integers(2, 5)), float(rng.choice([0.0, 0.3, 2.0]))
    x = rng.normal(size=(7, T, K))
    seqs = enumerate_sequences(K, T)
    all_values = np.stack([additive_values(x, s, c) for s in seqs], axis=1)
    value, seq = best_additive_schedule(x, c)
    assert value == pytest.approx(all_values.max(axis=1))
    assert [additive_values(x[i : i + 1], seq[i], c)[0] for i in range(7)] == pytest.approx(value)
    one, plan = best_additive_schedule(x[0], c)
    assert one == pytest.approx(value[0]) and list(plan) == list(seq[0])


def coin_problem(n, rng, T=4, cost=0.0):
    """Each step pays 1 to the expert named by a coin shown after the previous step. Feedback is worth T/2 - 1/2."""
    side = rng.integers(2, size=(n, T))
    x = np.stack([side == 0, side == 1], axis=2) + 0.05 * rng.normal(size=(n, T, 2))
    # the manager sees each coin except the first in time
    side[:, 0] = 0
    return x, sum(x[np.arange(n), t, side[:, t]] for t in range(T)) - cost * (np.diff(side) != 0).sum(axis=1)


def test_agrees_with_the_census_audit():
    rng = np.random.default_rng(1)
    (ev, man), (sel, _) = coin_problem(2000, rng, cost=0.1), coin_problem(1000, rng)
    seqs = enumerate_sequences(2, 4)
    census = lambda x: np.stack([additive_values(x, s, 0.1) for s in seqs], axis=1)
    F = ev.sum(axis=1)
    a = audit_additive(ev, sel, margin=0.2, switch_cost=0.1, managers={"follow": man})
    b = audit_schedules(
        census(ev),
        census(sel),
        margin=0.2,
        n_experts=2,
        managers={"follow": man},
        fresh_fixed=F,
        fresh_schedule=additive_values(ev, [a.experts.index(e) for e in a.schedule], 0.1),
    )
    assert (a.fixed, a.schedule, a.n_sequences) == (b.fixed, b.schedule, 16)
    for key in ("headroom", "remainder", "schedule_gain"):
        x, y = getattr(a, key), getattr(b, key)
        assert (x.value, x.low, x.high) == pytest.approx((y.value, y.low, y.high))
    assert (
        a.answers
        == b.answers
        == {"opportunity": "yes", "schedule": a.answers["schedule"], "feedback": "yes", "deploy": "yes"}
    )
    assert a.verdict == b.verdict == "V1" and a.gains == b.gains


def test_schedule_value_is_not_credited_to_feedback():
    rng = np.random.default_rng(2)
    make = lambda n: np.tile(np.eye(3), (4, 1)) + rng.normal(size=(n, 12, 3))
    ev, sel = make(3000), make(1000)
    plan = np.tile(np.arange(3), 4)
    r = audit_additive(ev, sel, margin=0.5, managers={"same as the schedule": additive_values(ev, plan)})
    assert r.schedule == [f"expert_{i}" for i in plan]
    assert (
        r.answers["opportunity"] == r.answers["schedule"] == "yes"
        and r.answers["feedback"] != "yes"
        and r.answers["deploy"] != "yes"
    )


def test_no_opportunity_and_large_pools():
    rng = np.random.default_rng(3)
    base = np.linspace(1, 0, 10)
    make = lambda n: base + 0.001 * rng.normal(size=(n, 100, 10))
    r = audit_additive(make(200), make(200), margin=5, switch_cost=0.1)
    assert set(r.answers.values()) == {"no"}
    assert r.n_sequences == 10**100 and r.to_dict()["n_sequences"] == "10^100"
    r.summary()


def test_grouped_bound_covers():
    """The lower bound on feedback exceeds the truth in at most about alpha of repeated studies."""
    rng = np.random.default_rng(4)
    above, reps, T, K = 0, 400, 6, 3
    mu = 0.05 * rng.normal(size=(T, K))
    best = best_additive_schedule(mu)[0]
    for _ in range(reps):
        ev = mu + rng.normal(size=(200, T, K))
        manager = ev.sum(axis=1)[:, 0]
        r = audit_additive(ev, mu + rng.normal(size=(50, T, K)), margin=1, managers={"fixed": manager})
        above += r.bounds["feedback_low"] > mu[:, 0].sum() - best
    assert above / reps <= 0.05


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(margin=0), "margin"),
        (dict(groups=1, managers={"m": np.full(100, -99.0)}), "groups"),
        (dict(experts=["a"]), "expert names"),
        (dict(alpha=1), "alpha"),
        (dict(managers={"m": np.zeros(3)}), "one finite value"),
        (dict(switch_cost=-1), "switch_cost"),
    ],
)
def test_errors(change, message):
    rng = np.random.default_rng(5)
    args = dict(margin=1.0) | change
    with pytest.raises(ValueError, match=message):
        audit_additive(rng.normal(size=(100, 3, 2)), rng.normal(size=(100, 3, 2)), **args)


def test_shape_and_data_errors():
    x = np.random.default_rng(6).normal(size=(100, 3, 2))
    for bad, message in ((x[:, :2], "same decisions"), (x, "same data"), (np.where(x > 2, np.nan, x), "missing")):
        with pytest.raises(ValueError, match=message):
            audit_additive(x, bad, margin=1)
    with pytest.raises(ValueError, match="shape"):
        best_additive_schedule([1.0, 2.0])


def test_paired_bound_on_a_census():
    """More power than the paper's rule on the same evidence, and no credit for a schedule's value."""
    rng = np.random.default_rng(7)
    seqs = enumerate_sequences(2, 4)
    census = lambda x: np.stack([additive_values(x, s) for s in seqs], axis=1)
    noisy = lambda n: (lambda x, m: (x + 1.2 * (e := rng.normal(size=(n, 1, 1))), m + 4 * 1.2 * e[:, 0, 0]))(
        *coin_problem(n, rng)
    )
    (ev, ev_man), (sel, _), (fresh, man) = noisy(1000), noisy(1000), noisy(1000)
    kw = dict(margin=1.0, n_experts=2, managers={"follow": man}, fresh_fixed=fresh.sum(axis=1))
    c = census(sel)
    kw["fresh_schedule"] = census(fresh)[:, int(c.mean(axis=0).argmax())]
    paper = audit_schedules(census(ev), c, **kw)
    paired = audit_schedules(census(ev), c, evaluation_managers={"follow": ev_man}, **kw)
    assert paper.bounds["feedback_low"] < paired.bounds["feedback_low"] < 1.5  # exact feedback value: 1.5
    assert paper.answers["feedback"] == "unresolved" and paired.answers["feedback"] == "yes"
    assert {k: v for k, v in paper.answers.items() if k != "feedback"} == {
        k: v for k, v in paired.answers.items() if k != "feedback"
    }
    with pytest.raises(ValueError, match="same managers"):
        audit_schedules(census(ev), c, evaluation_managers={"other": ev_man}, **kw)
    with pytest.raises(ValueError, match="also needs managers"):
        audit_schedules(census(ev), c, margin=1, n_experts=2, evaluation_managers={"follow": ev_man})


def test_long_schedules_are_printed_as_runs(capsys):
    rng = np.random.default_rng(8)
    mean = np.zeros((100, 2))
    mean[:50, 0], mean[50:, 1] = 1, 1
    r = audit_additive(
        mean + rng.normal(size=(200, 100, 2)), mean + rng.normal(size=(200, 100, 2)), margin=5, switch_cost=8
    )
    assert "2^100 sequences" in r.summary() and "expert_0 x50 > expert_1 x50" in capsys.readouterr().out
