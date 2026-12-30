"""Limits that rest on tasks the data do not show: many experts or managers, and inputs that would hide a problem."""

import numpy as np
import pytest

from orch2act import audit, audit_additive, audit_schedules, audit_simulator


def alike(k, share, n, seed):
    """Experts with 0/1 rewards that agree, except on a share of the tasks. Returns the best possible gain too."""
    rng = np.random.default_rng([seed, n, k])
    same = rng.random((n, 1)) >= share
    table = np.where(same, rng.random((n, 1)) < 0.6, rng.random((n, k)) < 0.6).astype(float)
    return table, share * (0.4 - 0.4**k)


@pytest.mark.slow
@pytest.mark.parametrize("k, share, n", [(3, 0.2, 30), (10, 0.1, 100), (30, 0.05, 200)])
@pytest.mark.parametrize("most", [None, 1])
def test_skip_holds_with_many_similar_experts(k, share, n, most):
    wrong = 0
    for seed in range(60):
        table, gain = alike(k, share, n, seed)
        wrong += audit(table, margin=gain, max_gain=most, n_boot=1000).decision == "skip"
    assert wrong <= 4  # 2.5% nominal; 30 to 45% if a limit may collapse


def test_no_failure_in_the_table_is_not_a_bound_of_zero():
    table = np.ones((100, 3))
    table[::10, 1:] = 0  # expert 0 never fails here, but the others do
    high = audit(table, margin=0.01).headroom.high
    assert high == pytest.approx(1 - (0.025 / 3) ** (1 / 100))  # the share of tasks that could be missing
    assert audit(table, margin=0.04).decision == "unresolved" and audit(table, margin=0.05).decision == "skip"


def managers(count, share, n, seed):
    rng = np.random.default_rng([seed, n, count])
    side = rng.integers(2, size=n)
    table = np.stack([np.zeros(n), np.where(side == 0, 0.1, -1.0), np.where(side == 1, 0.1, -1.0)], axis=1)
    return table, np.where(rng.random((count, n)) < share, 2 - side, 1 + side), 0.1 * (1 - share) - share


@pytest.mark.slow
@pytest.mark.parametrize("most", [None, 1.1])
def test_pursue_and_yes_hold_with_many_managers(most):
    wrong = np.zeros(2)
    for seed in range(60):
        table, picks, gain = managers(20, 0.023, 200, seed)
        kw = dict(margin=gain + 5e-4, max_loss=most)
        choices = {f"m{i}": p for i, p in enumerate(picks)}
        wrong[0] += audit(table, routers=choices, n_boot=1000, **kw).decision == "pursue"
        value = {name: table[np.arange(200), p] for name, p in choices.items()}
        ev, sel = managers(0, 0, 200, 1000 + seed)[0], managers(0, 0, 200, 5000 + seed)[0]
        r = audit_schedules(ev, sel, n_experts=3, managers=value, fresh_fixed=table, fresh_schedule=table[:, 0], **kw)
        wrong[1] += "yes" in r.answers.values()
    assert wrong.max() <= 4  # 20% without the correction for the number of managers


def test_repeated_decisions_never_report_an_exact_zero_from_a_sample():
    table = np.ones((100, 2))
    table[::10, 1] = 0
    r = audit_schedules(table, table[1:], margin=0.02, n_experts=2)
    assert r.headroom.high == pytest.approx(1 - 0.025 ** (1 / 100)) and r.answers["opportunity"] == "unresolved"
    r = audit_additive(table[:, None], table[1:, None], margin=0.02)
    assert r.headroom.high == pytest.approx(1 - 0.025 ** (1 / 100)) and r.answers["feedback"] == "unresolved"


def test_a_constant_lead_leaves_nothing_to_gain():
    base = np.random.default_rng(0).normal(size=(200, 1))
    assert audit(base + [[1.0, 0.0, -1.0]], margin=1e-6).headroom.high == pytest.approx(0, abs=1e-9)


def test_masked_values_are_missing():
    x = np.ma.masked_equal([[1.0, -999.0], [0.0, 1.0]] * 40, -999.0)
    with pytest.raises(ValueError, match="masked"):
        audit(x, margin=0.1)
    with pytest.raises(ValueError, match="masked"):
        audit_schedules(x, np.ones((40, 2)), margin=0.1, n_experts=2)
    with pytest.raises(ValueError, match="masked"):
        audit_additive(x[:, None], np.ones((40, 1, 2)), margin=0.1)


def test_a_largest_gain_or_loss_below_the_data_is_an_error():
    table, side = np.eye(2)[np.arange(80) % 2], np.arange(80) % 2
    with pytest.raises(ValueError, match="max_gain=0.001 is too small"):
        audit(table, margin=0.1, max_gain=0.001)
    with pytest.raises(ValueError, match="max_loss"):
        audit(table, margin=0.1, max_loss=0.5, routers={"r": 1 - side})
    with pytest.raises(ValueError, match="max_gain"):
        audit_schedules(table, table[1:], margin=0.1, n_experts=2, max_gain=0.5)
    with pytest.raises(ValueError, match="max_loss"):
        audit_additive(table[:, None], table[1:, None], margin=0.1, managers={"m": np.zeros(80)}, max_loss=0.5)


def test_shared_seeds_get_a_note():
    x = np.random.default_rng(0).normal(size=(100, 4))
    fresh = np.random.default_rng(1).normal(size=(100, 4))
    kw = dict(margin=0.1, n_experts=2)
    shared = lambda sel: [n for n in audit_schedules(x, sel, **kw).notes if "share no" in n]
    assert shared(x[::-1]) and shared(np.concatenate([fresh[:50], x[:50]])) and shared(x[:60])
    assert not shared(fresh)
    coins = np.random.default_rng(2).integers(2, size=(2, 100, 4)).astype(float)
    assert not [n for n in audit_schedules(coins[0], coins[1], **kw).notes if "share no" in n]


@pytest.mark.parametrize("bad", ["0.1", None, float("inf"), float("nan"), 0, [0.1, 0.2]])
def test_margins_are_checked(bad):
    x = np.random.default_rng(0).normal(size=(2, 40, 4))
    with pytest.raises(ValueError, match="margin"):
        audit_schedules(x[0], x[1], margin=bad, n_experts=2)
    if bad is not None:
        with pytest.raises(ValueError, match="margin"):
            audit(x[0], margin=bad)


def test_arguments_that_are_easy_to_mix_up():
    x = np.random.default_rng(0).normal(size=(2, 40, 1, 2))
    for managers_ in (None, {"m": x[0].max(axis=2).ravel()}):
        with pytest.raises(ValueError, match="number of seed groups"):
            audit_additive(x[0], x[1], margin=0.1, groups=np.arange(40), managers=managers_)
    with pytest.raises(ValueError, match="whole expert indices"):
        audit_schedules(x[0][:, 0], x[1][:, 0], margin=0.1, sequences=[[0.5], [1]])
    with pytest.raises(ValueError, match="return the value"):
        audit_simulator(
            lambda policy, seed: None,
            n_experts=2,
            horizon=1,
            margin=0.1,
            selection_seeds=[1, 2],
            evaluation_seeds=[3, 4],
        )


def test_long_names_do_not_squeeze_a_plot():
    plt = pytest.importorskip("matplotlib.pyplot")
    side = np.arange(80) % 2
    ax = audit(np.eye(2)[side], margin=0.1, routers={"a router with a very long name " * 3: side}).plot()
    ax.figure.canvas.draw()
    assert ax.get_position().width > 0.5
    plt.close(ax.figure)
