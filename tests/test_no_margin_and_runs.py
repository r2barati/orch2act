"""Safeguards of audits without a margin, the outcomes that a report keeps, and inputs that contradict each other."""

import matplotlib
import numpy as np
import pytest
from scipy.stats import beta

from orch2act import audit, audit_additive, audit_schedules, audit_simulator, run_census, select_schedule

matplotlib.use("Agg")


# ---- no margin declared


def test_few_tasks_rule_out_nothing():
    r = audit(np.column_stack([np.zeros(5), np.full(5, -0.1)]))
    assert r.ruled_out is None and "too few tasks to rule out any gain" in r.explanation
    assert any("Only 5 independent tasks" in n for n in r.notes)
    assert audit(np.eye(2)[np.arange(60) % 2], groups=np.arange(60) // 6).ruled_out is None  # ten clusters


def test_max_gain_never_lowers_what_is_ruled_out_below_its_reserve():
    table = np.column_stack([np.zeros(50), np.full(50, -0.1)])
    table[:2, 1] = 0.5
    r = audit(table, max_gain=1)
    # two gains in 50 tasks: the exact limit on their share covers tasks that the table misses
    assert r.headroom.high < r.ruled_out == pytest.approx(beta.isf(0.0125, 3, 48))
    assert f"{r.ruled_out:.4g}" in r.explanation and r.to_dict()["ruled_out"] == r.ruled_out
    assert any("pass max_gain" in n for n in audit(table).notes)


@pytest.mark.parametrize("n", [5, 10, 30, 50])
def test_ruled_out_holds_with_max_gain(n):
    """Expert B gains 1 on 5% of the tasks and loses 0.1 on the rest, so perfect choice gains 0.05."""
    rng, wrong = np.random.default_rng(n), 0
    for _ in range(300):
        b = np.where(rng.random(n) < 0.05, 1.0, -0.1)
        r = audit(np.column_stack([np.zeros(n), b]), max_gain=1.1, n_boot=200)
        wrong += r.ruled_out is not None and r.ruled_out < 0.05
    assert wrong <= 0.05 * 300


# ---- a single extreme value


def test_an_outlier_is_named_whatever_the_decision():
    table = (np.random.default_rng(0).random((500, 3)) < 0.8).astype(float)
    assert audit(table, margin=0.35).decision == "skip"
    table[123, 1] = 1000
    r = audit(table, margin=0.35)
    assert r.decision == "unresolved" and any("Row 123 alone" in n for n in r.notes)
    r = audit(table, margin=0.35, groups=[f"doc {i // 5}" for i in range(500)])
    assert any("Group doc 24 alone" in n for n in r.notes)


def test_missing_values_are_located():
    table = np.zeros((40, 3))
    table[7, 2] = np.nan
    with pytest.raises(ValueError, match="row 7, column 2"):
        audit(table)


# ---- repeated decisions


def coin(policy, seed):
    side, noise = np.random.default_rng(seed).integers(2), 0.01 * np.random.default_rng(seed + 10**6).normal()
    policy(0, None)
    return float(policy(1, int(side)) == side) + noise


SETS = dict(selection_seeds=range(200), evaluation_seeds=range(200, 400), fresh_seeds=range(400, 600))
FOLLOW = {"follow": lambda step, side: side or 0}


def test_tuple_labels_and_kept_runs():
    calls = []

    def counted(policy, seed):
        calls.append(seed)
        return coin(policy, seed)

    r = audit_simulator(
        counted, n_experts=2, horizon=2, margin=0.1, managers=FOLLOW, clusters=lambda s: ("doc", s // 5), **SETS
    )
    assert r.n_clusters == {"evaluation": 40, "fresh": 40} and "runs" not in r.to_dict() and len(repr(r)) < 5000
    done = len(calls)
    again = audit_schedules(**r.runs, margin=0.1)
    assert again.answers == r.answers and again.bounds == r.bounds
    audit_schedules(**r.runs, margin=0.2, max_gain=2)
    assert len(calls) == done


def test_an_error_after_the_runs_keeps_them():
    with pytest.raises(ValueError, match="max_gain") as error:
        audit_simulator(coin, n_experts=2, horizon=2, margin=0.1, max_gain=0.01, managers=FOLLOW, **SETS)
    assert audit_schedules(**error.value.runs, margin=0.1).answers["opportunity"] == "yes"


def test_the_schedule_must_be_the_selected_one():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(3, 100, 1))
    sel, ev, fresh = np.array([1.0, 0.2, 0.1, 0.0]) + base + 0.1 * rng.normal(size=(3, 100, 4))
    assert select_schedule(sel) == 0
    kw = dict(n_experts=2, margin=0.1, managers={"m": fresh[:, 0] + 1}, fresh_fixed=fresh[:, [0, 3]])
    assert audit_schedules(ev, sel, fresh_schedule=fresh[:, 0], **kw).schedule == ["expert_0"] * 2
    with pytest.raises(ValueError, match="select_schedule"):
        audit_schedules(ev, sel, fresh_schedule=np.full(100, -99.0), **kw)
    order = [1, 0, 2, 3]  # now a sequence that changes the expert is best, and its values can only look implausible
    r = audit_schedules(ev[:, order], sel[:, order], fresh_schedule=np.full(100, -99.0), **kw)
    assert any("more than chance explains" in n for n in r.notes)
    r = audit_schedules(ev[:, order], sel[:, order], fresh_schedule=fresh[:, 0], **kw)
    assert not any("chance explains" in n for n in r.notes)


def test_messages():
    sets = dict(selection_seeds=range(2), evaluation_seeds=range(2, 4))
    for horizon in (40, 3000):
        with pytest.raises(ValueError, match="max_runs"):
            audit_simulator(coin, n_experts=3, horizon=horizon, margin=1, **sets)
    with pytest.raises(ValueError, match="policy"):
        audit_simulator(coin, n_experts=2, horizon=2, margin=1, managers=[len], **SETS)
    with pytest.raises(ValueError, match="at least two seeds"):
        audit_additive(np.zeros((0, 3, 2)), np.zeros((5, 3, 2)), margin=1)


def test_plot_title_fits_a_panel():
    import matplotlib.pyplot as plt

    ev, sel = (run_census(coin, [[0, 0], [0, 1], [1, 0], [1, 1]], range(a, a + 60)) for a in (0, 100))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    ax = audit_schedules(ev, sel, n_experts=2, margin=0.1).plot(axes[1])
    fig.canvas.draw()
    assert ax.title.get_window_extent().width <= 1.05 * ax.get_window_extent().width
    plt.close(fig)
