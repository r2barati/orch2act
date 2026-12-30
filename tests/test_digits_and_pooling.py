"""Experts named by digits, both seed sets for opportunity, and the paired or grouped bound for additive rewards."""

import io

import numpy as np
import pandas as pd
import pytest

from orch2act import audit, audit_additive, audit_schedules, enumerate_sequences
from orch2act.sequential import additive_values


def saved(table):
    return pd.read_csv(io.StringIO(table.to_csv(index=False)))


@pytest.mark.parametrize(
    "names", [("1", "2", "3"), ("2", "1", "0"), (3, 1, 2), ("1.0", "2.0", "5.0"), ("01", "02", "7")]
)
def test_choices_from_a_csv_file_are_names(names):
    hard = np.random.default_rng(0).random(300) < 0.5
    R = saved(pd.DataFrame(np.column_stack([~hard, hard, np.full(300, 0.3)]).astype(float), columns=names))
    first, second = int(float(names[0])), int(float(names[1]))
    picks = saved(pd.DataFrame({"pick": np.where(hard, second, first)}))["pick"]
    for choice in (picks, picks.to_numpy(), picks.astype(float)):
        r = audit(R, margin=0.1, routers={"mine": choice})
        assert r.decision == "pursue" and r.routers["mine"].value > 0.4


def test_whole_number_choices_that_name_no_expert_or_two():
    R = pd.DataFrame(np.eye(2)[np.arange(60) % 2], columns=["1", "2"])
    with pytest.raises(ValueError, match="not column labels"):
        audit(R, margin=0.1, routers={"mine": np.arange(60) % 2})
    R.columns = ["1", "01"]
    with pytest.raises(ValueError, match="ambiguous"):
        audit(R, margin=0.1, routers={"mine": np.ones(60, int)})
    R.columns = ["a", "b"]
    assert audit(R, margin=0.1, routers={"mine": np.arange(60) % 2}).decision == "pursue"


def test_costs_follow_the_labels_in_any_order():
    R = pd.DataFrame({2: [1.0, 0] * 50, 1: [0.0, 1] * 50, 0: [0.6] * 100})
    fees = {0: 0, 1: 0, 2: 0.9}
    for R_ in (R, saved(R)):
        for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
            costs = pd.Series({e: fees[e] for e in order})
            assert audit(R_, costs, margin=0.1).utilities == audit(R_, fees, margin=0.1).utilities
    with pytest.raises(ValueError, match="other experts"):
        audit(R.rename(columns={0: 7}), pd.Series([0, 0, 0.9]), margin=0.1)
    named = R.set_axis(["a", "b", "c"], axis=1)  # the default index next to real names is an order
    assert audit(named, pd.Series([0, 0, 0.9]), margin=0.1).best_fixed == "a"


def test_opportunity_uses_both_seed_sets():
    rng, yes = np.random.default_rng(5), {True: 0, False: 0}
    for _ in range(60):
        side = [rng.integers(2, size=n) for n in (300, 500, 1000)]
        sel, ev, fresh = (rng.normal(size=(len(s), 2)) + 0.4 * (np.eye(2)[s] * 2 - 1) for s in side)
        pick = lambda x, s: x[np.arange(len(s)), s]  # noqa: E731
        kw = dict(margin=0.3, n_experts=2, managers={"m": pick(fresh, side[2])}, fresh_fixed=fresh)
        kw["fresh_schedule"] = fresh[:, sel.mean(axis=0).argmax()]
        for paired in yes:
            extra = {"evaluation_managers": {"m": pick(ev, side[1])}} if paired else {}
            r = audit_schedules(ev, sel, **kw, **extra)
            yes[paired] += r.answers["opportunity"] == "yes"
            assert r.answers["feedback"] != "yes" or r.answers["opportunity"] == "yes"
    assert yes[True] >= yes[False]


def regime(rng, n):
    """Three experts and four decisions; the good expert stays with probability 0.8, and the manager follows it."""
    good = np.empty((n, 5), int)
    good[:, 0] = rng.integers(3, size=n)
    for t in range(1, 5):
        good[:, t] = np.where(rng.random(n) < 0.8, good[:, t - 1], rng.integers(3, size=n))
    x = np.eye(3)[good[:, 1:]] + rng.normal(size=(n, 4, 3))
    return x, np.take_along_axis(x, good[:, :4, None], axis=2).sum(axis=(1, 2))


def test_few_schedules_are_compared_one_by_one():
    rng = np.random.default_rng(3)
    (sel, _), (ev, follow) = regime(rng, 400), regime(rng, 400)
    r = audit_additive(ev, sel, margin=1.0, switch_cost=0.1, managers={"m": follow - 0.1})
    J = np.stack([additive_values(ev, s, 0.1) for s in enumerate_sequences(3, 4)], axis=1)
    gain = (follow - 0.1)[:, None] - J
    low = (gain.mean(axis=0) - 1.6448536 * gain.std(axis=0, ddof=1) / 20).min()
    assert r.bounds["feedback_low"] == pytest.approx(low) and r.answers["feedback"] == "yes"
    grouped = audit_additive(ev, sel, margin=1.0, switch_cost=0.1, managers={"m": follow - 0.1}, groups=20)
    assert grouped.bounds["feedback_low"] < low
    assert r.n_fresh == 0 and "81 sequences of 4 decisions, 400 evaluation seeds, also for the managers" in r.summary()


def test_the_number_of_groups_grows_with_the_seeds():
    from orch2act.sequential import _split

    assert [len(_split(n, None)) for n in (6, 60, 1000, 2000, 4000, 9000)] == [3, 5, 5, 10, 20, 20]
