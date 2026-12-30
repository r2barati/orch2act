"""Repeated decisions whose seeds come in clusters, and fresh seeds that were used before."""

import numpy as np
import pytest

from orch2act import additive_values, audit_additive, audit_schedules, audit_simulator, enumerate_sequences

SIZE = 10


def coin(rng, clusters, value, uneven=False):
    """Rows of two experts of which a coin per cluster names the better one; following it gains ``value``."""
    sizes = np.where(np.arange(clusters) % 5 == 0, 2 * SIZE, SIZE) if uneven else np.full(clusters, SIZE)
    label = np.repeat(np.arange(clusters), sizes)
    side = rng.integers(2, size=clusters)[label]
    return 2 * value * np.eye(2)[side] + 0.05 * rng.normal(size=(len(side), 1)), label


def ask(kind, seed, value, use=True, uneven=False):
    rng = np.random.default_rng(seed)
    (ev, a), (sel, _), (fresh, b) = (coin(rng, 60, value, uneven) for _ in range(3))
    if kind == "additive":
        kw = {"clusters": a} if use else {}
        return audit_additive(ev[:, None], sel[:, None], margin=1, managers={"m": ev.max(axis=1)}, **kw)
    kw = dict(managers={"m": fresh.max(axis=1)}, fresh_fixed=fresh, fresh_schedule=fresh[:, sel.mean(axis=0).argmax()])
    if use:
        kw |= dict(clusters=a, fresh_clusters=b)
    return audit_schedules(ev, sel, margin=1, n_experts=2, **kw)


@pytest.mark.parametrize("kind", ["census", "additive"])
@pytest.mark.parametrize("uneven", [False, True])
def test_error_rates_with_clusters(kind, uneven):
    wrong = lambda value, key, answer, use: np.mean(
        [ask(kind, s, value, use, uneven).answers[key] == answer for s in range(100)]
    )
    assert wrong(1.0, "opportunity", "no", False) > 0.15 and wrong(0.999, "deploy", "yes", False) > 0.15
    assert wrong(1.0, "opportunity", "no", True) < 0.09 and wrong(0.999, "deploy", "yes", True) < 0.12
    assert wrong(2.0, "deploy", "yes", True) > 0.9


def test_equal_clusters_are_their_means():
    rng = np.random.default_rng(0)
    x, sel = rng.normal(size=(400, 3, 2)), rng.normal(size=(200, 3, 2))
    seqs = enumerate_sequences(2, 3)
    census = lambda y: np.stack([additive_values(y, s) for s in seqs], axis=1)
    label = rng.permutation(np.repeat(np.arange(40), 10))
    r = audit_schedules(census(x), census(sel), margin=0.3, n_experts=2, clusters=label)
    gap = census(x).max(axis=1) - x[:, :, [r.experts.index(r.fixed)] * 3].diagonal(axis1=1, axis2=2).sum(axis=1)
    assert r.headroom.value == pytest.approx(gap.mean())
    means = np.array([gap[label == c].mean() for c in range(40)])
    assert r.headroom.low == pytest.approx(gap.mean() - 1.95996 * means.std(ddof=1) / 40**0.5, abs=1e-4)
    assert r.n_clusters == {"evaluation": 40} and r.n_evaluation == 400 == r.to_dict()["n_evaluation"]
    assert "Independent clusters: 40 evaluation" in r.summary()
    a = audit_additive(x, sel, margin=0.3, clusters=label)
    assert a.answers == r.answers and a.headroom.high == pytest.approx(r.headroom.high)


def test_few_or_uneven_clusters():
    rng = np.random.default_rng(1)
    ev, sel = rng.normal(size=(300, 1, 2)), rng.normal(size=(300, 1, 2))
    r = audit_additive(ev, sel, margin=9, clusters=np.arange(300) % 20)
    assert set(r.answers.values()) == {"unresolved"} and any("20 independent" in n for n in r.notes)
    r = audit_additive(ev, sel, margin=9, clusters=np.minimum(np.arange(300), 280))
    assert any("count as" in n for n in r.notes)
    # a declared largest gain is checked per run, not per cluster
    assert audit_additive(
        ev, sel, margin=9, clusters=np.minimum(np.arange(300), 280), max_gain=np.ptp(ev, axis=2).max()
    )
    for labels, message in (
        (np.arange(9), "one label per seed"),
        ([None] * 300, "missing"),
        ([1] * 300, "at least two"),
    ):
        with pytest.raises(ValueError, match=message):
            audit_additive(ev, sel, margin=9, clusters=labels)


def test_simulator_clusters():
    def run(policy, seed):
        side = np.random.default_rng(seed // SIZE).integers(2)
        policy(0, None)
        return float(policy(1, side) == side)

    kw = dict(n_experts=2, horizon=2, margin=0.1, managers={"follow": lambda t, o: o or 0})
    sets = dict(selection_seeds=range(400), evaluation_seeds=range(400, 900), fresh_seeds=range(900, 1400))
    r = audit_simulator(run, clusters=lambda s: s // SIZE, **kw, **sets)
    assert r.n_clusters == {"evaluation": 50, "fresh": 50} and r.answers["deploy"] == "yes"
    with pytest.raises(ValueError, match="more than one"):
        audit_simulator(run, clusters=lambda s: s // 300, **kw, **sets)
    with pytest.raises(ValueError, match="function"):
        audit_simulator(run, clusters=[1, 2], **kw, **sets)


@pytest.mark.parametrize("reused", ["selection", "evaluation"])
def test_reused_fresh_seeds_get_a_note(reused):
    rng = np.random.default_rng(2)
    ev, sel, new = (rng.normal(size=(200, 4)) for _ in range(3))
    note = lambda x: [
        n
        for n in audit_schedules(
            ev, sel, margin=1, n_experts=2, managers={"m": x[:, 1]}, fresh_fixed=x[:, [0, 3]], fresh_schedule=x[:, 1]
        ).notes
        if "same values" in n
    ]
    assert not note(new) and f"fresh_fixed and {reused}" in note({"selection": sel, "evaluation": ev}[reused])[0]


def test_labels_of_both_sets():
    rng = np.random.default_rng(3)
    ev, sel, new = (rng.normal(size=(200, 4)) for _ in range(3))
    kw = dict(margin=1, n_experts=2, managers={"m": new[:, 1]}, fresh_fixed=new[:, [0, 3]], fresh_schedule=new[:, 1])
    pairs, notes = np.arange(200) // 2, lambda r: [n for n in r.notes if "cluster labels" in n]
    for one in ("clusters", "fresh_clusters"):
        with pytest.raises(ValueError, match="both clusters and fresh_clusters"):
            audit_schedules(ev, sel, **kw, **{one: pairs})
    assert not notes(audit_schedules(ev, sel, **kw, clusters=pairs, fresh_clusters=pairs + 100))
    assert "50 cluster" in notes(audit_schedules(ev, sel, **kw, clusters=pairs, fresh_clusters=pairs + 50))[0]


def rewards(gain):
    """Two decisions and two experts. Only the schedule 0, 1 gains: ``gain`` per run over always using expert 0."""
    x = np.zeros((len(gain), 2, 2))
    x[:, 0, 1], x[:, 1, 1] = -1, gain
    return x


def total(x):
    return np.stack([additive_values(x, s) for s in enumerate_sequences(2, 2)], axis=1)


def unequal(rng, clusters):
    """Clusters of 1 to 9 runs. The schedule gains 1 in one run of each, so 0.2 per run."""
    label = np.repeat(np.arange(clusters), rng.integers(1, 10, size=clusters))
    return rewards(np.concatenate([[1.0], np.diff(label)])), label


@pytest.mark.parametrize("kind", ["census", "additive"])
def test_error_rates_when_the_gain_depends_on_the_size(kind):
    def answer(seed, margin):
        rng = np.random.default_rng([seed, 7])
        (ev, label), (sel, _) = unequal(rng, 600), unequal(rng, 600)
        if kind == "additive":
            return audit_additive(ev, sel, margin=margin, clusters=label).answers
        return audit_schedules(total(ev), total(sel), margin=margin, n_experts=2, clusters=label).answers

    runs = [answer(s, 0.2) for s in range(150)]
    assert np.mean([a["schedule"] == "yes" for a in runs]) < 0.11
    assert np.mean([a["schedule"] == "no" for a in runs]) < 0.08 > np.mean([a["opportunity"] == "no" for a in runs])
    assert answer(0, 0.1)["schedule"] == "yes" and answer(0, 0.3)["schedule"] == "no"


def test_clusters_of_unequal_size_do_not_depend_on_the_origin():
    rng = np.random.default_rng(5)
    label = np.repeat(np.arange(200), rng.integers(1, 10, size=200))
    level = rng.normal(size=(len(label), 1, 1))
    x, sel = rewards(np.ones(len(label))) + level, rewards(np.ones(500)) + rng.normal(size=(500, 1, 1))
    best = x[:, 0, 0] + x[:, 1, 1]
    kw = dict(margin=0.5, clusters=label)
    for c in (
        audit_additive(x, sel, managers={"m": best}, **kw),
        audit_additive(x + 500, sel, managers={"m": best + 1000}, **kw),
        audit_schedules(total(x), total(sel), n_experts=2, **kw),
    ):
        assert (c.schedule_gain.low, c.schedule_gain.high, c.headroom.high) == pytest.approx((1, 1, 1))
        assert c.answers["schedule"] == "yes" and c.answers["feedback"] == "no"
