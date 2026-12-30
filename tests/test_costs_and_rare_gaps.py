"""Small costs on every task must not hide that the experts disagree on a handful of them."""

import numpy as np
import pytest

from orch2act import audit, audit_schedules
from orch2act.oneshot import _large_swing


def draw(rng, cost, n=500, k=3, share=0.01):
    same = rng.random((n, 1)) >= share
    right = np.where(same, rng.random((n, 1)) < 0.6, rng.random((n, k)) < 0.6)
    return right - cost * rng.exponential(1, (n, k))


def test_size_of_a_rare_gap_with_costs():
    rng = np.random.default_rng(0)
    for scale in (1e-9, 1, 1e9):
        x = scale * draw(rng, 0.01)
        assert 0.9 * scale < _large_swing(x, x[:, 0]) < 1.2 * scale
    assert _large_swing(np.ones((40, 2)), np.ones(40)) == 0


@pytest.mark.slow
@pytest.mark.parametrize("cost, ratio", [(0.01, 1.0), (0.005, 0.8)])
def test_few_wrong_answers_with_costs(cost, ratio):
    big = draw(np.random.default_rng(1), cost, 400_000)
    margin = ratio * (big.max(axis=1).mean() - big.mean(axis=0).max())
    wrong = np.zeros(2)
    for seed in range(100):
        rng = np.random.default_rng(seed)
        a, b = draw(rng, cost), draw(rng, cost)
        wrong += [
            audit(a, margin=margin, seed=seed).decision == "skip",
            audit_schedules(a, b, margin=margin, n_experts=3).answers["opportunity"] == "no",
        ]
    assert (wrong <= 10).all()  # about 45 and 19 when the many small costs set the size


@pytest.mark.slow
def test_a_cheap_router_with_rare_failures():
    """Picking the cheapest expert saves a little on every task and loses 1 on a few."""

    def tasks(rng, n):
        x = np.repeat((rng.random((n, 1)) < 0.6).astype(float), 3, axis=1)
        x = np.where(rng.random((n, 1)) < 0.01, np.column_stack([np.ones(n), rng.random((n, 2)) < 0.3]), x)
        fee = 0.01 * rng.exponential(1, (n, 3))
        return x - fee, fee.argmin(axis=1)

    big, pick = tasks(np.random.default_rng(1), 1_000_000)
    margin = big[np.arange(len(big)), pick].mean() - big.mean(axis=0).max() + 0.0002
    assert margin > 0
    wrong = 0
    for seed in range(100):
        x, pick = tasks(np.random.default_rng(seed), 500)
        wrong += audit(x, margin=margin, routers={"cheapest": pick}, seed=seed).decision == "pursue"
    assert wrong <= 4  # about 8 when the many small costs set the size


def test_note_when_one_outlier_prevents_a_decision():
    rng = np.random.default_rng(3)
    side = rng.integers(2, size=2000)
    x = np.eye(2)[side] + 0.01 * rng.normal(size=(2000, 1))
    note = lambda r: [n for n in r.notes if "Only the allowance" in n]
    for kw in (dict(margin=0.3), dict(relative_margin=0.3)):
        assert audit(x, routers={"r": side}, **kw).decision == "pursue"
        bad = np.column_stack([x, x.min(axis=1)])
        bad[0, 2] = -1000
        r = audit(bad, routers={"r": side}, **kw)
        assert r.decision == "unresolved" and "max_loss" in note(r)[0] and "loss of 999" in note(r)[0]
        assert not note(audit(bad, routers={"r": side}, max_loss=1.1, **kw))
    assert "max_gain" in note(audit(bad, margin=0.9))[0] and not note(audit(x, margin=0.45))
