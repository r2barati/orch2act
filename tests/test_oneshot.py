import json

import numpy as np
import pytest

from orch2act import audit


def table(n=400, seed=0, gap=0.0):
    """Two experts; each is better by `gap` on a random half of the tasks."""
    rng = np.random.default_rng(seed)
    base, side = rng.normal(0, 1, n), rng.integers(0, 2, n)
    return np.stack([base + gap * (side == 0), base + gap * (side == 1)], axis=1), side


def test_requested_interface(capsys):
    rewards, _ = table(gap=1.0)
    report = audit(rewards=rewards, costs=[0.1, 0.2])
    text = report.summary()
    assert capsys.readouterr().out.strip() == text.strip()
    assert report.decision == "no_margin" and "are ruled out" in text and report.ruled_out == report.headroom.high
    json.dumps(report.to_dict())


def test_values_and_costs():
    R = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    r = audit(R, [0.5, 0.0], cost_weight=1.0, experts=["big", "small"])
    # net utilities: big .5 -.5 .5 .5 ; small 0 1 0 1
    assert r.best_fixed == "small"
    assert r.utilities["big"].value == pytest.approx(0.25)
    assert r.oracle.value == pytest.approx(0.75) and r.headroom.value == pytest.approx(0.25)
    assert r.win_share == {"big": 0.5, "small": 0.5}
    assert r.headroom_lost_without == pytest.approx({"big": 0.25, "small": 0.5})
    assert audit(R, np.tile([0.5, 0.0], (4, 1))).headroom == r.headroom


def test_decisions():
    small, _ = table(gap=0.05)
    assert audit(small, margin=0.5).decision == "skip"
    big, side = table(gap=1.0)
    assert audit(big, margin=0.2).decision == "unresolved"  # hindsight room alone never says "pursue"
    good = audit(big, margin=0.2, routers={"perfect": side, "coin": np.zeros(400, int)})
    assert good.decision == "pursue" and good.routers["perfect"].low >= 0.2 > good.routers["coin"].high
    named = audit(big, margin=0.2, experts=["a", "b"], routers={"perfect": np.array(["a", "b"])[side]})
    assert named.routers["perfect"].value == pytest.approx(good.routers["perfect"].value)


def test_dominant_expert_leaves_nothing():
    base = np.random.default_rng(0).normal(size=(200, 1))
    r = audit(base + [[1.0, 0.0, -1.0]], margin=0.01)
    assert r.headroom.value == pytest.approx(0) == r.headroom.high and r.decision == "skip"


def test_too_few_tasks_never_decides():
    r = audit(np.tile([[1.0, 0.0]], (10, 1)), margin=0.1)
    assert r.decision == "unresolved" and "at least 30" in r.notes[0]
    grouped = audit(np.tile([[1.0, 0.0]], (400, 1)), margin=0.1, groups=np.arange(400) % 8)
    assert grouped.decision == "unresolved" and grouped.n_groups == 8


def test_groups_widen_intervals():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(40), 25)
    side = rng.integers(0, 2, 40)[g]
    lift = rng.exponential(1, 40)[g]
    R = np.stack([lift * (side == 0), lift * (side == 1)], axis=1)
    wide, narrow = audit(R, groups=g).headroom, audit(R).headroom
    assert wide.value == narrow.value and wide.high - wide.low > 2 * (narrow.high - narrow.low)


def test_router_from_other_runs_is_flagged():
    R, _ = table(gap=0.1)
    r = audit(R, margin=0.5, router_rewards={"lucky": R.max(axis=1) + 1})
    assert r.decision == "unresolved" and any("exceeds the hindsight oracle" in n for n in r.notes)


def test_reproducible_and_scale_free():
    R, _ = table(gap=0.5, seed=3)
    a, b = audit(R, margin=0.1), audit(10 * R + 7, margin=1.0)
    assert audit(R, margin=0.1) == a
    assert b.headroom.high == pytest.approx(10 * a.headroom.high) and a.decision == b.decision


def test_dataframe_names():
    pd = pytest.importorskip("pandas")
    R, _ = table()
    assert audit(pd.DataFrame(R, columns=["x", "y"])).experts == ["x", "y"]
    with pytest.raises(ValueError, match="other experts"):
        audit(pd.DataFrame(R, columns=["x", "y"]), pd.DataFrame(R, columns=["x", "z"]))


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(rewards=np.zeros((5, 1))), "two experts"),
        (dict(rewards=[[1, np.nan], [0, 1]]), "missing"),
        (dict(rewards=np.eye(2), margin=0), "positive"),
        (dict(rewards=np.eye(2), margin=1, relative_margin=1), "not both"),
        (dict(rewards=np.eye(2), costs=np.zeros(3)), "costs"),
        (dict(rewards=np.eye(2), experts=["a", "a"]), "distinct"),
        (dict(rewards=np.eye(2), routers={"r": [0, 2]}), "out of range"),
        (dict(rewards=np.eye(2), routers={"r": ["a", "b"]}), "unknown expert"),
    ],
)
def test_bad_input(kw, match):
    with pytest.raises(ValueError, match=match):
        audit(**kw)


@pytest.mark.slow
def test_error_rates():
    """At the boundary, 'skip' and 'pursue' are wrong about as rarely as promised (2.5% each)."""
    reps, n, gap, skip, pursue, cover = 400, 200, 0.6, 0, 0, 0
    true_headroom = gap / 2
    for i in range(reps):
        R, side = table(n=n, seed=i, gap=gap)
        r = audit(R, margin=true_headroom, n_boot=1000, seed=i, routers={"perfect": side})
        wrong_side = r.headroom.high < true_headroom
        skip += wrong_side
        cover += r.headroom.low <= true_headroom <= r.headroom.high
        # the true gain equals the margin, so a margin a hair above it makes any 'yes' false
        pursue += r.routers["perfect"].low >= true_headroom * 1.0001
    assert skip / reps <= 0.05 and pursue / reps <= 0.05 and cover / reps >= 0.93
