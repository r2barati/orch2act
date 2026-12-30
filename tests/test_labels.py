"""Pandas inputs are matched by label, whatever the order of rows and columns."""

import numpy as np
import pytest

from orch2act import audit

pd = pytest.importorskip("pandas")
RNG = np.random.default_rng(0)
R = pd.DataFrame(RNG.normal(size=(300, 3)), columns=["a", "b", "c"], index=[f"t{i}" for i in range(300)])
C = R - 0.5 + 0.1 * RNG.random((300, 3))
KW = dict(margin=0.05, n_boot=1000)


def test_shuffled_rows_and_columns_change_nothing():
    best = (R - C).idxmax(axis=1)
    group = pd.Series(np.arange(300) // 3, index=R.index)
    value = pd.Series(RNG.normal(size=300), index=R.index)
    mix = lambda x: x.sample(frac=1, random_state=1)
    straight = audit(R, C, routers={"r": best}, router_rewards={"v": value}, groups=group, **KW)
    mixed = audit(
        R, mix(C)[["c", "a", "b"]], routers={"r": mix(best)}, router_rewards={"v": mix(value)}, groups=mix(group), **KW
    )
    assert straight == mixed and straight.routers["r"].value == pytest.approx(straight.headroom.value)
    by_position = audit(R.to_numpy(), C.to_numpy(), experts=list(R), **KW)
    assert by_position.headroom == audit(R, C, **KW).headroom


@pytest.mark.parametrize(
    "change",
    [
        dict(costs=C.reset_index(drop=True)),
        dict(routers={"r": pd.Series(["a"] * 300)}),
        dict(router_rewards={"r": pd.Series(np.zeros(300))}),
        dict(groups=pd.Series(range(300))),
    ],
)
def test_other_labels_are_an_error(change):
    with pytest.raises(ValueError, match="different row labels"):
        audit(R, **KW, **change)


def test_repeated_labels_need_the_same_order():
    twice = pd.concat([R, R])
    assert audit(twice, twice * 0, **KW).n_tasks == 600
    with pytest.raises(ValueError, match="different row labels"):
        audit(twice, (twice * 0).sort_index(), **KW)


def test_costs_per_expert_are_matched_by_name():
    a = audit(R, pd.Series({"c": 3.0, "a": 1.0, "b": 2.0}), **KW)
    assert a.utilities == audit(R, [1.0, 2.0, 3.0], **KW).utilities
    assert a.utilities == audit(R, pd.Series([1.0, 2.0, 3.0]), **KW).utilities
    with pytest.raises(ValueError, match="other experts"):
        audit(R, pd.Series({"x": 1.0, "a": 1.0, "b": 2.0}), **KW)


@pytest.mark.parametrize("columns", [[2, 0, 1], [1, 2, 3], [10, 20, 30]])
def test_integer_column_labels_are_labels(columns):
    x = R.set_axis(columns, axis=1)
    r = audit(x, routers={"o": x.idxmax(axis=1)}, **KW)
    assert r.routers["o"].value == pytest.approx(r.headroom.value)
    with pytest.raises(ValueError, match="column labels"):
        audit(x, routers={"o": np.full(300, 7)}, **KW)


def test_a_saved_index_is_not_an_expert(tmp_path):
    R.reset_index(drop=True).to_csv(tmp_path / "r.csv")
    with pytest.raises(ValueError, match="index_col=0"):
        audit(pd.read_csv(tmp_path / "r.csv"))
    assert audit(pd.read_csv(tmp_path / "r.csv", index_col=0), **KW).experts == ["a", "b", "c"]


def test_group_labels_of_any_type():
    mixed = ["x", 1, 2.5] * 100
    assert audit(R, groups=mixed, **KW).n_groups == 3
    for missing in (None, float("nan")):
        with pytest.raises(ValueError, match="missing labels"):
            audit(R, groups=[missing] + ["x"] * 299, **KW)
