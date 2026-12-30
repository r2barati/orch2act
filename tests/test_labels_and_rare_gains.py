"""Cases in which an earlier version answered wrongly or without a warning."""

import numpy as np
import pytest

from orch2act import audit, audit_additive, audit_schedules, audit_simulator, select_schedule

pd = pytest.importorskip("pandas")


# ------------------------------------------------------------------ relative margin


def relative(mu, n, seed, sign):
    rng = np.random.default_rng([seed, n])
    base, side = sign * (rng.random(n) < mu), rng.integers(2, size=n)
    gain = 0.05 * mu * np.where(np.arange(2) == side[:, None], 1, -1)  # a perfect router gains exactly 5%
    return audit(base[:, None] + gain, relative_margin=0.05, routers={"best": side}, seed=seed, n_boot=1000)


@pytest.mark.parametrize("sign", [1, -1])
def test_relative_margin_is_not_treated_as_known(sign):
    # 25% of these audits said "skip" when the estimated margin was used as if it were exact
    out = [relative(0.2, 200, s, sign).decision for s in range(150)]
    assert out.count("skip") <= 12 and out.count("pursue") <= 12


def test_relative_margin_report():
    r = relative(0.8, 400, 0, 1)
    over = r.over_margin["hindsight oracle"]
    assert over.value == pytest.approx(r.headroom.value - r.margin)
    assert r.margin == pytest.approx(0.05 * max(i.value for i in r.utilities.values()))
    assert "0.05 times the value of" in r.explanation
    assert r.to_dict()["over_margin"]["best"]["low"] == r.over_margin["best"].low
    assert audit([[0.0, 1.0], [1.0, 0.5]] * 20, margin=0.1).over_margin == {}


def test_relative_margin_all_decisions():
    rng = np.random.default_rng(0)
    base = rng.normal(5, 0.1, size=(400, 1))
    assert audit(base + [[0.0, -0.01]], relative_margin=0.05).explanation.startswith("Use expert_0")
    side = rng.integers(2, size=400)
    big = base + np.eye(2)[side]
    assert audit(big, relative_margin=0.05, routers={"r": side}).explanation.startswith("Routing pays: r")
    assert "Test a simple router" in audit(big, relative_margin=0.05).explanation
    with pytest.raises(ValueError, match="clearly positive"):
        audit(-big, relative_margin=1.5)
    noise = rng.normal(size=(100, 1)) + 0.3 * np.eye(2)[side[:100]]  # the sign of the best value is unclear
    assert audit(noise, relative_margin=0.05).decision == "unresolved"


# ------------------------------------------------------------------ clusters, notes and input checks


def test_dominant_clusters_do_not_count_fully():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(41), [2000] + [5] * 40)
    x = rng.normal(size=(len(groups), 1)) + [[0.0, -0.01]]
    r = audit(x, margin=0.5, groups=groups)
    assert r.n_groups == 41 and r.n_effective < 2
    assert r.decision == "unresolved" and any("count as 1" in n for n in r.notes)
    mild = np.repeat(np.arange(120), [40] * 20 + [5] * 100)
    r = audit(rng.normal(size=(len(mild), 1)) + [[0.0, -0.01]], margin=0.5, groups=mild)
    assert r.decision == "skip" and any("differ in size" in n for n in r.notes)


def test_minimum_is_named_even_if_unresolved_anyway():
    r = audit(np.random.default_rng(0).normal(size=(20, 2)), margin=0.1)
    assert r.decision == "unresolved" and any("Only 20" in n for n in r.notes)


def test_costs_by_name_and_clear_errors():
    x = np.random.default_rng(0).random((50, 2))
    by_name = audit(x, {"b": 0.1, "a": 0.2}, experts=["a", "b"], margin=1)
    assert by_name.utilities == audit(x, [0.2, 0.1], experts=["a", "b"], margin=1).utilities
    with pytest.raises(ValueError, match="other experts"):
        audit(x, {"a": 1}, experts=["a", "b"])
    with pytest.raises(ValueError, match="dict of name"):
        audit(x, routers=[0] * 50)
    assert isinstance(audit(x, margin=np.float64(1)).to_dict()["margin"], float)


def test_task_numbers_are_noted():
    x = np.column_stack([np.arange(50), np.random.default_rng(0).random(50)])
    assert any("task number" in n for n in audit(x).notes)


def test_small_differences_on_a_large_level_keep_their_width():
    x = 1e6 + 1e-4 * np.random.default_rng(0).normal(size=(200, 2))
    assert audit(x).headroom.high > audit(x).headroom.low


def test_unordered_labels_need_a_partner():
    x = np.random.default_rng(0).random((40, 2))
    late = pd.Series(np.zeros(40, int), index=np.arange(40)[::-1])
    with pytest.raises(ValueError, match="not in order"):
        audit(x, routers={"r": late})
    assert audit(x, routers={"r": late.sort_index()}).routers


# ------------------------------------------------------------------ repeated decisions: rare runs


def rare(n, seed):
    """Runs of a kind that makes up 1% of all; choosing well gains 1 in them, and 0.01 is the margin."""
    rng = np.random.default_rng([seed, n])
    draw = lambda: np.stack([np.zeros(n), 1.02 * (rng.random(n) < 0.01) - 0.02], axis=1)
    return draw(), draw()


@pytest.mark.slow
@pytest.mark.parametrize("n", [100, 1000])
def test_max_gain_guards_a_no(n):
    plain = guarded = 0
    for s in range(60):
        ev, sel = rare(n, s)
        plain += audit_schedules(ev, sel, margin=0.0099, n_experts=2).answers["opportunity"] == "no"
        r = audit_schedules(ev, sel, margin=0.0099, n_experts=2, max_gain=1)
        guarded += r.answers["opportunity"] == "no"
        r = audit_additive(ev[:, None], sel[:, None], margin=0.0099, max_gain=1)
        guarded += r.answers["opportunity"] == "no"
    assert guarded == 0
    assert plain <= (33 if n == 100 else 6)


def test_rare_run_notes():
    rng = np.random.default_rng(0)
    ev, sel = (rng.normal(size=(200, 1)) + [[0.0, -0.1]] for _ in range(2))
    r = audit_schedules(ev, sel, margin=0.5, n_experts=2)
    assert r.answers["opportunity"] == "no" and any("max_gain" in n for n in r.notes)
    r = audit_schedules(ev, sel, margin=0.5, n_experts=2, max_gain=100)
    assert r.answers["opportunity"] == "unresolved" and any("More evaluation seeds" in n for n in r.notes)
    r = audit_schedules(ev, sel, margin=0.5, n_experts=2, max_gain=1)
    assert r.answers["opportunity"] == "no" and not r.notes
    with pytest.raises(ValueError, match="max_gain"):
        audit_schedules(ev, sel, margin=0.5, n_experts=2, max_gain=-1)


# ------------------------------------------------------------------ repeated decisions: labels


def frames(n=60):
    rng = np.random.default_rng(3)
    names = ["a>a", "a>b", "b>a", "b>b"]
    make = lambda i: pd.DataFrame(rng.normal(size=(n, 4)) + [0, 1, 0.2, 0.5], columns=names, index=np.arange(n) + i)
    return make(0), make(1000), make(2000)


def test_labels_are_matched_in_the_census():
    ev, sel, fresh = frames()
    fixed = fresh[["a>a", "b>b"]].set_axis(["a", "b"], axis=1)
    m, em = fresh.max(axis=1), ev.max(axis=1)
    settings = dict(margin=0.1, n_experts=2, experts=["a", "b"])
    kw = dict(managers={"m": m}, fresh_fixed=fixed, fresh_schedule=fresh["a>b"], evaluation_managers={"m": em})
    same = lambda a, b: a.answers == b.answers and a.bounds == pytest.approx(b.bounds)
    want = audit_schedules(ev, sel, **kw, **settings)
    mixed = dict(
        managers={"m": m[::-1]},
        fresh_fixed=fixed[["b", "a"]].sample(frac=1, random_state=0),
        fresh_schedule=fresh["a>b"].sample(frac=1, random_state=1),
        evaluation_managers={"m": em.sample(frac=1, random_state=2)},
    )
    assert same(audit_schedules(ev, sel[sel.columns[::-1]], **mixed, **settings), want)
    with pytest.raises(ValueError, match="different columns"):
        audit_schedules(ev, sel.rename(columns={"a>b": "?"}), margin=1, n_experts=2)
    with pytest.raises(ValueError, match="not the experts"):
        audit_schedules(ev, sel, **{**kw, "fresh_fixed": fixed.rename(columns={"a": "c"})}, **settings)
    with pytest.raises(ValueError, match="row labels"):
        audit_schedules(ev, sel, **{**kw, "managers": {"m": m.set_axis(np.arange(60) + 5)}}, **settings)
    numbered = fixed.set_axis([0, 1], axis=1)[[1, 0]]
    assert same(audit_schedules(ev, sel, **{**kw, "fresh_fixed": numbered}, **settings), want)


def test_unordered_managers_of_an_additive_audit():
    rng = np.random.default_rng(0)
    ev, sel = rng.normal(size=(2, 60, 3, 2))
    with pytest.raises(ValueError, match="not in order"):
        audit_additive(ev, sel, margin=1, managers={"m": pd.Series(np.zeros(60))[::-1]})


# ------------------------------------------------------------------ repeated decisions: other cases


def test_incomplete_list_of_sequences():
    rng = np.random.default_rng(0)
    # A coin decides which constant sequence of two decisions earns 1; the manager sees it.
    census = lambda: np.eye(2)[rng.integers(2, size=200)] + 0.1 * rng.normal(size=(200, 1))
    ev, sel, fresh = census(), census(), census()
    r = audit_schedules(
        ev,
        sel,
        margin=0.3,
        sequences=[[0, 0], [1, 1]],
        managers={"m": fresh.max(axis=1)},
        fresh_fixed=fresh,
        fresh_schedule=fresh[:, select_schedule(sel)],
        evaluation_managers={"m": ev.max(axis=1)},
    )
    assert r.answers["feedback"] == "yes" and not r.all_schedules
    assert "every listed schedule" in r.recommendation and "best listed schedule" in r.summary()
    assert any("2 of the 2^2" in n for n in r.notes)


def test_few_seeds_with_managers_do_not_raise():
    ev, sel = np.random.default_rng(0).normal(size=(2, 24, 3, 2))
    r = audit_additive(ev, sel, margin=1, managers={"m": np.full(24, -99.0)})
    assert set(r.answers.values()) == {"unresolved"}
    with pytest.raises(ValueError, match="groups=50"):
        audit_additive(ev, sel, margin=1, managers={"m": np.full(24, -99.0)}, groups=50)


def test_equal_tables():
    same = np.tile([[1.0, 0.0]], (50, 1))
    assert audit_additive(same[:, None], same[:, None], margin=1).answers["opportunity"] == "no"
    coin = np.random.default_rng(0).integers(2, size=(50, 2)).astype(float)
    assert any("same values" in n for n in audit_schedules(coin, coin, margin=1, n_experts=2).notes)


def test_census_size_and_choices_are_checked():
    seeds = dict(selection_seeds=range(40), evaluation_seeds=range(40, 80), fresh_seeds=range(80, 120))
    run = lambda policy, seed: float(sum(policy(t, None) for t in range(2)))
    with pytest.raises(ValueError, match="audit_additive"):
        audit_simulator(run, n_experts=10, horizon=100, margin=1, **seeds)
    for bad in (2, -1, 0.5, "x", None):
        with pytest.raises(ValueError, match="manager 'm' chose"):
            audit_simulator(run, n_experts=2, horizon=2, margin=1, managers={"m": lambda t, o, b=bad: b}, **seeds)
    with pytest.raises(ValueError, match="dict of name"):
        audit_simulator(run, n_experts=2, horizon=2, margin=1, managers=[len], **seeds)


def test_feedback_yes_names_information_known_before_a_run():
    from orch2act import audit_additive

    rng = np.random.default_rng(0)
    best = rng.integers(0, 2, 400)  # the expert that pays in the whole run, visible before it starts
    R = np.zeros((400, 4, 2))
    R[np.arange(400), :, best] = 1.0
    choice = np.repeat(best[:, None], 4, axis=1)
    value = np.take_along_axis(R, choice[..., None], axis=2).sum(axis=(1, 2))
    r = audit_additive(R[200:], R[:200], managers={"context": value[200:]}, margin=0.5)
    assert r.answers["feedback"] == "yes"
    assert any("before the run" in n for n in r.notes)
