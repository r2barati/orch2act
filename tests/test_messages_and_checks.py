"""Wording that depends on the evidence, contradictions, and input checks."""

import numpy as np
import pytest

from orch2act import audit, audit_additive, audit_schedules, audit_simulator, enumerate_sequences

RNG = np.random.default_rng(0)
TASKS = RNG.random((400, 2))


def test_oneshot_explanations():
    informed = TASKS.argmax(axis=1)
    pursue = audit(TASKS, margin=0.1, routers={"informed": informed})
    assert pursue.decision == "pursue" and "informed gains at least" in pursue.explanation
    failed = audit(TASKS, margin=0.1, routers={"fixed": np.zeros(400, int)})
    assert failed.decision == "unresolved" and "No supplied router" in failed.explanation
    assert "In hindsight there is room" in failed.explanation
    near = audit(TASKS, margin=pursue.headroom.value)
    assert near.decision == "unresolved" and "do not show whether" in near.explanation
    assert "informed" in pursue.summary()


def test_oneshot_reports_contradicting_evidence():
    r = audit(TASKS, margin=0.4, router_rewards={"other runs": TASKS.max(axis=1) + 1})
    assert r.decision == "unresolved" and any("contradict" in n for n in r.notes)
    assert any("exceeds the hindsight oracle" in n for n in r.notes)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(costs=np.zeros(3)), "costs must have shape"),
        (dict(groups=[1, 2]), "one label per task"),
        (dict(groups=np.zeros(400)), "at least two groups"),
        (dict(alpha=0), "alpha"),
        (dict(experts=["a", "a"]), "distinct expert names"),
        (dict(routers={"r": [0]}), "expected 400 choices"),
        (dict(router_rewards={"r": [0.0]}), "expected 400 values"),
        (dict(routers={"r": np.zeros(400, int)}, router_rewards={"r": np.zeros(400)}), "given twice"),
    ],
)
def test_oneshot_errors(change, message):
    with pytest.raises(ValueError, match=message):
        audit(TASKS, **(dict(margin=0.1) | change))


def test_relative_margin_needs_a_nonzero_reference():
    with pytest.raises(ValueError, match="absolute margin"):
        audit(np.tile([[1.0, -1.0], [-1.0, 1.0]], (50, 1)), relative_margin=0.05)


def census(n=300, gain=0.0, seed=1):
    return np.random.default_rng(seed).normal(size=(n, 4)) + np.array([0, gain, 0, 0])


def test_schedule_audit_names_what_the_data_do_not_separate():
    r = audit_schedules(census(seed=3), census(gain=0.1, seed=2), margin=0.1, n_experts=2)
    assert "which the data do not separate" in r.recommendation and r.recommendation.endswith(
        "margin over both is open."
    )


def test_schedule_audit_reports_contradicting_evidence():
    flat = np.random.default_rng(4).normal(size=(300, 1)) + np.zeros((300, 4))
    r = audit_schedules(
        flat,
        flat + 1,
        margin=0.1,
        n_experts=2,
        managers={"impossible": np.ones(300) * 9 + 0.01 * RNG.normal(size=300)},
        fresh_fixed=np.zeros((300, 2)),
        fresh_schedule=np.zeros(300),
    )
    assert r.answers.pop("schedule") == "no"
    assert set(r.answers.values()) == {"unresolved"} and sum("contradicts itself" in n for n in r.notes) == 3


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(n_experts=3), "not a power"),
        (dict(n_experts=None), "give n_experts"),
        (dict(sequences=enumerate_sequences(2, 2)[:3]), "one row per census column"),
        (dict(sequences=[[0, 0], [0, 1], [1, 0], [0, 1]]), "constant sequence of expert 1"),
        (dict(experts=["a", "a"]), "distinct expert names"),
        (dict(schedule=4), "census column"),
        (dict(alpha=2), "alpha"),
        (dict(managers={"m": np.zeros(9)}), "need fresh_fixed"),
        (dict(managers={"m": [0, np.nan]}, fresh_fixed=np.zeros((2, 2)), fresh_schedule=[0, 0]), "fresh outcomes"),
    ],
)
def test_schedule_errors(change, message):
    with pytest.raises(ValueError, match=message):
        audit_schedules(census(), census(seed=2), **(dict(margin=0.1, n_experts=2) | change))


def test_wrong_types_are_named():
    pd = pytest.importorskip("pandas")
    ev, sel = RNG.random((2, 50, 4))
    run = dict(n_experts=2, horizon=1, margin=0.1, selection_seeds=range(5), evaluation_seeds=range(5, 10))
    simulate = lambda policy, seed: float(policy(0, None))
    for call, message in (
        (lambda: audit(TASKS, margin=0.1, groups=[pd.NA] * 400), "missing labels"),
        (lambda: audit(TASKS, margin=True), "margin must be a positive"),
        (lambda: audit(TASKS, margin=0.1, max_gain="1"), "max_gain must be a finite number"),
        (lambda: audit(TASKS, margin=0.1, max_gain=0.1), "1 plus the largest difference in cost"),
        (lambda: audit_schedules(ev, sel, margin=0.1, n_experts=2.0), "n_experts must be a whole number"),
        (lambda: audit_simulator(simulate, **run | {"selection_seeds": 5}), "selection_seeds must be a list or range"),
        (lambda: audit_simulator(simulate, **run | {"horizon": 1.0}), "horizon must be a whole number"),
    ):
        with pytest.raises(ValueError, match=message):
            call()


def test_a_router_that_follows_the_oracle_gets_a_note():
    R = np.random.default_rng(0).normal(size=(200, 3))
    note = lambda c: [n for n in audit(R, margin=0.05, routers={"r": c}).notes if "without seeing the outcomes" in n]
    assert note(R.argmax(axis=1)) and not note(R[:, :2].argmax(axis=1)) and not note(np.zeros(200, dtype=int))


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(cost_weight="1", costs=[1, 2]), "cost_weight must be a finite number"),
        (dict(alpha="0.05"), "alpha must be a number"),
        (dict(n_boot=5000.5), "n_boot must be a whole number"),
    ],
)
def test_settings_of_the_wrong_type(kw, message):
    with pytest.raises(ValueError, match=message):
        audit(np.random.default_rng(0).normal(size=(40, 2)), margin=0.1, **kw)


def test_routers_as_a_table():
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="routers must be a dict"):
        audit(np.random.default_rng(0).normal(size=(40, 2)), margin=0.1, routers=pd.DataFrame({"r": [0] * 40}))


def test_tuples_as_labels():
    R = np.random.default_rng(0).normal(size=(80, 2))
    pairs = [("doc", i // 2) for i in range(80)]
    assert audit(R, margin=0.1, groups=pairs).n_groups == 40


def test_whole_numbers_in_repeated_audits():
    ev, sel = np.random.default_rng(0).normal(size=(2, 60, 4))
    with pytest.raises(ValueError, match="schedule must be a whole number"):
        audit_schedules(ev, sel, margin=1, n_experts=2, schedule=2.7)
    with pytest.raises(ValueError, match="groups must be a whole number"):
        audit_additive(ev.reshape(60, 2, 2), sel.reshape(60, 2, 2), margin=1, groups=2.5)


def test_managers_are_replayed():
    def run(policy, seed):
        side = np.random.default_rng(seed).integers(2)
        policy(0, None)
        return float(policy(1, side) == side)

    kw = dict(n_experts=2, horizon=2, margin=0.1, selection_seeds=range(40), evaluation_seeds=range(40, 80))
    ask = lambda simulate, m: audit_simulator(simulate, fresh_seeds=range(80, 121), managers={"m": m}, **kw).notes
    calls = []
    counts = lambda step, side: calls.append(1) or len(calls) // 2 % 2  # remembers earlier runs
    assert any("reset its memory" in n for n in ask(run, counts))
    assert not any("reset its memory" in n for n in ask(run, lambda step, side: side or 0))
    favors = lambda policy, seed: run(policy, seed) + (policy.__name__ == "record" or policy.__name__ == "choose")
    with pytest.raises(ValueError, match="only through its choices"):
        ask(favors, lambda step, side: side or 0)
