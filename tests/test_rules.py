"""The corrected rules: lower bounds for "deploy", seed minimum, consistent advice, and checks before expensive runs."""

import json

import numpy as np
import pytest

from orch2act import audit, audit_additive, audit_schedules, audit_simulator, enumerate_sequences, select_schedule


def coin_values(n, rng, bonus):
    """Two experts, one decision after a fair coin: the informed manager gains ``bonus`` / 2 over either expert."""
    side = rng.integers(2, size=n)
    x = np.stack([side == 0, side == 1], axis=1) * bonus + rng.normal(size=(n, 1)) * 0.1
    return x, x.max(axis=1)


def coin_audit(rng, gain, rule, n=400):
    (ev, _), (sel, _), (fresh, man) = (coin_values(n, rng, 2 * gain) for _ in range(3))
    s = int(sel.mean(axis=0).argmax())
    return audit_schedules(
        ev,
        sel,
        margin=1.0,
        n_experts=2,
        managers={"m": man},
        fresh_fixed=fresh,
        fresh_schedule=fresh[:, s],
        deploy_rule=rule,
    )


def test_deploy_is_rarely_wrong_just_below_the_margin():
    wrong = {}
    for rule in ("bound", "estimate"):
        rng = np.random.default_rng(1)
        wrong[rule] = np.mean([coin_audit(rng, 0.99, rule).answers["deploy"] == "yes" for _ in range(400)])
    assert wrong["bound"] <= 0.05 and wrong["estimate"] > 0.2


def test_deploy_rules_agree_when_the_gain_is_clear():
    for rule in ("bound", "estimate"):
        r = coin_audit(np.random.default_rng(2), 1.5, rule)
        assert r.answers["deploy"] == "yes" and r.verdict == "V1" and r.bounds["manager_gain_low"] > 1
        assert f"{r.bounds['manager_gain_low']:.4g}" in r.summary()
    assert "estimated gain" in r.recommendation
    with pytest.raises(ValueError, match="deploy_rule"):
        coin_audit(np.random.default_rng(2), 1.5, "other")


def test_additive_audit_uses_the_same_rule():
    rng = np.random.default_rng(3)
    yes = {"bound": 0, "estimate": 0}
    for _ in range(100):
        (ev, man), (sel, _) = coin_values(400, rng, 1.99), coin_values(400, rng, 1.99)
        for rule in yes:
            r = audit_additive(ev[:, None], sel[:, None], margin=1.0, managers={"m": man}, deploy_rule=rule)
            yes[rule] += r.answers["deploy"] == "yes"
    assert yes["bound"] <= 6 and yes["estimate"] > 20


def test_no_answer_from_a_handful_of_seeds():
    x = np.random.default_rng(4).normal(size=(29, 4))
    r = audit_schedules(x, x + 1, margin=100, n_experts=2)
    assert set(r.answers.values()) == {"unresolved"} and "at least 30" in r.notes[-1]
    y = np.random.default_rng(4).normal(size=(3, 5, 2))
    assert set(audit_additive(y, y + 1, margin=100).answers.values()) == {"unresolved"}
    y = np.random.default_rng(4).normal(size=(30, 5, 2))
    assert set(audit_additive(y, y + 1, margin=100).answers.values()) == {"no"}


def test_advice_follows_the_answers_when_only_feedback_is_certified():
    rng = np.random.default_rng(5)
    (ev, ev_man), (sel, _), (fresh, man) = (
        coin_values(4000, rng, 2.2),
        coin_values(400, rng, 2.2),
        coin_values(40, rng, 2.2),
    )
    r = audit_schedules(
        ev,
        sel,
        margin=1.0,
        n_experts=2,
        managers={"m": man},
        fresh_fixed=fresh,
        fresh_schedule=fresh[:, 0],
        evaluation_managers={"m": ev_man},
    )
    assert r.answers["feedback"] == "yes" and r.answers["deploy"] == "unresolved"
    assert (
        r.recommendation.startswith("Build a manager that watches the run") and "until then, deploy" in r.recommendation
    )


def test_simulator_settings_are_checked_before_the_first_run():
    calls = []

    def simulate(policy, seed):
        calls.append(seed)
        return float(policy(0, None))

    base = dict(n_experts=2, horizon=1, margin=1, selection_seeds=range(40), evaluation_seeds=range(40, 60))
    managers = dict(managers={"m": lambda t, o: 0}, fresh_seeds=range(60, 100))
    for change, message in [
        (dict(margin=0), "margin"),
        (dict(alpha=2), "alpha"),
        (dict(deploy_rule="x"), "deploy_rule"),
        (dict(experts=["a"]), "expert names"),
        (dict(paired=True), "needs managers"),
        (dict(n_experts=1), "two experts"),
        (dict(selection_seeds=[0]), "two seeds"),
    ]:
        with pytest.raises(ValueError, match=message):
            audit_simulator(simulate, **(base | change))
    assert not calls
    r = audit_simulator(simulate, paired=True, **(base | managers | dict(evaluation_seeds=range(100, 140))))
    assert calls and any("no width" in n for n in r.notes)


def test_simulator_must_depend_on_the_seed_alone():
    rng = np.random.default_rng(6)
    with pytest.raises(ValueError, match="same policy and seed"):
        audit_simulator(
            lambda p, s: rng.normal(),
            n_experts=2,
            horizon=1,
            margin=1,
            selection_seeds=range(40),
            evaluation_seeds=range(40, 80),
        )


def test_deterministic_problem_with_equal_seed_counts():
    r = audit_simulator(
        lambda p, s: float(sum(p(t, None) == t for t in range(2))),
        n_experts=2,
        horizon=2,
        margin=0.5,
        selection_seeds=range(30),
        evaluation_seeds=range(30, 60),
    )
    assert r.schedule_gain.value == 1 and r.answers["feedback"] == "no"


def test_long_audits_can_be_saved():
    x = np.random.default_rng(7).normal(size=(2, 40, 5000, 10))
    r = audit_additive(x[0], x[1], margin=1)
    assert json.loads(json.dumps(r.to_dict()))["n_sequences"] == "10^5000" and r.n_sequences == 10**5000


def test_more_input_checks():
    x = np.random.default_rng(8).normal(size=(2, 40, 4))
    seqs = enumerate_sequences(2, 2)
    seqs[1, 1] = 2
    with pytest.raises(ValueError, match="from 0 to 1"):
        audit_schedules(x[0], x[1], margin=1, sequences=seqs, n_experts=2)
    with pytest.raises(ValueError, match="switch_cost"):
        audit_additive(x[0][:, None], x[1][:, None], margin=1, switch_cost=float("nan"))
    with pytest.raises(ValueError, match="cost_weight"):
        audit(x[0], x[1], cost_weight=float("nan"))


@pytest.mark.parametrize("clusters", [30, 60])
def test_skip_is_rarely_wrong_with_few_skewed_clusters(clusters):
    """The percentile bootstrap alone said a false "skip" in 12% (30 clusters) and 10% (60) of such audits."""
    rng, reps, wrong = np.random.default_rng(9), 200, 0
    for _ in range(reps):
        side, lift = rng.integers(2, size=clusters), rng.exponential(1, clusters)
        table = np.repeat(np.stack([lift * (side == 0), lift * (side == 1)], axis=1), 5, axis=0)
        r = audit(table, margin=0.5, groups=np.repeat(np.arange(clusters), 5), n_boot=1000)
        wrong += r.decision == "skip"
    assert wrong / reps <= 0.07


def test_large_tables_stay_cheap():
    rng = np.random.default_rng(10)
    big = rng.random((100_000, 5))
    r = audit(big, margin=0.05, routers={"first": np.zeros(100_000, int)})
    exact = (big.max(axis=1) - big[:, 0]).std() / 100_000**0.5
    assert r.headroom.high - r.headroom.low == pytest.approx(2 * 2.24 * exact, rel=0.25)
    wide = rng.random((300, 60))
    r = audit(wide, margin=0.05, routers={str(i): rng.integers(60, size=300) for i in range(5)})
    assert r.headroom.low > 0.05 and all(np.isfinite(i.high) for i in r.routers.values())


def test_adjusted_scores_tighten_the_hindsight_bound():
    """docs/METHOD.md: replacing rewards by their conditional means keeps every value and removes the luck."""
    rng, n, seqs = np.random.default_rng(11), 2000, enumerate_sequences(2, 4)

    def draw():
        # the first expert earns 0.1 more on average; the noise of each expert and step is drawn after the choice
        luck = rng.normal(size=(n, 4, 2))
        mean = np.array([0.1, 0.0])
        total = lambda x: np.stack([x[:, np.arange(4), s].sum(axis=1) for s in seqs], axis=1)
        return total(mean + luck), total(np.broadcast_to(mean, luck.shape))

    (raw, adjusted), (selection, _) = draw(), draw()
    kw = dict(margin=0.2, n_experts=2)
    loose, tight = audit_schedules(raw, selection, **kw), audit_schedules(adjusted, selection, **kw)
    assert loose.answers["feedback"] == "unresolved" and tight.answers["feedback"] == "no"
    assert np.allclose(raw.mean(axis=0), adjusted.mean(axis=0), atol=0.2)


def test_max_gain_guards_against_rare_tasks():
    table = np.zeros((100, 2))
    table[:, 1] = -0.02
    plain, guarded = audit(table, margin=0.01), audit(table, margin=0.01, max_gain=1)
    assert plain.decision == "skip" and "max_gain" in plain.notes[-1]
    assert guarded.decision == "unresolved" and "rare tasks" in guarded.notes[-1]
    assert audit(np.repeat(table, 10, axis=0), margin=0.01, max_gain=1).decision == "skip"
    with pytest.raises(ValueError, match="max_gain"):
        audit(table, margin=0.01, max_gain=float("nan"))


def test_paired_bound_is_valid_and_needs_no_correction_for_many_schedules():
    """Feedback value just below the margin: at most 5% wrong. One clear winner among the schedules is the hard case."""
    rng = np.random.default_rng(8)
    seqs, wrong, runs = enumerate_sequences(2, 4), 0, 400
    for _ in range(runs):
        shared = rng.normal(size=(200, 1))
        J = np.r_[0, -np.ones(15)] + shared + rng.normal(size=(200, 16))
        V = 0.99 + shared[:, 0] + rng.normal(size=200)
        J[np.arange(200), rng.integers(1, 16, size=200)] = V  # some schedule does as well on each seed
        fresh = rng.normal(size=(40, 2))
        selection = rng.normal(size=(40, 16))
        r = audit_schedules(
            J,
            selection,
            margin=1.0,
            sequences=seqs,
            managers={"m": fresh[:, 0] + 1},
            fresh_fixed=fresh,
            fresh_schedule=fresh[:, select_schedule(selection) // 15],
            evaluation_managers={"m": V},
        )
        wrong += r.answers["feedback"] == "yes"
    assert 0.02 * runs <= wrong <= 0.08 * runs  # nominal: 5%


def test_a_certified_feedback_value_implies_an_opportunity():
    """Constant sequences are schedules, so the paired bound over the fixed experts is never the smaller one."""
    rng, seen = np.random.default_rng(9), 0
    for _ in range(60):
        J, fresh = rng.normal(size=(100, 16)), rng.normal(size=(100, 16))  # the same problem on both seed sets
        selection = rng.normal(size=(40, 16))
        r = audit_schedules(
            J,
            selection,
            margin=1.4,
            sequences=enumerate_sequences(2, 4),
            managers={"m": fresh.max(axis=1)},
            fresh_fixed=fresh[:, [0, 15]],
            fresh_schedule=fresh[:, select_schedule(selection)],
            evaluation_managers={"m": J.max(axis=1)},
        )
        assert r.bounds["gain_over_best_fixed_low"] >= r.bounds["feedback_low"]
        if r.answers["feedback"] == "yes":
            assert r.answers["opportunity"] == "yes"
            seen += 1
    assert seen  # the case occurs
