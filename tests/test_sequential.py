import json
from pathlib import Path

import numpy as np
import pytest
from scenarios import scenario

from orch2act import audit_schedules, audit_simulator, enumerate_sequences, run_census, select_schedule

REFERENCE = json.loads((Path(__file__).parent / "paper_reference.json").read_text())


@pytest.mark.parametrize("i", range(len(REFERENCE)))
def test_matches_the_papers_frozen_code(i):
    d, _, _, _ = scenario(i)
    r, ref = audit_schedules(n_experts=3, deploy_rule="estimate", **d), REFERENCE[i]
    answers = [r.answers[k] for k in ("opportunity", "feedback", "deploy")]
    if r.answers["schedule"] == "yes" and r.bounds["gain_over_best_fixed_low"] < r.margin:
        # Added after the paper: a schedule that gains the margin also shows opportunity.
        assert answers[0] == "yes" and ref["answers"][0] == "unresolved"
        answers[0] = "unresolved"
    if r.verdict == "V1" and r.headroom.high < r.margin:
        # A manager beats what hindsight allows: only possible in inconsistent data like these synthetic draws. The
        # paper's script lets the bound win ("no"); the package reports the contradiction. No configuration of the
        # paper is affected.
        assert answers[2] == "unresolved" and ref["answers"][2] == "no" and r.notes
        answers[2] = "no"
    assert answers == ref["answers"]
    assert r.verdict == ref["verdict"]
    assert r.bounds["gain_over_best_fixed_low"] == pytest.approx(ref["bounds"]["lcb_vs_bf"], abs=1e-9)
    assert r.bounds["feedback_low"] == pytest.approx(ref["bounds"]["lcb_pi_minus_ucb_ol"], abs=1e-9)
    # the paper rounds the normal quantile to 1.96
    normal = 2 * r.remainder.value - r.remainder.low  # the package adds a term for skewed gaps
    assert normal == pytest.approx(ref["bounds"]["remainder_upper"], abs=1e-4)
    assert r.bounds["remainder_high"] >= normal - 1e-12


def test_number_of_differences_from_the_papers_code():
    """The counts in docs/RELIABILITY.md, before any allowance."""
    for rule, counts in (("bound", [1, 0, 4]), ("estimate", [1, 0, 3])):
        got = [0, 0, 0]
        for i, ref in enumerate(REFERENCE):
            a = audit_schedules(n_experts=3, deploy_rule=rule, **scenario(i)[0]).answers
            for j, q in enumerate(("opportunity", "feedback", "deploy")):
                got[j] += a[q] != ref["answers"][j]
        assert got == counts


# ---- the two models of the paper that share best fixed value, hindsight value and manager value (Prop. 3.3)


def alternating(policy, seed):
    """Expert e earns 1 at step e: a schedule collects everything."""
    noise = 0.01 * np.random.default_rng(seed).normal()
    return sum(float(policy(t, None) == t) for t in range(2)) + noise


def coin(policy, seed):
    """Step 1 pays 1/2 whatever the expert; a coin shown afterwards says which expert earns 3/2 at step 2, the other
    loses 1/2: only feedback helps."""
    rng = np.random.default_rng(seed)
    side, noise = int(rng.integers(2)), 0.01 * rng.normal()
    policy(0, None)
    return 0.5 + (1.5 if policy(1, side) == side else -0.5) + noise


SEEDS = dict(selection_seeds=range(300), evaluation_seeds=range(1000, 1600), fresh_seeds=range(5000, 5600))


def test_schedule_model():
    r = audit_simulator(alternating, n_experts=2, horizon=2, margin=0.25, managers={"follow": lambda t, o: t}, **SEEDS)
    assert r.schedule == ["expert_0", "expert_1"]
    assert r.headroom.value == pytest.approx(1, abs=0.01) and r.schedule_gain.value == pytest.approx(1, abs=0.01)
    assert r.answers == {"opportunity": "yes", "schedule": "yes", "feedback": "no", "deploy": "no"}
    assert r.recommendation.startswith("Deploy the schedule expert_0 > expert_1:")


def test_feedback_model():
    r = audit_simulator(
        coin, n_experts=2, horizon=2, margin=0.25, managers={"follow": lambda t, o: 0 if o is None else o}, **SEEDS
    )
    assert r.headroom.value == pytest.approx(1, abs=0.15) and abs(r.schedule_gain.value) < 0.15
    assert r.answers == {"opportunity": "yes", "schedule": "no", "feedback": "yes", "deploy": "yes"}
    assert r.verdict == "V1"
    assert "Feedback is worth" in r.recommendation


def test_without_managers():
    r = audit_simulator(
        coin, n_experts=2, horizon=2, margin=0.25, selection_seeds=range(100), evaluation_seeds=range(100, 300)
    )
    assert r.answers.pop("schedule") == "no" and set(r.answers.values()) == {"unresolved"} and r.verdict is None
    r = audit_simulator(
        alternating, n_experts=2, horizon=2, margin=5, selection_seeds=range(100), evaluation_seeds=range(100, 300)
    )
    assert set(r.answers.values()) == {"no"} and "Deploy the fixed expert" in r.recommendation


def test_sequences_argument_and_order():
    seqs = enumerate_sequences(2, 3)
    assert seqs.shape == (8, 3) and seqs[5].tolist() == [1, 0, 1]
    ev, sel = (
        run_census(lambda p, s: sum(p(t, None) for t in range(3)) + s * 1e-6, seqs, x)
        for x in (range(50), range(50, 100))
    )
    assert select_schedule(sel) == 7
    a = audit_schedules(ev, sel, margin=0.1, n_experts=2)
    perm = np.random.default_rng(0).permutation(8)
    b = audit_schedules(ev[:, perm], sel[:, perm], margin=0.1, sequences=seqs[perm])
    assert a.schedule == b.schedule and a.answers == b.answers and a.bounds == pytest.approx(b.bounds)


def test_summary_and_dict():
    r = audit_schedules(n_experts=3, **scenario(0)[0])
    assert "Can feedback gain the margin" in r.summary()
    json.dumps(r.to_dict())


def test_bad_input():
    d = scenario(0)[0]
    x, y = d["evaluation"], d["selection"]
    for kw, match in [
        (dict(evaluation=x, selection=x, margin=1, n_experts=3), "same data"),
        (dict(evaluation=x, selection=y, margin=0, n_experts=3), "positive"),
        (dict(evaluation=x, selection=y, margin=1), "n_experts"),
        (dict(evaluation=x, selection=y, margin=1, n_experts=2), "power"),
        (dict(evaluation=x[:, 1:], selection=y[:, 1:], margin=1, sequences=enumerate_sequences(3, 3)[1:]), "constant"),
        (dict(evaluation=x, selection=y, margin=1, n_experts=3, managers={"m": np.zeros(5)}), "fresh_fixed"),
        (
            dict(
                evaluation=x,
                selection=y,
                margin=1,
                n_experts=3,
                managers={"m": np.zeros(5)},
                fresh_fixed=np.zeros((6, 3)),
                fresh_schedule=np.zeros(6),
            ),
            "same fresh seeds",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            audit_schedules(**kw)
    with pytest.raises(ValueError, match="distinct"):
        audit_simulator(coin, n_experts=2, horizon=2, margin=1, selection_seeds=range(9), evaluation_seeds=range(9))
