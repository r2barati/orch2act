"""Repeated decisions: does observing the system while it runs add value over a schedule fixed in advance?

Implements the Orch2Act decision rules of the paper (Section 5.1). Let

    B  = value of a fixed expert,  S = value of a schedule (a sequence chosen before the run),
    U  = value of the best sequence of each seed, chosen in hindsight,
    V* = value of the best manager that observes the run,

on a common margin m. Four questions are answered yes / no / unresolved:

    opportunity  can any manager gain at least m over the best fixed expert?
    schedule     can any schedule gain at least m over the best fixed expert, without observing the run?
    feedback     can any manager gain at least m over the best schedule?
    deploy       can a manager gain at least m over the selected fixed expert and the selected schedule?

The paper has no rule for the second question; its rule here was added after acceptance.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student

from .oneshot import (
    UNEVEN_SIZES,
    Interval,
    _after_loss,
    _Bootstrap,
    _check_level,
    _check_margin,
    _check_reach,
    _check_seen,
    _check_whole,
    _group_codes,
    _is_number,
    _is_pandas,
    _large_swing,
    _numbers,
    _pair,
    _Rows,
    _share,
    _shortfall,
    _uneven,
    _unseen,
)

MIN_SEEDS = 30  # below this, normal intervals cannot support an answer
MAX_LISTED = 1000  # up to this many schedules, audits of additive rewards compare a manager with each

YES, NO, UNRESOLVED = "yes", "no", "unresolved"
QUESTIONS = {
    "opportunity": "Can orchestration gain the margin over the best fixed expert?",
    "schedule": "Can a schedule fixed in advance gain the margin over it, without feedback?",
    "feedback": "Can feedback gain the margin over the best schedule?",
    "deploy": "Can a manager gain the margin over the selected expert and schedule?",
}
LISTED = {
    "schedule": "Can a listed schedule gain the margin over it, without feedback?",
    "feedback": "Can feedback gain the margin over the best listed schedule?",
}


class _Units:
    """The independent units of a seed set: its clusters, or the seeds themselves."""

    def __init__(self, labels, n, name="clusters"):
        self.order, self.count, self.effective, self.word = None, n, float(n), "seeds"
        if labels is None:
            return
        codes, self.word = _group_codes(labels, n, name, "seed"), "clusters"
        sizes = np.bincount(codes)
        self.order, self.starts = np.argsort(codes, kind="stable"), np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.count, self.effective = len(sizes), float(n**2 / (sizes**2).sum())
        self.scale = self.count / n
        if self.count < 2:
            raise ValueError(f"at least two {name} are needed")

    def __call__(self, x):
        """One row per unit. Their mean is the mean over seeds; their spread is that of a mean over clusters.

        A cluster counts by its deviation from the mean, ``sum - mean * size``, so its size alone does not matter and a
        constant added to all values changes no interval. The map is linear: it can come before or after differences.
        """
        if self.order is None:
            return x
        mean = x.mean(axis=0)
        return mean + np.add.reduceat((x - mean)[self.order], self.starts, axis=0) * self.scale

    def reach(self, rewards, max_gain, steps=1, fees=0.0):
        """Largest gain in one run if it is known, else infinite: the caller's limit, or right-or-wrong ``rewards``."""
        if self.effective < self.count * (1 - 1e-12):
            return math.inf
        pair = _pair(rewards) if max_gain is None else None
        if pair is None:
            return math.inf if max_gain is None else max_gain
        return steps * (pair[1] - pair[0]) + fees

    def note(self):
        return (
            [
                f"The {self.count} clusters differ in size and count as {self.effective:.0f} equal ones; with skewed "
                "effects the error rate can then exceed the nominal one."
            ]
            if self.effective < UNEVEN_SIZES * self.count
            else []
        )


def enumerate_sequences(n_experts, horizon) -> np.ndarray:
    """All ``n_experts ** horizon`` sequences; row i holds the base-``n_experts`` digits of i.

    >>> enumerate_sequences(2, 2).tolist()
    [[0, 0], [0, 1], [1, 0], [1, 1]]
    """
    return np.array(list(itertools.product(range(n_experts), repeat=horizon)), dtype=int)


def select_schedule(census) -> int:
    """Column of the best mean value (the first one on ties).

    >>> select_schedule([[0.0, 2.0, 1.0], [1.0, 2.0, 1.0]])
    1
    """
    return int(np.asarray(census, dtype=float).mean(axis=0).argmax())


def _mean_se(x, axis=0):
    x = np.asarray(x, dtype=float)
    return x.mean(axis=axis), x.std(axis=axis, ddof=1) / math.sqrt(x.shape[axis])


def _holm(p, alpha):
    """Holm step-down rejections for a dict name -> p-value."""
    out, going = {}, True
    for i, key in enumerate(sorted(p, key=p.get)):
        going = going and p[key] <= alpha / (len(p) - i)
        out[key] = going
    return out


def _plan(schedule) -> str:
    """Text of a schedule; long ones merge runs of the same expert."""
    if len(schedule) <= 8:
        return " > ".join(schedule)
    runs = [(e, len(list(run))) for e, run in itertools.groupby(schedule)]
    text = [f"{e} x{k}" if k > 1 else e for e, k in runs]
    if len(text) <= 12:
        return " > ".join(text)
    return " > ".join(text[:4]) + f" > ... > {text[-1]} ({len(runs) - 1} switches; see .schedule)"


@dataclass(frozen=True)
class ScheduleReport:
    """Result of :func:`audit_schedules`.

    ``answers`` maps opportunity / schedule / feedback / deploy to yes, no or unresolved. ``verdict`` is the paper's
    code for the managers' gains over the selected fixed expert *and* schedule: V1 a gain shown to be at least the
    margin; V2 a significant gain not shown to reach it; V3 a gain of the margin excluded for every manager; V4 none of
    these; None without managers.
    """

    experts: list[str]
    horizon: int
    n_sequences: int
    n_evaluation: int
    n_fresh: int
    margin: float
    fixed: str
    schedule: list[str]
    fixed_value: float
    schedule_gain: Interval
    headroom: Interval
    remainder: Interval
    gains: dict[str, dict[str, Interval]]
    bounds: dict[str, float]
    answers: dict[str, str]
    verdict: str | None
    material: list[str]
    confidence: float
    deploy_rule: str = "bound"
    notes: list[str] = field(default_factory=list)
    all_schedules: bool = True  # False if the census lists only some of the possible sequences
    n_clusters: dict[str, int] | None = None  # independent clusters of evaluation and fresh seeds, if given
    runs: dict | None = field(default=None, repr=False, compare=False)  # the outcomes, from audit_simulator only

    @property
    def recommendation(self) -> str:
        a = self.answers
        every = "every schedule" if self.all_schedules else "every listed schedule"
        plan = _plan(self.schedule)
        if len(set(self.schedule)) == 1 and self.schedule[0] == self.fixed or self.schedule_gain.high < 0:
            simple = f"the fixed expert {self.fixed}"
        elif self.schedule_gain.low > 0:
            simple = f"the schedule {plan}"
        else:
            simple = f"the fixed expert {self.fixed} or the schedule {plan}, which the data do not separate"
        if a["opportunity"] == NO:
            return f"Deploy the fixed expert {self.fixed}: no manager can gain the margin."
        if a["deploy"] == NO:
            return f"Deploy {simple}: no manager can gain the margin over both."
        if a["deploy"] == YES:
            who = ", ".join(self.material)
            src = (
                f"Feedback is worth at least the margin over {every}."
                if a["feedback"] == YES
                else "Whether the gain needs feedback is open: a better schedule might match it."
            )
            if self.deploy_rule == "estimate":
                return f"Deploy a manager whose estimated gain reaches the margin ({who}). {src}"
            return f"Deploy a manager that gains at least the margin ({who}). {src}"
        if a["feedback"] == YES:
            return (
                f"Build a manager that watches the run: feedback is worth at least the margin over {every}. "
                "No supplied manager is shown to gain it over the selected expert and schedule; until then, "
                f"deploy {simple}."
            )
        return f"Deploy {simple}. Whether a manager could gain the margin over both is open."

    def summary(self) -> str:
        """Print the report and return it as text."""
        rows = [("selected schedule", self.schedule_gain), ("hindsight bound", self.headroom)]
        w = max(len(x) for x in [*self.gains, *(r[0] for r in rows)])
        count = self.n_sequences if self.n_sequences < 10**6 else f"{len(self.experts)}^{self.horizon}"
        seeds = f"{self.n_evaluation} evaluation and {self.n_fresh} fresh seeds"
        if self.gains and not self.n_fresh:
            seeds = f"{self.n_evaluation} evaluation seeds, also for the managers"
        out = [
            f"Orch2Act schedule audit: {count} sequences of {self.horizon} decisions, "
            f"{seeds}, margin {self.margin:.4g}",
            *(
                [f"Independent clusters: {', '.join(f'{n} {k}' for k, n in self.n_clusters.items())}"]
                if self.n_clusters
                else []
            ),
            "",
            f"Selected fixed expert: {self.fixed} (value {self.fixed_value:.4g})",
            f"Selected schedule:     {_plan(self.schedule)}",
            "",
            "Gain over the selected fixed expert",
        ]
        out += [f"  {n:<{w}}  {i}" for n, i in rows]
        for g, d in self.gains.items():
            out.append(f"  {g:<{w}}  {d['fixed']}   over the schedule: {d['schedule']}")
        if "manager_gain_low" in self.bounds:
            low = self.bounds["manager_gain_low"]
            out.append(f"  Best lower bound on a manager's gain over both: {low:.4g}")
        out.append("")
        ask = QUESTIONS if self.all_schedules else {**QUESTIONS, **LISTED}
        qw = max(map(len, ask.values()))
        out += [f"{q:<{qw}}  {self.answers[k].upper()}" for k, q in ask.items()]
        out += ["", self.recommendation] + [f"Note: {n}" for n in self.notes]
        text = "\n".join(out)
        print(text)
        return text

    def to_dict(self) -> dict:
        """Plain Python values, ready for ``json.dump``."""
        iv = lambda i: {"value": i.value, "low": i.low, "high": i.high}
        return {
            "kind": "schedules",
            "experts": self.experts,
            "horizon": self.horizon,
            "n_sequences": self.n_sequences if self.n_sequences < 2**63 else f"{len(self.experts)}^{self.horizon}",
            "all_schedules": self.all_schedules,
            "n_evaluation": self.n_evaluation,
            "n_fresh": self.n_fresh,
            "n_clusters": self.n_clusters,
            "margin": self.margin,
            "fixed": self.fixed,
            "schedule": self.schedule,
            "fixed_value": self.fixed_value,
            "schedule_gain": iv(self.schedule_gain),
            "headroom": iv(self.headroom),
            "remainder": iv(self.remainder),
            "gains": {g: {c: iv(i) for c, i in d.items()} for g, d in self.gains.items()},
            "bounds": self.bounds,
            "answers": self.answers,
            "verdict": self.verdict,
            "material": self.material,
            "deploy_rule": self.deploy_rule,
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "notes": self.notes,
        }

    def plot(self, ax=None):
        """Gains over the selected fixed expert with their intervals and the margin. Needs matplotlib."""
        from .plotting import plot_schedules

        return plot_schedules(self, ax)


def audit_schedules(
    evaluation,
    selection,
    *,
    margin,
    n_experts=None,
    sequences=None,
    managers=None,
    fresh_fixed=None,
    fresh_schedule=None,
    evaluation_managers=None,
    clusters=None,
    fresh_clusters=None,
    fixed=None,
    schedule=None,
    experts=None,
    max_gain=None,
    max_loss=None,
    alpha=0.05,
    deploy_rule="bound",
) -> ScheduleReport:
    """Audit repeated decisions from a census of expert sequences.

    Parameters
    ----------
    evaluation, selection : arrays, shape (seeds, sequences)
        Value of every sequence on two disjoint seed sets. Each entry must be a complete run of that sequence from
        the same initial state and seed. The expert and schedule are chosen on ``selection`` only.
    margin : float
        Smallest gain that would matter, declared in advance.
    n_experts : int
        Columns are then in the order of :func:`enumerate_sequences`. Alternatively give ``sequences``.
    sequences : int array, shape (sequences, decisions), optional
        The sequence of each column. It must hold every schedule in the class you want to speak about, including
        each constant one. If some possible sequences are missing, the answers hold for the listed ones only.
    managers : dict of name -> array, shape (fresh seeds,), optional
        Value of each manager on fresh seeds, used neither to train or choose a manager nor to select the expert and
        schedule. They may be the evaluation seeds if no manager was trained or chosen on those.
    fresh_fixed : array, shape (fresh seeds, experts)
        Value of every fixed expert on the same fresh seeds, in the same order.
    fresh_schedule : array, shape (fresh seeds,)
        Value of the selected schedule on the same fresh seeds. :func:`select_schedule` applied to ``selection`` gives
        its column in the census. If it is a constant sequence, its values must equal those of that expert.
    evaluation_managers : dict of name -> array, shape (evaluation seeds,), optional
        Value of the same managers on the evaluation seeds. If given, "feedback: yes" uses the paired bound instead of
        the paper's rule: a manager's smallest lower bound over all schedules on the same seeds. It has more power.
        "Opportunity: yes" then compares the managers with every fixed expert on the evaluation and fresh seeds
        together. Decide on it before you see results. A value above the best sequence of its seed is an error.
    clusters, fresh_clusters : one label per evaluation or fresh seed, optional
        Which seeds belong together, such as questions on one document or runs on one repository. Without it, every
        seed counts as independent, and related ones make the answers look far surer than they are. Whole clusters are
        then the units, weighted by size. No cluster may appear in more than one of the seed sets.
    fixed, schedule : int, optional
        Override the selected expert index and schedule column, if you deploy others chosen without evaluation data.
    experts : list of str, optional
        Names of the experts. By default expert_0, expert_1, ...
    max_gain : float, optional
        Largest gain that choosing well can bring in a single run. If given, a "no" must also hold when a kind of run is
        missing from the evaluation seeds by chance. Recommended when rare runs could matter, and if only a few runs
        show a gain.
    max_loss : float, optional
        Largest amount that a manager can lose against a fixed expert or schedule in a single run. If given, a "yes"
        must also hold when a kind of run on which the manager fails is missing from the seeds by chance. Recommended
        when rare failures could matter.
    alpha : float
        Error level. Intervals have confidence 1 - alpha. Each "yes" and each "no" rule holds at level alpha on its own;
        no correction is made for asking four questions. "Opportunity: yes" can come from a manager or from the
        schedule, each at level alpha. If both gain almost the margin, it can be wrong in up to 2 alpha of the audits.
    deploy_rule : "bound" or "estimate"
        ``bound``: "deploy: yes" needs simultaneous lower bounds on a manager's gain over both comparators to reach the
        margin. ``estimate``: a significant gain (Holm) *estimated* at or above the margin is enough, the rule in the
        submitted version of the paper. When the true gain is just below the margin, that rule is wrong up to half the
        time.

    Notes
    -----
    Rows of pandas inputs that share seeds are matched by their index, and columns by their labels. Different sets of
    labels are an error. Arrays are matched by position.

    Intervals and tests are large-sample normal ones, as in the paper. The upper limits behind a "no" also have a term
    for skewed gaps and are never below a studentized bootstrap limit, because gains that come from few runs would
    otherwise be underestimated. With fewer than 30 seeds in a set every answer is "unresolved". If a "yes" rule
    contradicts the hindsight bound, the answer is "unresolved" with a note; the paper's script lets the bound win. This
    happens only in inconsistent data.

    "Schedule: yes" needs paired lower limits on the selected schedule's gain over every expert to reach the margin.
    "Schedule: no" needs every schedule's paired upper limit over the selected expert to stay below it. Neither needs a
    correction for the number of comparisons, because the limit for the best expert or schedule must hold anyway. A
    schedule that gains the margin also answers "opportunity" with yes, as a manager may follow it.

    Examples
    --------
    Two experts, two decisions: each expert earns 1 at one of them, so a schedule collects everything.

    >>> import numpy as np
    >>> noise = np.random.default_rng(0).normal(scale=0.1, size=(2, 200, 1))
    >>> census = np.array([1, 2, 0, 1]) + noise            # sequences 00, 01, 10, 11
    >>> report = audit_schedules(census[0], census[1], margin=0.2, n_experts=2)
    >>> report.schedule, report.answers["feedback"]
    (['expert_0', 'expert_1'], 'no')
    """
    _check_settings(alpha, deploy_rule, max_gain, max_loss)
    if _is_pandas(evaluation) and _is_pandas(selection):
        evaluation = _in_order(evaluation, list(range(evaluation.shape[1])))
        selection = _in_order(selection, list(evaluation.columns), "selection and evaluation have different columns")
    rows, fresh_rows = _Rows(), _Rows()
    J, Js = _numbers(rows.align(evaluation, "evaluation"), "evaluation"), _numbers(selection, "selection")
    if J.ndim != 2 or Js.ndim != 2 or J.shape[1] != Js.shape[1]:
        raise ValueError("evaluation and selection must be (seeds, sequences) arrays with the same columns")
    if min(len(J), len(Js)) < 2:
        raise ValueError("at least two seeds are needed in each set")
    if not (np.isfinite(J).all() and np.isfinite(Js).all()):
        raise ValueError("the census contains missing or infinite values")
    constant = not (np.ptp(J, axis=0).any() or np.ptp(Js, axis=0).any())  # no randomness: the sets may be equal
    notes = [] if constant else _same_data(J, Js)
    _check_margin("margin", margin)
    n_seq = J.shape[1]
    if n_experts is not None and (isinstance(n_experts, bool) or not isinstance(n_experts, (int, np.integer))):
        raise ValueError(f"n_experts must be a whole number, got {n_experts!r}")
    if sequences is None:
        if n_experts is None or n_experts < 2:
            raise ValueError("give n_experts (at least 2) or sequences")
        horizon = round(math.log(n_seq, n_experts))
        if n_experts**horizon != n_seq:
            raise ValueError(f"{n_seq} columns is not a power of n_experts={n_experts}; pass sequences")
        seqs = enumerate_sequences(n_experts, horizon)
    else:
        seqs = np.asarray(sequences)
        if seqs.dtype.kind not in "iu" and not (seqs.dtype.kind == "f" and (seqs == np.floor(seqs)).all()):
            raise ValueError("sequences must hold whole expert indices")
        seqs = seqs.astype(int)
        if seqs.ndim != 2 or len(seqs) != n_seq:
            raise ValueError("sequences needs one row per census column")
        n_experts = n_experts or int(seqs.max()) + 1
        if seqs.min() < 0 or seqs.max() >= n_experts:
            raise ValueError(f"sequences must hold expert indices from 0 to {n_experts - 1}")
        horizon = seqs.shape[1]
    const = []
    for e in range(n_experts):
        hit = np.flatnonzero((seqs == e).all(axis=1))
        if not len(hit):
            raise ValueError(f"the constant sequence of expert {e} is missing")
        const.append(int(hit[0]))
    names = _names(experts, n_experts)
    listed = len({tuple(q) for q in seqs.tolist()})
    complete = listed == n_experts**horizon
    if not complete:
        notes.append(
            f"The census lists {listed} of the {n_experts}^{horizon} possible sequences. The answers on feedback hold "
            "for the listed ones; another schedule could match a manager."
        )

    for name, x in (("fixed", fixed), ("schedule", schedule)):
        if x is not None:
            _check_whole(name, x, 0)
    e_hat = int(Js[:, const].mean(axis=0).argmax()) if fixed is None else int(fixed)
    s_hat = select_schedule(Js) if schedule is None else int(schedule)
    if not (e_hat < n_experts and s_hat < n_seq):
        raise ValueError("fixed must be an expert index and schedule a census column")
    top, n_evaluation = J.max(axis=1), len(J)  # hindsight chooses per run, before runs are combined into clusters
    if max_gain is not None:
        _check_seen("max_gain", max_gain, top - np.minimum(J[:, const[e_hat]], J[:, s_hat]), "gain")
    unit = _Units(None if clusters is None else rows.align(clusters, "clusters"), len(J))
    raw, J, U = J, unit(J), unit(top)
    B, S = J[:, const[e_hat]], J[:, s_hat]
    headroom, remainder, spare_gain = _no_gaps(U, B, S, J[:, const], alpha, max_gain, unit.reach(raw, max_gain))
    sched_gain = _interval(S - B, alpha)
    means, ses = _mean_se(J)
    best_schedule_high = float((means + norm.isf(alpha / 2 / n_seq) * ses).max())
    bounds = {
        "headroom_high": headroom.high,
        "remainder_high": remainder.high,
        "best_schedule_high": best_schedule_high,
        "schedule_gain_low": _schedule_low(S, J[:, const], B, alpha, max_loss),
        "best_schedule_gain_high": _schedules_high(J, B, J[:, const], alpha, max_gain),
    }
    gains, verdict, material, n_fresh, fresh_unit = {}, None, [], 0, None
    opp_yes = fb_yes = False
    lost, uneven = {"schedule": len(J)}, [S - B]

    _check_managers(managers, "managers")
    _check_managers(evaluation_managers, "evaluation_managers")
    if managers is not None and len(managers):
        if fresh_fixed is None or fresh_schedule is None:
            raise ValueError("managers need fresh_fixed and fresh_schedule on the same fresh seeds")
        if _is_pandas(fresh_fixed) and fresh_fixed.ndim == 2:
            fresh_fixed = _in_order(fresh_fixed, names, "the columns of fresh_fixed are not the experts", True)
        F = _numbers(fresh_rows.align(fresh_fixed, "fresh_fixed"), "fresh_fixed")
        FS = _numbers(fresh_rows.align(fresh_schedule, "fresh_schedule"), "fresh_schedule")
        G = {str(k): _numbers(fresh_rows.align(v, f"manager {k!r}"), f"manager {k!r}") for k, v in managers.items()}
        n_fresh = len(FS)
        if n_fresh < 2 or F.shape != (n_fresh, n_experts) or any(g.shape != (n_fresh,) for g in G.values()):
            raise ValueError("managers, fresh_fixed and fresh_schedule must cover the same fresh seeds")
        if not (np.isfinite(F).all() and np.isfinite(FS).all() and all(np.isfinite(g).all() for g in G.values())):
            raise ValueError("fresh outcomes contain missing or infinite values")
        for name, other in (("evaluation", raw), ("selection", Js)):
            notes += _shared_seeds(
                F,
                other[:, const],
                f"fresh_fixed and {name}",
                "If they are the same seeds, the answers on managers hold only if none was trained or chosen on them.",
            )
        n_man = len(G)
        _check_losses(G, F[:, e_hat], FS, deploy_rule, max_loss)
        if (clusters is None) != (fresh_clusters is None):
            raise ValueError("with managers, give both clusters and fresh_clusters, one label per seed of each set")
        labels = None if fresh_clusters is None else fresh_rows.align(fresh_clusters, "fresh_clusters")
        fresh_unit = _Units(labels, n_fresh, "fresh_clusters")
        both = set() if labels is None else set(clusters) & set(labels)
        if both:
            notes.append(
                f"{len(both)} cluster labels appear among both the evaluation and the fresh seeds. If they name the "
                "same clusters, the answers on managers hold only if none was trained or chosen on them."
            )
        plan = seqs[s_hat]
        if (plan == plan[0]).all() and not np.allclose(FS, F[:, plan[0]], rtol=1e-6, atol=1e-9 * np.abs(F).max()):
            raise ValueError(
                f"the selected schedule always uses {names[plan[0]]}, so fresh_schedule must equal that column of "
                "fresh_fixed. Run the schedule that this audit selects: select_schedule(selection) gives its column"
            )
        F, FS, G = fresh_unit(F), fresh_unit(FS), {g: fresh_unit(x) for g, x in G.items()}
        (m0, m1), (s0, s1) = zip(_mean_se(S), _mean_se(FS))
        if abs(m0 - m1) > 6 * math.hypot(s0, s1) > 0:
            notes.append(
                f"The selected schedule earns {m0:.4g} on the evaluation seeds and {m1:.4g} on the fresh seeds, more "
                "than chance explains. Check that fresh_schedule holds the runs of the schedule named here."
            )
        spare = _spare(G, np.column_stack([F, FS]), F[:, e_hat], alpha, max_loss)
        verdict, material, gains, gain_low = _verdict(G, F[:, e_hat], FS, margin, alpha, deploy_rule, max_loss, spare)
        # opportunity: a manager's paired lower bounds over every fixed expert
        z1 = norm.isf(alpha / (n_man * n_experts))
        lows = [_low_over_fixed(x, F, z1, *spare) for x in G.values()]
        # feedback: a manager's lower bound against the upper bound on every schedule
        z2 = norm.isf(alpha / 2 / n_man)
        manager_low = max(
            float(m - max(z2 * s, _shortfall(FS - x, *spare))) for x in G.values() for m, s in [_mean_se(x)]
        )
        bounds.update(
            gain_over_best_fixed_low=max(lows),
            manager_low=manager_low,
            feedback_low=manager_low - best_schedule_high,
        )
        lost.update(dict.fromkeys(("opportunity", "feedback", "deploy"), len(F)))
        lost["feedback"] = min(len(F), len(J))
        if evaluation_managers is not None:
            E = {
                str(k): _numbers(rows.align(v, f"evaluation manager {k!r}"), f"evaluation manager {k!r}")
                for k, v in evaluation_managers.items()
            }
            if set(E) != set(G) or any(x.shape != (n_evaluation,) or not np.isfinite(x).all() for x in E.values()):
                raise ValueError("evaluation_managers needs the same managers, one finite value per evaluation seed")
            if complete:
                _check_ceiling(E, top)
            E = {g: unit(x) for g, x in E.items()}
            # the smallest bound needs no correction for the schedules, nor for the constant ones among them
            z = norm.isf(alpha / n_man)
            spare = _spare(E, np.column_stack([J[:, const], S]), B, alpha, max_loss)
            bounds["feedback_low"] = max(_low_over_fixed(x, J, z, *spare) for x in E.values())
            lost["feedback"] = len(J)
            # over the fixed experts, both seed sets count
            pool = {g: np.concatenate([x, G[g]]) for g, x in E.items()}
            experts_, plans = np.concatenate([J[:, const], F]), np.concatenate([S, FS])
            spare = _spare(pool, np.column_stack([experts_, plans]), experts_[:, e_hat], alpha, max_loss)
            over_fixed = max(_low_over_fixed(x, experts_, z, *spare) for x in pool.values())
            lost["opportunity"] = len(plans)
            bounds["gain_over_best_fixed_low"] = over_fixed
            # feedback value is part of the gain over a fixed expert, so it must pass that test too: one test per answer
            bounds["feedback_low"] = min(bounds["feedback_low"], over_fixed)
        for key, name in (("opportunity", "gain_over_best_fixed_low"), ("feedback", "feedback_low")):
            bounds[name] = _after_loss(bounds[name], _unseen(lost[key], alpha, n_man), max_loss)
        bounds["manager_gain_low"] = gain_low
        opp_yes, fb_yes = bounds["gain_over_best_fixed_low"] >= margin, bounds["feedback_low"] >= margin
        uneven += [x - y for x in G.values() for y in (F[:, e_hat], FS)]
    elif evaluation_managers is not None:
        raise ValueError("evaluation_managers also needs managers, fresh_fixed and fresh_schedule")

    units = [unit] + ([fresh_unit] if fresh_unit else [])
    small = int(min(len(Js), *(u.effective for u in units)) + 1e-9)
    notes += [x for u in units for x in u.note()]
    if constant:
        notes.append("Every sequence has the same value on every seed, so the intervals have no width.")
    if constant:
        max_gain = max_gain or 0.0
    certified = (opp_yes, fb_yes, verdict == "V1")
    word = unit.word
    answers = _answers(
        headroom, remainder, bounds, margin, certified, notes, small, len(J), alpha, max_gain, spare_gain, word
    )
    _warn(answers, notes, bounds, margin, alpha / max(1, len(gains)), max_loss, lost, [U - B, U - S], uneven, word)
    return ScheduleReport(
        names,
        horizon,
        n_seq,
        n_evaluation,
        n_fresh,
        float(margin),
        names[e_hat],
        [names[i] for i in seqs[s_hat]],
        float(B.mean()),
        sched_gain,
        headroom,
        remainder,
        gains,
        bounds,
        answers,
        verdict,
        material,
        1 - alpha,
        deploy_rule,
        notes,
        complete,
        _counts(unit, fresh_unit),
    )


# ------------------------------------------------------------------ rules shared by both audits


def _interval(x, alpha) -> Interval:
    m, s = _mean_se(x)
    z = norm.isf(alpha / 2)
    return Interval(float(m), float(m - z * s), float(m + z * s))


def _gap_interval(x, alpha) -> Interval:
    """Interval of a hindsight gap.

    Its upper end carries the "no" answers, and gaps are often skewed: few runs bring most of the gain. The normal limit
    is then too low, so a skewness term is added (Johnson 1978; Hall 1992).
    """
    i = _interval(x, alpha)
    m, s = _mean_se(x)
    if not s > 0:
        return i
    skew, z = float(((x - m) ** 3).mean() / x.std() ** 3), norm.isf(alpha / 2)
    high = float(i.high + s * max(0.0, skew) * (1 + 2 * z**2) / (6 * math.sqrt(len(x))))
    if skew > 1:  # also not below the bootstrap limit of one-shot audits, which is wider for heavy tails
        boot = _Bootstrap(x[:, None], None, 2000, np.random.default_rng(0))
        high = max(high, float(boot.limits([0], alpha / 2, alpha / 2)[1][0]))
    return Interval(i.value, i.low, high)


def _in_order(x, labels, message=None, by_number=False):
    """Columns of a DataFrame in the order of ``labels``. Without ``message``, other labels are left as they are."""
    cols = list(x.columns)
    if cols == labels:
        return x
    if x.columns.is_unique and set(cols) == set(labels):
        return x[labels]
    if by_number and set(cols) == set(range(len(labels))):
        return x[list(range(len(labels)))]
    if message:
        raise ValueError(f"{message}: {cols[:5]} against {labels[:5]}; use the same labels, or pass .to_numpy()")
    return x


def _check_groups(groups):
    if groups is not None and np.ndim(groups) != 0:
        raise ValueError(
            "groups is the number of seed groups here, not a list of labels as in audit(); pass labels as clusters"
        )
    if groups is not None:
        _check_whole("groups", groups, 2)


def _counts(unit, fresh=None):
    given = {"evaluation": unit, "fresh": fresh}
    return {k: u.count for k, u in given.items() if u is not None and u.word == "clusters"} or None


def _check_losses(G, fixed, schedule, rule, max_loss):
    """A declared largest loss cannot be below a loss that a manager shows in one run."""
    if rule == "bound" and max_loss is not None:
        for x in G.values():
            _check_seen("max_loss", max_loss, np.maximum(fixed, schedule) - x, "loss")


def _shared_seeds(a, b, sets, advice) -> list[str]:
    """A note if rows of outcomes that hardly repeat within a set appear in both sets: they are shared seeds."""
    rows = [[x.tobytes() for x in np.ascontiguousarray(y.reshape(len(y), -1))] for y in (a, b)]
    shared = len(set(rows[0]) & set(rows[1]))
    if shared and all(len(set(r)) == len(r) for r in rows):
        return [f"{shared} seeds have the same values in {sets}. {advice}"]
    return []


def _same_data(a, b) -> list[str]:
    """Selection and evaluation seeds must differ. With few possible outcomes, equal tables can arise by chance."""
    if not np.array_equal(a, b):
        advice = "Check that they share no seed; otherwise the selected expert and schedule look better than they are."
        return _shared_seeds(a, b, "selection and evaluation", advice)
    if len(np.unique(a.reshape(len(a), -1), axis=0)) == len(a):
        raise ValueError("selection and evaluation are the same data; use disjoint seeds")
    return ["Selection and evaluation hold the same values in the same order. Check that their seeds are disjoint."]


def _check_managers(managers, name, what="values"):
    if managers is not None and not hasattr(managers, "items"):
        raise ValueError(f"{name} must be a dict of name -> {what}, for example {{'mine': my_{what.split('(')[0]}}}")


def _check_ceiling(G, U):
    """Managers run on the evaluation seeds cannot exceed the best sequence of a seed."""
    room = 1e-6 * max(1e-12, float(np.abs(U).max()))
    for name, x in G.items():
        above = x > U + room
        if above.any():
            raise ValueError(
                f"manager {name!r} earns more than hindsight, the best sequence of the same seed, on "
                f"{above.mean():.0%} of the evaluation seeds, which no manager can. Check that its values are net of "
                "switching costs, in the order of the seeds, and from the same simulator"
            )


def _warn(answers, notes, bounds, margin, alpha, max_loss, lost, gaps, managed, word):
    """Notes on a "yes" that rare losses could undo, and on answers that rest on few runs."""
    if YES in answers.values() or max_loss is not None and lost:
        names = {
            "opportunity": "gain_over_best_fixed_low",
            "schedule": "schedule_gain_low",
            "feedback": "feedback_low",
            "deploy": "manager_gain_low",
        }
        names = {k: b for k, b in names.items() if b in bounds}
        if answers["opportunity"] == YES and bounds.get("gain_over_best_fixed_low", -np.inf) < margin:
            names.pop("opportunity", None)  # the schedule shows it
        if max_loss is None:
            open_to = min(
                ((1 - (u := _unseen(lost[k], alpha))) * bounds[b] - margin) / u
                for k, b in names.items()
                if answers[k] == YES
            )
            notes.append(
                f'Rare runs can escape a "yes": a kind of run missing from the {min(lost.values())} {word} could '
                f"still make up {_unseen(min(lost.values()), alpha):.2g} of all runs, and would change an answer if a "
                f"manager or schedule lost more than {max(0.0, open_to):.3g} in each. If you know the largest loss one "
                "run can bring, pass max_loss."
            )
        else:
            before = lambda k: (bounds[names[k]] + (u := _unseen(lost[k], alpha)) * max_loss) / (1 - u)
            if any(answers[k] == UNRESOLVED and bounds[b] < margin <= before(k) for k, b in names.items()):
                notes.append(
                    "The seeds show a gain of the margin, but rare runs missing from them in which it loses "
                    f"{max_loss:.3g} (max_loss) could undo it. More seeds would settle it."
                )
    if NO in answers.values() and any(_uneven(x, 1) for x in gaps):
        notes.append('A few runs carry much of the gain, so a "no" is less reliable than its nominal level says.')
    if YES in answers.values() and any(_uneven(x, -1) for x in managed):
        notes.append('A few runs carry much of the loss, so a "yes" is less reliable than its nominal level says.')


def _verdict(G, fixed, schedule, margin, alpha, rule, max_loss, spare):
    """The paper's V1-V4 verdict for managers ``G`` against the selected expert and schedule on the same seeds."""
    comp = {"fixed": fixed, "schedule": schedule}
    stat = {(g, c): tuple(map(float, _mean_se(x - y))) for g, x in G.items() for c, y in comp.items()}
    p = {k: float(norm.sf(m / s)) if s > 0 else (0.0 if m > 0 else 1.0) for k, (m, s) in stat.items()}
    rej = _holm(p, alpha)
    z = norm.isf(alpha / len(p))
    low = {g: min(stat[g, c][0] - z * stat[g, c][1] for c in comp) for g in G}
    if rule == "bound":
        for g, x in G.items():
            low[g] = float(
                min(stat[g, c][0] - max(z * stat[g, c][1], _shortfall(y - x, *spare)) for c, y in comp.items())
            )
        low = {g: _after_loss(x, _unseen(len(fixed), alpha, len(G)), max_loss) for g, x in low.items()}
    established = [g for g in G if rej[g, "fixed"] and rej[g, "schedule"]]
    if rule == "bound":  # simultaneous one-sided bounds over all managers and both comparators
        material = [g for g in G if low[g] >= margin]
    else:
        material = [g for g in established if min(stat[g, c][0] for c in comp) >= margin]
    excluded = all(min(stat[g, c][0] + z * stat[g, c][1] for c in comp) < margin for g in G)
    verdict = "V1" if material else "V2" if established else "V3" if excluded else "V4"
    gains = {g: {c: _interval(x - y, alpha) for c, y in comp.items()} for g, x in G.items()}
    return verdict, material, gains, max(low.values())


def _check_settings(alpha, deploy_rule, max_gain, max_loss):
    _check_reach(max_gain=max_gain, max_loss=max_loss)
    if max_loss is not None and deploy_rule == "estimate":
        raise ValueError("max_loss guards lower bounds, so it needs deploy_rule='bound'")
    _check_level(alpha)
    if deploy_rule not in ("bound", "estimate"):
        raise ValueError("deploy_rule must be 'bound' or 'estimate'")


def _names(experts, k) -> list[str]:
    names = [str(e) for e in experts] if experts is not None else [f"expert_{i}" for i in range(k)]
    if len(names) != k or len(set(names)) != k:
        raise ValueError(f"expected {k} distinct expert names")
    return names


def _split(n, groups) -> list:
    if groups is None:
        groups = max(2, min(20, max(5, n // 200), n // 2))
    if groups < 2 or n < groups:
        raise ValueError(f"groups={groups} needs at least 2 groups and one evaluation seed in each; got {n} seeds")
    return np.array_split(np.arange(n), groups)


def _grouped_low(G, cut, best, alpha, plan, spare) -> float:
    """Lower bound on feedback value: each manager's group means against the best schedule of each group."""
    crit = student.isf(alpha / len(G), len(cut) - 1)
    lows = []
    for x in G.values():
        m, s = _mean_se(np.array([x[c].mean() for c in cut]) - best)
        lows.append(float(m - max(crit * s, _shortfall(plan - x, *spare))))
    return max(lows)


def _sure_high(x, reach, alpha) -> float:
    """Exact limit for a mean gap of at most ``reach`` in a run if few runs show one, else infinite (``_Bootstrap``)."""
    usual = float(np.quantile(x, 0.5, method="lower"))
    above = int((x > usual + 1e-9 * max(1.0, float(np.abs(x).max()))).sum())
    if above >= MIN_SEEDS or not math.isfinite(reach):
        return math.inf
    return max(float(x.mean()), usual + (reach - usual) * float(_share(above, len(x), alpha / 2)))


def _no_gaps(U, B, S, fixed, alpha, max_gain, reach):
    """Intervals of the hindsight gap over the selected expert and schedule, which is at most ``reach`` in one run.

    Without ``max_gain``, their upper ends allow for a rare gain as large as the large ones seen (see ``_shortfall``).
    With it, the third result is what a rare gain could add to each of them. An exact limit needs no such allowance.
    """
    swing = _large_swing(np.column_stack([fixed, S]), B)
    out, spare, unseen = [], [], _unseen(len(U), alpha)
    for x in (U - B, U - S):
        i, sure = _gap_interval(x, alpha), _sure_high(x, reach, alpha)
        high = i.high if max_gain is not None else max(i.high, i.value + float(_shortfall(x, swing, unseen)))
        out.append(Interval(i.value, i.low, min(high, sure)))
        spare.append(max(0.0, min((max_gain or 0.0) * unseen, sure - out[-1].high)))
    return *out, spare


def _schedule_low(S, fixed, base, alpha, max_loss) -> float:
    """Smallest lower bound on the selected schedule's paired gain over each fixed expert."""
    spare = _spare({"": S}, fixed, base, alpha, max_loss)
    if max_loss is not None:  # a limit declared for the managers may be too small for the schedule
        max_loss = max(max_loss, float((fixed - S[:, None]).max()))
    low = _low_over_fixed(S, fixed, norm.isf(alpha), *spare)  # one comparison must fail, so no correction
    return _after_loss(low, _unseen(len(S), alpha), max_loss)


def _schedules_high(J, base, fixed, alpha, max_gain) -> float:
    """Largest upper bound on a schedule's paired gain over the selected expert."""
    high = -np.inf
    swing = None if max_gain is not None else _large_swing(fixed, base)
    for part in np.array_split(np.arange(J.shape[1]), J.shape[1] // 256 + 1):  # in parts, to save memory
        x = J[:, part] - base[:, None]
        m, s = _mean_se(x)
        wide = norm.isf(alpha / 2) * s
        if swing is not None:
            unseen = _unseen(len(x), alpha)
            thin = wide < swing * unseen
            if thin.any():
                wide[thin] = np.maximum(wide[thin], _shortfall(x[:, thin], swing, unseen))
        high = max(high, float((m + wide).max()))
    return high


def _spare(G, fixed, base, alpha, max_loss):
    """Arguments of ``_shortfall`` for the lower limits of the managers. ``max_loss`` replaces the losses seen."""
    if max_loss is not None:
        return 0.0, 0.0
    return _large_swing(np.column_stack([fixed, *G.values()]), base), _unseen(len(base), alpha, len(G))


def _low_over_fixed(x, fixed, z, gap=0.0, unseen=0.0) -> float:
    """Smallest lower bound on a manager's paired gain over each column: a fixed expert or a schedule."""
    m, s = _mean_se(x[:, None] - fixed)
    wide = z * s
    thin = wide < gap * unseen  # elsewhere the sampling error is the larger of the two
    if thin.any():
        wide[thin] = np.maximum(wide[thin], _shortfall(fixed[:, thin] - x[:, None], gap, unseen))
    return float((m - wide).min())


def _answers(headroom, remainder, bounds, margin, managers, notes, seeds, n, alpha, max_gain, spare, word) -> dict:
    """``managers`` says which of opportunity, feedback and deploy the managers certify; ``n`` evaluation seeds;
    ``max_gain`` is the largest gain in one run, None if unknown; ``spare``: what rare gains could add to the gaps."""
    unseen = 1 - (alpha / 2) ** (1 / n)  # share of runs that a kind absent from the evaluation seeds can have
    top = margin - (max_gain or 0.0) * unseen
    none = headroom.high + spare[0] < margin  # not even hindsight gains the margin over a fixed expert
    no_more = none or remainder.high + spare[1] < margin  # ... or over the selected schedule
    plan = bounds["schedule_gain_low"] >= margin  # a schedule is a manager too, so it also shows opportunity
    opportunity, feedback, deploy = managers
    out = {}
    for key, yes, no in (
        ("opportunity", opportunity or plan, none),
        ("schedule", plan, none or bounds["best_schedule_gain_high"] < top),
        ("feedback", feedback, no_more),
        ("deploy", deploy, no_more),
    ):
        out[key] = UNRESOLVED if yes == no else YES if yes else NO
        if yes and no:
            notes.append(
                f"The evidence on '{key}' contradicts itself, so it is reported as unresolved. Check that "
                "every sequence and manager starts from the same initial state and seeds."
            )
    kind = "seeds" if word == "seeds" else "independent seeds or equal clusters"
    if seeds < MIN_SEEDS:
        notes.append(f"Only {seeds} {kind} in a set; at least {MIN_SEEDS} are needed for an answer.")
        return dict.fromkeys(out, UNRESOLVED)
    if out["feedback"] == YES:
        notes.append(
            "Feedback counts everything that one schedule for all runs cannot do. If the managers see information "
            "before the run, such as the task text, compare them with the best schedule per context too."
        )
    if seeds < 100:
        notes.append(f"Only {seeds} {kind} in a set: the normal intervals are approximate.")
    least = min(headroom.high, remainder.high)
    if NO in out.values() and max_gain is None:
        used = {"opportunity": headroom.high, "schedule": min(headroom.high, bounds["best_schedule_gain_high"])}
        used["feedback"] = used["deploy"] = min(headroom.high, remainder.high)
        limit = (margin - max(used[k] for k, a in out.items() if a == NO)) / unseen
        notes.append(
            f'Rare runs can escape a "no": a kind of run missing from the {n} evaluation {word} could still make up '
            f"{unseen:.2g} of all runs, and would change an answer if choosing well gained more than {limit:.3g} in "
            "each beyond what this audit allows for. If you know the largest gain one run can bring, pass max_gain."
        )
    elif not no_more and least < margin:
        notes.append(
            f"The evaluation seeds rule out a gain of the margin, but rare runs missing from them could add up to "
            f"{max(spare):.3g}, given max_gain. More evaluation seeds would settle it."
        )
    return out


# ------------------------------------------------------------------ additive rewards: no census needed


def best_additive_schedule(rewards, switch_cost=0.0):
    """Best expert sequence when rewards add up over decisions, by dynamic programming.

    ``rewards`` has shape (..., decisions, experts); each leading index is a separate problem. Every change of expert
    costs ``switch_cost``; the first choice is free. Returns ``(values, sequences)`` with shapes (...) and
    (..., decisions). The work grows with decisions x experts, not with experts ** decisions.

    >>> best_additive_schedule([[1.0, 0.0], [0.0, 1.0]])
    (2.0, array([0, 1]))
    """
    x = _numbers(rewards, "rewards")
    if x.ndim < 2:
        raise ValueError("rewards must have shape (..., decisions, experts)")
    if not (_is_number(switch_cost) and 0 <= switch_cost < math.inf):
        raise ValueError("switch_cost must be finite and not negative")
    lead, (T, K) = x.shape[:-2], x.shape[-2:]
    x = x.reshape(-1, T, K)
    n, rows, own = len(x), np.arange(len(x)), np.arange(K)
    f, back = x[:, 0].copy(), np.empty((n, T, K), dtype=np.int32)
    for t in range(1, T):
        top = f.argmax(axis=1)
        move = f[rows, top] - switch_cost
        stay = f >= move[:, None]
        back[:, t] = np.where(stay, own, top[:, None])
        f = np.where(stay, f, move[:, None]) + x[:, t]
    seq = np.empty((n, T), dtype=int)
    seq[:, -1] = f.argmax(axis=1)
    value = f[rows, seq[:, -1]]
    for t in range(T - 1, 0, -1):
        seq[:, t - 1] = back[rows, t, seq[:, t]]
    return (float(value[0]), seq[0]) if not lead else (value.reshape(lead), seq.reshape(*lead, T))


def _all_values(rewards, switch_cost) -> np.ndarray:
    """Values of every sequence, shape (seeds, sequences), in the order of :func:`enumerate_sequences`."""
    _, T, K = rewards.shape
    seqs = enumerate_sequences(K, T)
    fees = switch_cost * (np.diff(seqs, axis=1) != 0).sum(axis=1)
    return sum(rewards[:, t, seqs[:, t]] for t in range(T)) - fees


def additive_values(rewards, sequence, switch_cost=0.0) -> np.ndarray:
    """Value of one expert sequence on every seed of ``rewards``, shape (seeds, decisions, experts).

    >>> float(additive_values([[[1.0, 0.0], [0.0, 1.0]]], [0, 1], switch_cost=0.25)[0])
    1.75
    """
    x, seq = _numbers(rewards, "rewards"), np.asarray(sequence, dtype=int)
    return x[:, np.arange(len(seq)), seq].sum(axis=1) - switch_cost * int((np.diff(seq) != 0).sum())


def audit_additive(
    evaluation,
    selection,
    *,
    margin,
    switch_cost=0.0,
    managers=None,
    experts=None,
    groups=None,
    clusters=None,
    max_gain=None,
    max_loss=None,
    alpha=0.05,
    deploy_rule="bound",
) -> ScheduleReport:
    """Audit repeated decisions without listing the schedules, for pools and horizons too large for a census.

    Use it only when **earlier choices change neither later rewards nor later observations** (apart from the cost of
    switching). The value of a sequence is then the sum of its step rewards, and one run per seed that logs what every
    expert would have earned at every decision replaces ``experts ** decisions`` runs. If choices change the state,
    use :func:`audit_schedules`.

    Parameters
    ----------
    evaluation, selection : arrays, shape (seeds, decisions, experts)
        Reward of every expert at every decision, on two disjoint seed sets. The expert and schedule are chosen on
        ``selection`` only.
    margin : float
        Smallest gain that would matter, declared in advance.
    switch_cost : float
        Cost of every change of expert. The first choice is free.
    managers : dict of name -> array, shape (evaluation seeds,), optional
        Value of each manager on the evaluation seeds, net of its switching costs. Train them on other seeds.
    groups : int, optional
        Number of seed groups for the bound on feedback value, fixed before you see results. By default one per 200
        seeds, but at least 5 and at most 20. Small groups make the bound loose, as each has its own best schedule; few
        groups make its interval wide. If there are at most 1,000 schedules, the default is the paired bound over all
        of them instead, which is sharper.
    clusters : one label per evaluation seed, optional
        Which seeds belong together, such as questions on one document or runs on one repository. Without it, every
        seed counts as independent, and related ones make the answers look far surer than they are. Whole clusters are
        then the units, weighted by size. No cluster may appear in more than one of the seed sets.
    experts : list of str, optional
        Names of the experts. By default expert_0, expert_1, ...
    max_gain : float, optional
        Largest gain that choosing well can bring in a single run. If given, a "no" must also hold when a kind of run is
        missing from the evaluation seeds by chance. Recommended when rare runs could matter, and if only a few runs
        show a gain.
    max_loss : float, optional
        Largest amount that a manager can lose against a fixed expert or schedule in a single run. If given, a "yes"
        must also hold when a kind of run on which the manager fails is missing from the seeds by chance. Recommended
        when rare failures could matter.
    alpha : float
        Error level. Intervals have confidence 1 - alpha. Each "yes" and each "no" rule holds at level alpha on its own;
        no correction is made for asking four questions. "Opportunity: yes" can come from a manager or from the
        schedule, each at level alpha. If both gain almost the margin, it can be wrong in up to 2 alpha of the audits.
    deploy_rule : "bound" or "estimate"
        ``bound``: "deploy: yes" needs simultaneous lower bounds on a manager's gain over both comparators to reach the
        margin. ``estimate``: a significant gain (Holm) *estimated* at or above the margin is enough, the rule in the
        submitted version of the paper. When the true gain is just below the margin, that rule is wrong up to half the
        time.

    Notes
    -----
    The answers follow the rules of :func:`audit_schedules` except for "feedback: yes". The evaluation seeds are split
    into groups. In each group the best schedule *of that group* is found by dynamic programming. Its average is, in
    expectation, at least the value of the best schedule, so the manager's average minus it is, in expectation, at most
    the feedback value (the bound of Mak, Morton and Wood, 1999, for sample average approximation). A one-sided Student
    interval over groups gives ``bounds["feedback_low"]``. It needs no correction for the number of schedules. The same
    average minus that of the selected expert bounds what any schedule gains, for "schedule: no". With at most 1,000
    schedules and no ``groups``, both answers follow :func:`audit_schedules` with ``evaluation_managers``.

    Examples
    --------
    Ten experts and a hundred decisions, so 10^100 schedules. A signal names the best expert before each decision.

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> best = rng.integers(10, size=(2, 400, 100))
    >>> rewards = np.eye(10)[best] + rng.normal(size=(2, 400, 100, 10))
    >>> follow = np.take_along_axis(rewards[0], best[0][:, :, None], axis=2).sum(axis=(1, 2))
    >>> audit_additive(rewards[0], rewards[1], margin=5, managers={"follow the signal": follow}).answers
    {'opportunity': 'yes', 'schedule': 'unresolved', 'feedback': 'yes', 'deploy': 'yes'}
    """
    _check_settings(alpha, deploy_rule, max_gain, max_loss)
    _check_managers(managers, "managers")
    _check_groups(groups)
    X, Xs = _numbers(evaluation, "evaluation"), _numbers(selection, "selection")
    if X.ndim != 3 or Xs.ndim != 3 or X.shape[1:] != Xs.shape[1:] or X.shape[2] < 2:
        raise ValueError(
            "evaluation and selection must be (seeds, decisions, experts) arrays with the same decisions "
            "and at least two experts"
        )
    if not (np.isfinite(X).all() and np.isfinite(Xs).all()):
        raise ValueError("the rewards contain missing or infinite values")
    n, T, K = X.shape
    if min(n, len(Xs)) < 2:
        raise ValueError("at least two seeds are needed in each set")
    if T < 1:
        raise ValueError("at least one decision is needed")
    constant = not (np.ptp(X, axis=0).any() or np.ptp(Xs, axis=0).any())
    notes = [] if constant else _same_data(X, Xs)
    _check_margin("margin", margin)
    names = _names(experts, K)

    e_hat = int(Xs.sum(axis=1).mean(axis=0).argmax())
    _, plan = best_additive_schedule(Xs.mean(axis=0), switch_cost)
    F = X.sum(axis=1)
    S, U = additive_values(X, plan, switch_cost), best_additive_schedule(X, switch_cost)[0]
    if max_gain is not None:
        _check_seen("max_gain", max_gain, U - np.minimum(F[:, e_hat], S), "gain")
    G = {}
    if managers is not None and len(managers):
        rows = _Rows()  # the rewards have three dimensions and no labels, so the managers are matched by position
        rows.plain = "evaluation"
        G = {str(k): _numbers(rows.align(v, f"manager {k!r}"), f"manager {k!r}") for k, v in managers.items()}
        if any(g.shape != (n,) for g in G.values()) or not all(np.isfinite(g).all() for g in G.values()):
            raise ValueError("each manager needs one finite value per evaluation seed, in the same order")
        _check_ceiling(G, U)
        _check_losses(G, F[:, e_hat], S, deploy_rule, max_loss)
    n_evaluation, unit = n, _Units(clusters, n)
    reach = unit.reach(X, max_gain, T, (T - 1) * switch_cost)
    n, X, F, S, U, G = unit.count, unit(X), unit(F), unit(S), unit(U), {g: unit(x) for g, x in G.items()}
    B = F[:, e_hat]
    headroom, remainder, spare_gain = _no_gaps(U, B, S, F, alpha, max_gain, reach)
    listed = groups is None and K**T <= MAX_LISTED
    if listed:
        J = _all_values(X, switch_cost)
        schedules_high = _schedules_high(J, B, F, alpha, max_gain)
    else:  # the best schedule of each group of seeds is worth at least the best schedule, on average over groups
        cut = _split(n, groups)
        top = best_additive_schedule(np.stack([X[c].mean(axis=0) for c in cut]), switch_cost)[0]
        m, se = _mean_se(top - np.array([B[c].mean() for c in cut]))
        wide = student.isf(alpha / 2, len(cut) - 1) * se
        if max_gain is None:
            wide = max(wide, _shortfall(S - B, _large_swing(F, B), _unseen(n, alpha)))
        schedules_high = float(m + wide)
    bounds = {
        "headroom_high": headroom.high,
        "remainder_high": remainder.high,
        "schedule_gain_low": _schedule_low(S, F, B, alpha, max_loss),
        "best_schedule_gain_high": schedules_high,
    }
    gains, verdict, material = {}, None, []
    opp_yes = fb_yes = False
    lost, uneven = {"schedule": n}, [S - B]
    if G:
        spare = _spare(G, np.column_stack([F, S]), B, alpha, max_loss)
        verdict, material, gains, gain_low = _verdict(G, B, S, margin, alpha, deploy_rule, max_loss, spare)
        z = norm.isf(alpha / len(G) / (1 if listed else K))
        over_fixed = max(_low_over_fixed(x, F, z, *spare) for x in G.values())
        if listed:  # the fixed experts are among the schedules, so this is at most the bound over them
            feedback_low = min(over_fixed, max(_low_over_fixed(x, J, z, *spare) for x in G.values()))
        else:
            feedback_low = _grouped_low(G, cut, top, alpha, S, spare)
        unseen = _unseen(n, alpha, len(G))
        bounds.update(
            gain_over_best_fixed_low=_after_loss(over_fixed, unseen, max_loss),
            feedback_low=_after_loss(feedback_low, unseen, max_loss),
            manager_gain_low=gain_low,
        )
        lost.update(dict.fromkeys(("opportunity", "feedback", "deploy"), n))
        uneven += [x - y for x in G.values() for y in (B, S)]
        opp_yes, fb_yes = bounds["gain_over_best_fixed_low"] >= margin, bounds["feedback_low"] >= margin
    if constant:
        max_gain = max_gain or 0.0
    small = int(min(unit.effective, len(Xs)) + 1e-9)
    notes += unit.note()
    certified = (opp_yes, fb_yes, verdict == "V1")
    word = unit.word
    answers = _answers(
        headroom, remainder, bounds, margin, certified, notes, small, n, alpha, max_gain, spare_gain, word
    )
    _warn(answers, notes, bounds, margin, alpha / max(1, len(gains)), max_loss, lost, [U - B, U - S], uneven, word)
    return ScheduleReport(
        names,
        T,
        K**T,
        n_evaluation,
        0,
        float(margin),
        names[e_hat],
        [names[i] for i in plan],
        float(B.mean()),
        _interval(S - B, alpha),
        headroom,
        remainder,
        gains,
        bounds,
        answers,
        verdict,
        material,
        1 - alpha,
        deploy_rule,
        notes,
        n_clusters=_counts(unit),
    )


# ------------------------------------------------------------------ running a simulator


def run_policies(simulate, policies, seeds) -> np.ndarray:
    """Values of shape (seeds, policies). ``simulate(policy, seed)`` returns the value of one complete run and calls
    ``policy(step, observation)`` for the expert index at every decision."""

    def run(policy, seed):
        value = simulate(policy, seed)
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"simulate must return the value of the run, a number; got {value!r}") from None

    return np.array([[run(p, s) for p in policies] for s in seeds])


def run_census(simulate, sequences, seeds) -> np.ndarray:
    """Run every sequence in full on every seed: shape (seeds, sequences)."""
    return _run_plans(simulate, sequences, seeds)[0]


def _run_plans(simulate, sequences, seeds):
    """Values of the sequences, and the decisions that ``simulate`` asked for."""
    asked = set()

    def follow(plan):
        def policy(step, observation):
            if not 0 <= step < len(plan):
                raise ValueError(f"simulate asked for decision {step}, counted from 0, but the horizon is {len(plan)}")
            asked.add(int(step))
            return plan[step]

        return policy

    return run_policies(simulate, [follow([int(e) for e in s]) for s in sequences], seeds), asked


def _checked(policy, name, n_experts):
    """The policy, with every choice checked to be an expert index."""

    def choose(step, observation):
        c = policy(step, observation)
        try:
            ok = c == int(c) and 0 <= c < n_experts
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"manager {name!r} chose {c!r}; a choice is an expert index from 0 to {n_experts - 1}")
        return int(c)

    return choose


def _replay(simulate, policy, name, horizon, seeds):
    """Values of a manager, each checked against that of the sequence it chose."""
    out = []
    for seed in seeds:
        made = {}

        def record(step, observation):
            made[step] = policy(step, observation)
            return made[step]

        value = run_policies(simulate, [record], [seed])[0, 0]
        same = run_census(simulate, [[made.get(t, 0) for t in range(horizon)]], [seed])[0, 0]
        if value != same:
            raise ValueError(
                f"on seed {seed!r}, manager {name!r} earns {value} but the sequence it chose earns {same}. A manager "
                "may change the run only through its choices"
            )
        out.append(value)
    return np.array(out)


def audit_simulator(
    simulate,
    *,
    n_experts,
    horizon,
    margin,
    selection_seeds,
    evaluation_seeds,
    fresh_seeds=(),
    managers=None,
    paired=False,
    clusters=None,
    experts=None,
    max_gain=None,
    max_loss=None,
    max_runs=1_000_000,
    alpha=0.05,
    deploy_rule="bound",
) -> ScheduleReport:
    """Run the census and the managers on ``simulate`` and audit them.

    ``simulate(policy, seed)`` must reset to the same initial state for a given seed whatever the policy, draw its
    randomness from the seed alone, and return the total value. It runs ``n_experts ** horizon`` times per selection
    and evaluation seed. ``managers`` maps names to ``policy(step, observation)``; train them on neither the
    evaluation nor the fresh seeds. ``paired=True`` also runs them on the evaluation seeds and certifies feedback with
    the more powerful paired bound (see :func:`audit_schedules`).
    Seeds count as independent. If some belong together, such as questions on one document, pass ``clusters``, a
    function from a seed to the label of its cluster; no cluster may appear in two of the seed sets.
    ``max_runs`` stops a census that would need more runs of ``simulate``. The other settings are those of
    :func:`audit_schedules`.

    A manager must start every run afresh: reset its memory at step 0. All settings are checked before the first run. A
    few runs are then repeated. A simulator that returns another value for the same policy and seed, or for a manager
    and the sequence that it chose, is an error. A manager whose value changes when a seed is repeated gets a note.

    The report keeps the outcomes in ``runs``, the arguments of :func:`audit_schedules`. To change a setting without new
    runs, call ``audit_schedules(**report.runs, margin=...)``. If the audit fails after the runs, the error has them
    too, as ``error.runs``.

    Examples
    --------
    A coin shown after the first decision names the expert that pays at the second: only feedback helps.

    >>> import random
    >>> def coin(policy, seed):
    ...     side = random.Random(seed).randrange(2)
    ...     policy(0, None)
    ...     return float(policy(1, side) == side)
    >>> report = audit_simulator(coin, n_experts=2, horizon=2, margin=0.1, selection_seeds=range(200),
    ...                          evaluation_seeds=range(200, 600), fresh_seeds=range(600, 1000),
    ...                          managers={"watch the coin": lambda step, coin: coin or 0}, paired=True)
    >>> report.answers["feedback"], report.recommendation.split(".")[0]
    ('yes', 'Deploy a manager that gains at least the margin (watch the coin)')
    """
    sets = []
    for name, x in (("selection", selection_seeds), ("evaluation", evaluation_seeds), ("fresh", fresh_seeds)):
        if isinstance(x, str) or not np.iterable(x):
            raise ValueError(f"{name}_seeds must be a list or range of seeds, got {x!r}")
        sets.append(list(x))
    for name, x in (("n_experts", n_experts), ("horizon", horizon)):
        if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise ValueError(f"{name} must be a whole number, got {x!r}")
    flat = [s for x in sets for s in x]
    if len(set(flat)) != len(flat):
        raise ValueError("selection, evaluation and fresh seeds must be distinct")
    labels = None
    if clusters is not None:
        if not callable(clusters):
            raise ValueError("clusters must be a function from a seed to the label of its cluster")
        labels = [[clusters(s) for s in x] for x in sets]
        if sum(len(set(x)) for x in labels) != len({c for x in labels for c in x}):
            raise ValueError("a cluster appears in more than one of the selection, evaluation and fresh seeds")
    if managers and not sets[2]:
        raise ValueError("managers need fresh_seeds")
    if paired and not managers:
        raise ValueError("paired=True needs managers")
    if min(len(sets[0]), len(sets[1])) < 2 or managers and len(sets[2]) < 2:
        raise ValueError("at least two seeds are needed in each set")
    if n_experts < 2 or horizon < 1:
        raise ValueError("at least two experts and one decision are needed")
    _check_margin("margin", margin)
    _check_settings(alpha, deploy_rule, max_gain, max_loss)
    _check_managers(managers, "managers", "policy(step, observation)")
    _names(experts, n_experts)
    runs = n_experts**horizon * (len(sets[0]) + len(sets[1]))
    if runs > max_runs:
        size = f"{runs:,}" if runs < 10**15 else f"about 10^{int(math.log10(runs))}"
        raise ValueError(
            f"the census needs {n_experts}^{horizon} sequences on every seed, {size} runs in all, more than "
            f"max_runs={max_runs}. Use fewer or longer decision blocks, or audit_additive if choices do not change "
            "later rewards; or raise max_runs"
        )
    seqs = enumerate_sequences(n_experts, horizon)
    for q in (seqs[0], seqs[-1], seqs[len(seqs) // 3]):
        once, again = run_census(simulate, [q], [sets[0][0]] * 2)[:, 0]
        if math.isnan(once):
            raise ValueError("simulate returned nan; it must return the total value of the run")
        if once != again:
            raise ValueError(
                f"simulate returned {once} and then {again} for the same policy and seed; a run must depend on the "
                "policy and the seed alone"
            )
    sel, asked = _run_plans(simulate, seqs, sets[0])
    if len(asked) < horizon:
        raise ValueError(f"simulate asked for only {len(asked)} of the {horizon} decisions; check horizon")
    ev = run_census(simulate, seqs, sets[1])
    kw = dict(evaluation=ev, selection=sel, n_experts=n_experts, experts=experts)
    if labels is not None:
        kw["clusters"] = labels[1]
    if managers:
        managers = {k: _checked(p, k, n_experts) for k, p in managers.items()}
        few = sets[2][:3]
        first = {k: _replay(simulate, p, k, horizon, few) for k, p in managers.items()}
        plan = seqs[select_schedule(sel)]
        base = run_census(simulate, [[e] * horizon for e in range(n_experts)] + [plan], sets[2])
        out = run_policies(simulate, list(managers.values()), sets[2])
        changed = [k for i, k in enumerate(managers) if (out[: len(few), i] != first[k]).any()]
        kw |= dict(managers=dict(zip(managers, out.T)), fresh_fixed=base[:, :-1], fresh_schedule=base[:, -1])
        if labels is not None:
            kw["fresh_clusters"] = labels[2]
        if paired:
            kw["evaluation_managers"] = dict(zip(managers, run_policies(simulate, list(managers.values()), sets[1]).T))
    try:
        report = audit_schedules(
            **kw, margin=margin, max_gain=max_gain, max_loss=max_loss, alpha=alpha, deploy_rule=deploy_rule
        )
    except ValueError as err:
        err.runs = kw
        raise
    report = replace(report, runs=kw)
    if managers and changed:
        report.notes.append(
            f"{', '.join(changed)}: another value when a seed was repeated. A manager must reset its memory at step 0; "
            "if it chooses at random, draw from the seed."
        )
    return report
