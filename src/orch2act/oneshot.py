"""One decision per task: can choosing an expert per task beat always using the best single expert?"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta, norm

MIN_TASKS = 30  # independent tasks or clusters of equal size; below this, resampling cannot support a verdict

SKIP, PURSUE, UNRESOLVED, NO_MARGIN = "skip", "pursue", "unresolved", "no_margin"


@dataclass(frozen=True)
class Interval:
    """A point estimate with its confidence interval."""

    value: float
    low: float
    high: float

    def __str__(self):
        return f"{self.value:.4g} [{self.low:.4g}, {self.high:.4g}]"


@dataclass(frozen=True)
class OneShotReport:
    """Result of :func:`audit`. All values are net utility: reward - cost_weight * cost.

    decision
        ``skip``        no per-task choice, however informed, gains as much as the margin over the best fixed expert
        ``pursue``      a router you supplied is shown to gain at least the margin
        ``unresolved``  neither is shown
        ``no_margin``   no margin was declared, so there is nothing to decide against
    ruled_out
        gains above this value are ruled out for every per-task choice, however informed. None if there are too few
        tasks to rule anything out. It includes ``max_gain`` for rare tasks that the table may miss.
    """

    experts: list[str]
    n_tasks: int
    n_groups: int
    best_fixed: str
    utilities: dict[str, Interval]
    oracle: Interval
    headroom: Interval
    routers: dict[str, Interval]
    win_share: dict[str, float]
    headroom_lost_without: dict[str, float]
    margin: float | None
    decision: str
    confidence: float
    notes: list[str] = field(default_factory=list)
    relative_margin: float | None = None
    over_margin: dict[str, Interval] = field(default_factory=dict)
    n_effective: float | None = None
    ruled_out: float | None = None

    @property
    def explanation(self) -> str:
        h, m = self.headroom, self.margin
        if self.relative_margin is not None:
            return self._relative()
        if self.decision == NO_MARGIN:
            if self.ruled_out is None:
                said = "No margin declared, and too few tasks to rule out any gain."
            elif any("pass max_gain" in n for n in self.notes):
                said = (
                    f"No margin declared. Gains above {self.ruled_out:.4g} are ruled out for every per-task choice, "
                    "unless rare tasks are missing from the table."
                )
            else:
                said = f"No margin declared. Gains above {self.ruled_out:.4g} are ruled out for every per-task choice."
            return said + " Pass margin= (the smallest gain worth building a router for) to get a decision."
        if self.decision == SKIP:
            return (
                f"Use {self.best_fixed}. Even a perfect per-task choice gains at most {h.high:.4g}, "
                f"below the margin {m:.4g}."
            )
        if self.decision == PURSUE:
            name = max(self.routers, key=lambda r: self.routers[r].low)
            return (
                f"Routing pays: {name} gains at least {self.routers[name].low:.4g} over the best fixed expert, "
                f"at or above the margin {m:.4g}."
            )
        if h.low >= m:
            room = (
                f"In hindsight there is room ({h.low:.4g} or more, margin {m:.4g}), but hindsight sees the outcome "
                "before choosing."
            )
        else:
            room = f"The data do not show whether the hindsight gap reaches the margin {m:.4g}."
        if not self.routers:
            return room + " Test a simple router on held-out tasks before building a sophisticated one."
        return room + " No supplied router is shown to gain the margin over the best fixed expert."

    def _relative(self) -> str:
        """The margin is a share of an estimated value, so gain and margin are tested together."""
        size = f"{self.relative_margin:.3g} times the value of {self.best_fixed} (about {self.margin:.4g})"
        h = self.over_margin["hindsight oracle"]
        if self.decision == SKIP:
            return (
                f"Use {self.best_fixed}. Even a perfect per-task choice gains less than {size}: its gain minus that "
                f"margin is at most {h.high:.4g}."
            )
        if self.decision == PURSUE:
            name = max(self.routers, key=lambda r: self.over_margin[r].low)
            return (
                f"Routing pays: {name} gains at least {size}. Its gain minus that margin is at least "
                f"{self.over_margin[name].low:.4g}."
            )
        if h.low >= 0:
            room = f"In hindsight there is room for {size}, but hindsight sees the outcome before choosing."
        else:
            room = f"The data do not show whether the hindsight gap reaches {size}."
        if not self.routers:
            return room + " Test a simple router on held-out tasks before building a sophisticated one."
        return room + " No supplied router is shown to gain that margin."

    def summary(self) -> str:
        """Print the report and return it as text."""
        w = max(len(x) for x in [*self.experts, *self.routers, "hindsight oracle"])
        out = [
            f"Orch2Act one-shot audit: {self.n_tasks} tasks, {len(self.experts)} experts, "
            f"{self.confidence:.0%} intervals",
            "",
            "Net utility of each fixed expert",
        ]
        for e in self.experts:
            tag = "  <- best fixed" if e == self.best_fixed else ""
            out.append(f"  {e:<{w}}  {self.utilities[e]}   best on {self.win_share[e]:.0%} of tasks{tag}")
        out += [
            f"  {'hindsight oracle':<{w}}  {self.oracle}",
            "",
            "Gain over the best fixed expert",
            f"  {'hindsight oracle':<{w}}  {self.headroom}   (upper bound, not attainable value)",
        ]
        for r, i in self.routers.items():
            out.append(f"  {r:<{w}}  {i}")
        out += ["", f"Decision: {self.decision.upper()}", f"  {self.explanation}"]
        out += [f"  Note: {n}" for n in self.notes]
        text = "\n".join(out)
        print(text)
        return text

    def to_dict(self) -> dict:
        """Plain Python values, ready for ``json.dump``."""
        iv = lambda i: {"value": i.value, "low": i.low, "high": i.high}
        return {
            "kind": "one-shot",
            "experts": self.experts,
            "n_tasks": self.n_tasks,
            "n_groups": self.n_groups,
            "best_fixed": self.best_fixed,
            "utilities": {k: iv(v) for k, v in self.utilities.items()},
            "oracle": iv(self.oracle),
            "headroom": iv(self.headroom),
            "routers": {k: iv(v) for k, v in self.routers.items()},
            "win_share": self.win_share,
            "headroom_lost_without": self.headroom_lost_without,
            "margin": self.margin,
            "relative_margin": self.relative_margin,
            "over_margin": {k: iv(v) for k, v in self.over_margin.items()},
            "n_effective": self.n_effective,
            "ruled_out": self.ruled_out,
            "decision": self.decision,
            "explanation": self.explanation,
            "confidence": self.confidence,
            "notes": self.notes,
        }

    def plot(self, ax=None):
        """Gains over the best fixed expert with their intervals and the margin. Needs matplotlib."""
        from .plotting import plot_oneshot

        return plot_oneshot(self, ax)


def _is_pandas(x):
    return hasattr(x, "index") and hasattr(x, "reindex")


def _numbers(x, name):
    """A float array. Values that a masked array hides are missing, not data."""
    if np.ma.is_masked(x):
        raise ValueError(f"{name} contains masked (missing) values")
    a = np.asarray(x)
    if a.dtype.kind == "c" or (a.dtype.kind == "O" and any(isinstance(v, complex) for v in a.flat)):
        raise ValueError(f"{name} contains complex numbers")
    return np.asarray(a, dtype=float)


def _is_number(x) -> bool:
    """A real number: not text, True or False, an array or a missing value."""
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _check_whole(name, x, least):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, got {x!r}")


def _check_level(alpha):
    if not (_is_number(alpha) and 0 < alpha < 1):
        raise ValueError(f"alpha must be a number between 0 and 1, got {alpha!r}")


def _check_margin(name, m):
    if not _is_number(m) or not (math.isfinite(m) and m > 0):
        raise ValueError(f"{name} must be a positive, finite number, got {m!r}")


def _table(x, name):
    """Return (array, column labels or None) for an array or a pandas object."""
    cols = list(x.columns) if hasattr(x, "columns") else None
    try:
        a = _numbers(x, name)
    except (TypeError, ValueError):
        _name_text(x, name)
        raise
    if not np.all(np.isfinite(a)):
        at = np.argwhere(~np.isfinite(a))[0]
        where = (
            f" (first at row {at[0]}{f', column {at[1]}' if len(at) > 1 else ''}, counted from 0)" if len(at) else ""
        )
        raise ValueError(
            f"{name} contains missing or infinite values{where}; every expert needs an outcome on every task"
        )
    return a, cols


def _name_text(x, name):
    """Explain which column of a table is not a number."""
    for c in x.columns if hasattr(x, "columns") and len(set(x.columns)) == len(x.columns) else ():
        if _is_pandas(x) and x[c].isna().any():
            raise ValueError(f"{name} contains missing values in column {c!r}") from None
        try:
            np.asarray(x[c], dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"column {c!r} of {name} does not hold numbers; if it names the tasks, use it as the index"
            ) from None


def _check_reach(**settings):
    """``max_gain`` and ``max_loss`` are finite and not negative."""
    for name, x in settings.items():
        if x is not None and not (_is_number(x) and math.isfinite(x) and x >= 0):
            raise ValueError(f"{name} must be a finite number of at least 0, got {x!r}")


def _unseen(n, alpha, chances=1):
    """Share of all tasks or runs that a kind absent from ``n`` of them can have, at level alpha / 2.

    ``chances``: the number of experts, routers or managers, each of which could show no such task by luck.
    """
    return 1 - (alpha / 2 / chances) ** (1 / n)


def _shortfall(x, gap, unseen):
    """What the mean of each column of ``x`` lacks to ``unseen * gap``, counting only values of at least half ``gap``.

    A gain (or loss) that shows in no task or in very few has a standard error near zero, so its limit collapses. The
    limit is therefore at least this far from the mean: a kind of task that is missing by chance could bring a ``gap``
    as large as those between experts elsewhere (see ``_large_swing``). It is zero once the data show enough such tasks.
    """
    return np.maximum(0.0, unseen * gap - np.where(x >= gap / 2, np.maximum(x, 0), 0.0).mean(axis=0))


def _large_swing(x, base, codes=None):
    """The size of the changes, from task to task, that make up most of the variance of the gaps to ``base``.

    Changes are measured from the median gap, so an expert that is better by the same amount on every task leaves
    nothing to gain. The result is the size at which larger changes make up half of the sum of squares. If rewards are 0
    or 1, that is about 1 even when all tasks differ by a small cost and only a handful by the reward. One extreme task
    sets the size if it carries most of the variance. Groups count by their means.
    """
    d = x - base[:, None]
    if codes is not None:
        d = np.stack([np.bincount(codes, weights=c) for c in d.T], axis=1) / np.bincount(codes)[:, None]
    change = np.sort(np.abs(d - np.quantile(d, 0.5, axis=0, method="lower")).max(axis=1))
    change = change[change > 1e-9 * max(1.0, float(np.abs(x).max()))]
    if not len(change):
        return 0.0
    total = np.cumsum((change / change[-1]) ** 2)
    return float(change[np.searchsorted(total, total[-1] / 2)])


def _check_seen(name, bound, x, what):
    """The caller's largest gain or loss per task cannot be below one in the data."""
    seen = float(np.max(x))
    if seen > bound + 1e-9 * max(1.0, abs(seen)):
        raise ValueError(
            f"{name}={bound:g} is too small: the data hold a {what} of {seen:.3g}. Check its unit, and count "
            "costs too: for rewards of 0 or 1 it is 1 plus the largest difference in cost"
        )


def _after_loss(low, unseen, max_loss, margin=0.0):
    """Lower bound on a mean gain minus ``margin`` if an unseen kind, a share ``unseen`` of all, loses ``max_loss``."""
    return low if max_loss is None else (1 - unseen) * low - unseen * (max_loss + margin)


def _uneven(x, side) -> bool:
    """Do few values carry so much of the mean of x that its limits are unreliable? side 1: gains, -1: losses."""
    x = np.asarray(x, dtype=float)
    d, s = x - x.mean(), x.std()
    return bool(s > 0 and side * (d**3).mean() / s**3 > 0.25 * math.sqrt(len(x)))


def _heaviest(gaps, labels):
    """None if none of ``gaps`` (values, side) is uneven. Otherwise the task or group that makes up most of the
    unevenness of one of them, or "" if no single one does."""
    found = None
    for x, side in gaps:
        if _uneven(x, side):
            cubes = np.maximum(side * (x - x.mean()), 0) ** 3
            if cubes.max() > cubes.sum() / 2:
                return labels[int(cubes.argmax())]
            found = ""
    return found


class _Rows:
    """Matches the rows of pandas inputs by label. Inputs without labels are matched by position."""

    def __init__(self):
        self.labels = self.name = self.plain = None

    def align(self, x, name):
        if not _is_pandas(x):
            if self.labels is None and self.plain is None:
                self.plain = name  # the first input sets the order; it has no labels
            return x
        if self.plain is not None and not x.index.is_monotonic_increasing:
            raise ValueError(
                f"the row labels of {name} are not in order, and {self.plain} has no labels to match them with; pass "
                "pandas objects for both, or .to_numpy() to match rows by position"
            )
        if self.labels is None:
            self.labels, self.name = x.index, name
        elif len(x) == len(self.labels) and not x.index.equals(self.labels):
            if not (x.index.is_unique and self.labels.is_unique and x.index.isin(self.labels).all()):
                raise ValueError(
                    f"{name} and {self.name} have different row labels; give them the same index, or pass "
                    ".to_numpy() to match rows by position"
                )
            return x.reindex(self.labels)
        return x


def _missing(x) -> bool:
    try:
        return x is None or bool(x != x)
    except TypeError:  # pandas.NA has no truth value
        return True


def _group_codes(groups, n, name="groups", unit="task"):
    """Integers 0, 1, ... for arbitrary labels."""
    labels = list(groups) if np.iterable(groups) and not isinstance(groups, (str, dict)) else []
    if len(labels) != n or np.ndim(groups) > 1 and not isinstance(labels[0], tuple):
        raise ValueError(f"{name} needs one label per {unit}")
    if any(_missing(x) for x in labels):
        raise ValueError(f"{name} contains missing labels")
    codes = {}
    return np.array([codes.setdefault(x, len(codes)) for x in labels])


def _unit_labels(rows, groups, n) -> list:
    """How a note calls each task (its row label or number) or group (its label, in the order of ``_group_codes``)."""
    if groups is not None:
        return [f"group {g}" for g in dict.fromkeys(groups)]
    return [f"row {i}" for i in range(n)] if rows.labels is None else [f"task {i}" for i in rows.labels]


MAX_DRAWS, MAX_UNITS, TAIL = 20_000, 5_000, 25
UNEVEN_SIZES = 0.75  # clusters that count as fewer than this share of their number get a note


def _share(count, n, a):
    """Exact upper limit, at level ``a``, for a share of all units that was ``count`` in the ``n`` seen."""
    count = np.asarray(count)
    return np.where(count < n, beta.isf(a, count + 1, np.maximum(n - count, 1)), 1.0)


def _pair(x):
    """The two values of right-or-wrong outcomes, which some expert has both. None if there are other values."""
    low, high = float(x.min()), float(x.max())
    both = (x.reshape(len(x), -1) == low).any(axis=0) & (x.reshape(len(x), -1) == high).any(axis=0)
    return (low, high) if low < high and both.any() and ((x == low) | (x == high)).all() else None


class _Bootstrap:
    """Confidence limits for the means of the columns of X, resampling whole groups.

    If fewer than ``MIN_TASKS`` groups lie on one side of the usual value, many resamples hold none of them and the
    studentized limit fails: it becomes as large as the data allow. ``reach`` gives the smallest and the largest value
    that a task can have in each column, infinite if unknown. Then the mean is at most the usual value plus the distance
    to the largest times the exact limit on the share of groups above, and the smaller of the two limits is used.

    A limit is the wider of the percentile and the studentized bootstrap limit. The first alone is too short when groups
    are few and their effects skewed. Limits stay within the range of the group means. Beyond ``MAX_UNITS`` independent
    units, random bundles of units are resampled; beyond ``MAX_DRAWS`` draws, tails are extended by the normal shape.
    """

    def __init__(self, X, codes, n_boot, rng, reach=None):
        if codes is None:
            sums, sizes = X, np.ones(len(X))
        else:
            sizes = np.bincount(codes).astype(float)
            sums = np.stack([np.bincount(codes, weights=c) for c in X.T], axis=1)
        unit = sums / sizes[:, None]
        self.least, self.most = unit.min(axis=0), unit.max(axis=0)
        self.reach = None
        if reach is not None and np.ptp(sizes) == 0:
            usual = np.quantile(unit, 0.5, axis=0, method="lower")
            near = 1e-9 * np.maximum(1.0, np.abs(unit).max(axis=0))
            aside = (unit < usual - near).sum(axis=0), (unit > usual + near).sum(axis=0)
            self.reach = len(unit), usual, *((x, c) for x, c in zip(reach, aside))
        if len(sizes) > MAX_UNITS:
            bundle = rng.permutation(np.arange(len(sizes)) % MAX_UNITS)
            sums = np.stack([np.bincount(bundle, weights=c) for c in sums.T], axis=1)
            sizes = np.bincount(bundle, weights=sizes)
        n, total = len(sizes), sizes.sum()
        self.mean = sums.sum(axis=0) / total
        rest = sums - self.mean * sizes[:, None]
        rest[np.abs(rest) < 1e-12 * np.abs(sums).max(axis=0)] = 0.0  # rounding, not spread
        self.se = np.sqrt((rest**2).sum(axis=0) * n / (n - 1)) / total
        self.shift = np.empty((n_boot, X.shape[1]), dtype=np.float32)
        self.t = np.empty_like(self.shift)
        step = max(1, int(2e7 // (n + 8 * X.shape[1])))
        equal = np.ptp(sizes) == 0
        for i in range(0, n_boot, step):
            w = rng.multinomial(n, np.full(n, 1 / n), size=min(step, n_boot - i)).astype(float)
            size, moved = (w @ sizes)[:, None], w @ rest
            d = moved / size
            cross = moved * sizes[0] if equal else w @ (rest * sizes[:, None])
            var = w @ rest**2 - 2 * d * cross + d**2 * (w @ sizes**2)[:, None]
            se = np.sqrt(np.maximum(var, 0) * n / (n - 1)) / size
            with np.errstate(divide="ignore", invalid="ignore"):
                t = d / np.where(se > 1e-7 * self.se, se, 0.0)
            self.shift[i : i + step], self.t[i : i + step] = d, np.where(d == 0, 0.0, t)

    def limits(self, cols, a_low, a_high):
        """Lower and upper limits of the given columns at one-sided levels ``a_low`` and ``a_high``."""
        m, se = self.mean[cols], self.se[cols]
        with np.errstate(invalid="ignore"):
            low = np.minimum(self._tail(self.shift, cols, a_low, -1), -self._tail(self.t, cols, a_low, 1) * se)
            high = np.maximum(self._tail(self.shift, cols, a_high, 1), -self._tail(self.t, cols, a_high, -1) * se)
        low, high = (np.where(se > 0, x, 0.0) for x in (low, high))
        low, high = np.clip(m + low, self.least[cols], m), np.clip(m + high, m, self.most[cols])
        return low, high

    def sure(self, cols, a_low, a_high):
        """Limits from the exact share, valid for tasks missing from the table too. Infinite where not available."""
        if self.reach is None:
            nothing = np.full(cols.stop - cols.start, np.inf)
            return -nothing, nothing
        n, usual, (least, below), (most, above) = self.reach
        return tuple(
            np.where(c[cols] < MIN_TASKS, usual[cols] + (x[cols] - usual[cols]) * _share(c[cols], n, a), side * np.inf)
            for x, c, a, side in ((least, below, a_low, -1), (most, above, a_high, 1))
        )

    def _tail(self, draws, cols, a, side):
        """Quantile of the draws that leaves a share ``a`` in the upper (side 1) or lower (side -1) tail."""
        q = max(a, TAIL / len(draws))
        method = "higher" if side > 0 else "lower"
        x = np.quantile(draws[:, cols], 1 - q if side > 0 else q, axis=0, method=method)
        return x.astype(float) * (norm.isf(a) / norm.isf(q))


def _reach(V, rv, best, pair, fees, max_gain, max_loss, width):
    """Smallest and largest value that a task can have in the columns V, U, U - V and x - V for each router x.

    Known if outcomes are right or wrong (the ``pair`` of values, less the ``fees`` of the experts), or declared by the
    caller for the gains and losses against the best expert.
    """
    k = V.shape[1]
    low, high = np.full(width, -np.inf), np.full(width, np.inf)
    low[k + 1 : 2 * k + 1] = 0.0  # hindsight never does worse
    if pair is not None:
        bottom, top = pair[0] - fees, pair[1] - fees
        low[:k], high[:k] = bottom, top
        low[k], high[k] = bottom.max(), top.max()
        high[k + 1 : 2 * k + 1] = top.max() - bottom
    if max_gain is not None:  # what the caller knows counts more than what the outcomes suggest
        high[k + 1 : 2 * k + 1] = np.inf
        high[k + 1 + best] = max_gain
    for j, x in enumerate(rv.values(), 2):
        at = k * j + 1
        if pair is not None and np.isin(x, V).all():
            low[at : at + k], high[at : at + k] = bottom.min() - top, top.max() - bottom
        if max_loss is not None:
            low[at : at + k] = -np.inf
            low[at + best] = -max_loss
    return low, high


def _smallest(boot, cols, value, alpha, family, below=0.0, above=0.0, sure=None):
    """Interval for the smallest of K means, at level alpha / family. The K limits are at least ``below`` and
    ``above`` away from their means, except for exact limits, which need no such allowance.

    The lower end is the smallest of the K lower limits: it can exceed the target only if the limit for the smallest
    mean itself fails, so K needs no correction. The upper end is corrected for K. Also returns the ends of the interval
    from the exact limits alone.
    """
    k = cols.stop - cols.start
    a = alpha / 2 / family
    low, high = boot.limits(cols, a, a / k)
    least, most = sure(a, a / k) if sure is not None else boot.sure(cols, a, a / k)
    low = np.minimum(np.maximum(np.minimum(low, boot.mean[cols] - below), least), boot.mean[cols])
    high = np.maximum(np.minimum(np.maximum(high, boot.mean[cols] + above), most), boot.mean[cols])
    interval = Interval(float(value), float(min(low.min(), value)), float(max(high.min(), value)))
    return interval, (float(least.min()), float(most.min()))


def _whole_labels(names):
    """Column names as integers if all are, also as text ("1", "2"), which is how a CSV file returns them. Else None."""
    if not names or any(isinstance(c, (bool, np.bool_)) for c in names):
        return None
    text = [re.fullmatch(r"\s*(-?\d+)(\.0+)?\s*", str(c)) for c in names]
    return [int(m[1]) for m in text] if all(text) else None


def _choices(c, names, n, router, labels):
    c = np.asarray(c)
    if c.shape != (n,):
        raise ValueError(f"router {router!r}: expected {n} choices, got shape {c.shape}")
    if c.dtype.kind == "f" and np.isfinite(c).all() and (c == np.floor(c)).all():
        c = c.astype(int)
    if c.dtype.kind in "iu":
        if labels is not None:  # integer column labels: a choice names a column, not a position
            lookup = {e: i for i, e in enumerate(labels)}
            if len(lookup) < len(labels):
                raise ValueError(f"router {router!r}: whole-number choices are ambiguous for the experts {names}")
            if not set(c.tolist()) <= set(lookup):
                raise ValueError(f"router {router!r}: some choices are not column labels of rewards")
            return np.array([lookup[x] for x in c.tolist()])
        if c.min() < 0 or c.max() >= len(names):
            raise ValueError(f"router {router!r}: expert index out of range")
        return c
    lookup = {e: i for i, e in enumerate(names)}
    try:
        return np.array([lookup[str(x)] for x in c])
    except KeyError as err:
        raise ValueError(
            f"router {router!r}: unknown expert {err}; choices are expert names or integer indices"
        ) from None


def audit(
    rewards,
    costs=None,
    *,
    margin=None,
    relative_margin=None,
    cost_weight=1.0,
    max_gain=None,
    max_loss=None,
    experts=None,
    routers=None,
    router_rewards=None,
    groups=None,
    alpha=0.05,
    n_boot=4000,
    seed=0,
) -> OneShotReport:
    """Audit the value of choosing one expert per task.

    Parameters
    ----------
    rewards : array or DataFrame, shape (tasks, experts)
        Outcome of every expert on every task (higher is better).
    costs : array, shape (tasks, experts) or (experts,), or dict of expert -> cost, optional
        Cost of each expert. Net utility is ``rewards - cost_weight * costs``.
    cost_weight : float
        Price of one unit of cost in units of reward.
    max_gain : float, optional
        Largest net gain that choosing well can bring on a single task, for example 1 if the reward is 0 or 1. If given,
        ``skip`` must also hold when a kind of task is missing from the table by chance. Recommended for small tables,
        and if only a few tasks show a gain: their values say little about the largest one.
    max_loss : float, optional
        Largest net amount that a router can lose against a fixed expert on a single task, for example 1 if the reward
        is 0 or 1. If given, ``pursue`` must also hold when a kind of task on which the router fails is missing from the
        table by chance. Recommended when rare failures could matter.
    experts : list of str, optional
        Names of the experts. By default the column names of a DataFrame, else expert_0, expert_1, ...
    margin : float, optional
        Smallest gain, in units of net utility, that would justify building a router. Declare it before looking at
        the outcomes. Without it the report has no decision.
    relative_margin : float, optional
        Margin as a fraction of the best fixed expert's absolute mean utility (the paper's LLM study uses 0.05). That
        value is itself estimated, so the audit tests the gain minus this margin (``over_margin`` in the report) and not
        the gain against a fixed number.
    routers : dict of name -> choices, optional
        Per-task choices (expert index or name) of routers. The routers must not have been fitted on these tasks. If
        the experts have whole numbers as names, also as text as in a table read from a CSV file, a whole-number choice
        is such a name and not a position.
    router_rewards : dict of name -> net utility per task, optional
        For routers with outcomes of their own, for example with a routing overhead.
    groups : array, shape (tasks,), optional
        Cluster labels when tasks are not independent (same document, user, seed ...); clusters are resampled whole. A
        few dominant clusters carry less information than their number suggests; the report gives the effective number.
    alpha : float
        Error level. Intervals have confidence 1 - alpha; ``skip`` and ``pursue`` each use alpha / 2.
    n_boot : int
        Smallest number of bootstrap draws. More are used, up to 20,000, for many experts or routers.
    seed : int
        Seed of the bootstrap.

    Notes
    -----
    Rows of pandas inputs are matched by their index, whatever their order. Different sets of labels are an error.
    Arrays and lists are matched by position.

    The hindsight oracle picks the best realized outcome of each task, so its gain is an upper bound on what any
    router can gain, and it includes luck when outcomes are noisy. A small gap is evidence against routing; a large
    gap is not evidence for it.

    Examples
    --------
    Expert B is 0.02 worse on every task, except on one task in fifty, where it is 0.5 better:

    >>> import numpy as np
    >>> a = np.random.default_rng(0).random(500)
    >>> b = a - 0.02 + 0.52 * (np.arange(500) % 50 == 0)
    >>> audit(np.column_stack([a, b]), experts=["A", "B"], margin=0.05).decision
    'skip'
    """
    rows = _Rows()
    R, cols = _table(rows.align(rewards, "rewards"), "rewards")
    if R.ndim != 2 or R.shape[1] < 2:
        raise ValueError("rewards must have shape (tasks, experts) with at least two experts")
    n, k = R.shape
    if n < 2:
        raise ValueError("at least two tasks are needed")
    _check_level(alpha)
    _check_whole("n_boot", n_boot, 1)
    if margin is not None and relative_margin is not None:
        raise ValueError("give margin or relative_margin, not both")
    for name, m in (("margin", margin), ("relative_margin", relative_margin)):
        if m is not None:
            _check_margin(name, m)
    _check_reach(max_gain=max_gain, max_loss=max_loss)
    if not (_is_number(cost_weight) and math.isfinite(cost_weight)):
        raise ValueError(f"cost_weight must be a finite number, got {cost_weight!r}")
    if cols and any(str(c).startswith("Unnamed:") for c in cols):
        raise ValueError(
            "a column named 'Unnamed: ...' looks like the row labels of a saved table, not an expert; read the file "
            "with index_col=0 or drop the column"
        )
    default = [str(c) for c in cols] if cols else [f"expert_{i}" for i in range(k)]
    names = [str(e) for e in experts] if experts is not None else default
    if len(names) != k or len(set(names)) != k:
        raise ValueError(f"expected {k} distinct expert names")
    V = R
    if isinstance(costs, dict):
        if {str(e) for e in costs} != set(names):
            raise ValueError(f"costs has other experts than rewards: {sorted({str(e) for e in costs} ^ set(names))}")
        by_name = {str(e): c for e, c in costs.items()}
        costs = np.array([by_name[e] for e in names], dtype=float)
    if costs is not None:
        per_expert = np.ndim(costs) == 1
        C, ccols = _table(costs if per_expert else rows.align(costs, "costs"), "costs")
        if C.shape not in ((n, k), (k,)):
            raise ValueError(f"costs must have shape {(n, k)} or {(k,)}, got {C.shape}")
        if per_expert and _is_pandas(costs):  # by label, except for the default index next to experts with real names
            if list(costs.index) != list(range(k)) or _whole_labels(cols):
                ccols = list(costs.index)
        if ccols and [str(c) for c in ccols] != (reference := default if cols else names):
            place = {str(c): i for i, c in enumerate(ccols)}
            if set(place) != set(reference):
                raise ValueError(f"costs has other experts than rewards: {sorted(set(place) ^ set(reference))}")
            C = C[..., [place[e] for e in reference]]
        V = R - cost_weight * C
    if groups is not None:
        groups = rows.align(groups, "groups")
    codes = None if groups is None else _group_codes(groups, n)
    n_groups = n if groups is None else int(codes.max()) + 1
    if n_groups < 2:
        raise ValueError("at least two groups are needed")
    sizes = np.ones(n) if codes is None else np.bincount(codes)
    n_eff = float(sizes.sum() ** 2 / (sizes**2).sum())  # number of equal clusters with the same information
    for name, given in (("routers", routers), ("router_rewards", router_rewards)):
        if given is not None and (hasattr(given, "columns") or not hasattr(given, "items")):
            raise ValueError(f"{name} must be a dict of name -> one entry per task, for example {{'mine': choices}}")

    U = V.max(axis=1)
    means = V.mean(axis=0)
    best = int(means.argmax())
    notes = []
    if k > n:
        notes.append(f"The table has {n} tasks and {k} experts. If its rows are the experts, transpose it.")
    for i, e in enumerate(names):
        if n > 2 and (np.diff(R[:, i]) == 1).all():
            notes.append(f"{e} counts up by 1 from task to task; if it is a task number, drop the column.")
        elif n >= MIN_TASKS and (R[:, i] == np.floor(R[:, i])).all() and len(np.unique(R[:, i])) == n:
            notes.append(f"{e} holds another whole number for every task; if it is a task number, drop the column.")

    rv = {}
    labels = _whole_labels(cols) or _whole_labels(names)
    for name, c in (routers or {}).items():
        rv[str(name)] = V[np.arange(n), _choices(rows.align(c, f"router {name!r}"), names, n, name, labels)]
    for name, x in (router_rewards or {}).items():
        if str(name) in rv:
            raise ValueError(f"router {name!r} given twice")
        x, _ = _table(rows.align(x, f"router {name!r}"), f"router {name!r}")
        if x.shape != (n,):
            raise ValueError(f"router {name!r}: expected {n} values, got shape {x.shape}")
        rv[str(name)] = x
        above = float(np.mean(x > U + 1e-12))
        if above:
            notes.append(
                f"{name} exceeds the hindsight oracle on {above:.0%} of tasks, so its outcomes come from "
                "other runs than the table and the oracle does not bound it."
            )

    chance = V.max(axis=1) > V.min(axis=1) if k == 2 else np.sort(V, axis=1)[:, -1] > np.sort(V, axis=1)[:, -2]
    for name, x in rv.items() if chance.sum() >= MIN_TASKS else ():
        hits = float((x[chance] >= U[chance]).mean())
        if hits >= 0.98:
            notes.append(
                f"{name} takes the best expert on {hits:.0%} of the tasks that have a single best one. Routers "
                "rarely do. Check that it chose without seeing the outcomes."
            )

    n_rout = max(1, len(rv))
    n_boot = max(n_boot, min(MAX_DRAWS, math.ceil(2 * TAIL * k * n_rout / alpha)))
    columns = [V, U[:, None], U[:, None] - V] + [x[:, None] - V for x in rv.values()]
    if relative_margin is not None:
        # Margin r |v| for the best value v. As v + r |v| grows with v, "gain minus margin" of x is the smallest
        # mean of x - (1 + r) V_j over the experts j if v > 0, and of x - (1 - r) V_j if v < 0.
        if means[best] == 0:
            raise ValueError("the best fixed expert has mean utility 0; give an absolute margin")
        rest = V[:, best] - means[best]
        rest = rest if codes is None else np.bincount(codes, weights=rest)
        clear = abs(means[best]) > 5 * math.sqrt((rest**2).sum()) / n
        signs = [math.copysign(1, means[best])] if clear else [1, -1]  # unclear sign: both must hold
        if -1 in signs and relative_margin >= 1:
            raise ValueError("a relative_margin of 1 or more needs a best expert with clearly positive utility")
        scaled = np.concatenate([(1 + sign * relative_margin) * V for sign in signs], axis=1)
        columns += [x[:, None] - scaled for x in (U, *rv.values())]
    fees = np.zeros(k) if costs is None else cost_weight * C
    if fees.ndim == 2 and not np.ptp(fees, axis=0).any():
        fees = fees[0]
    pair = _pair(R) if fees.ndim == 1 else None
    reach = _reach(V, rv, best, pair, fees, max_gain, max_loss, sum(x.shape[1] for x in columns))
    boot = _Bootstrap(np.concatenate(columns, axis=1), codes, n_boot, np.random.default_rng(seed), reach)
    (lo, hi), known = (f(slice(0, k + 1), alpha / 2, alpha / 2) for f in (boot.limits, boot.sure))
    middle = boot.mean[: k + 1]
    lo, hi = np.minimum(np.maximum(lo, known[0]), middle), np.maximum(np.minimum(hi, known[1]), middle)
    utilities = {e: Interval(float(means[i]), float(lo[i]), float(hi[i])) for i, e in enumerate(names)}
    oracle = Interval(float(U.mean()), float(lo[k]), float(hi[k]))
    gap = lambda j: slice(k * (j + 1) + 1, k * (j + 2) + 1)  # block j of gains over each expert
    rare, rare_loss = _unseen(n_groups, alpha, k), _unseen(n_groups, alpha, n_rout)
    spare = {"hindsight oracle": (0.0, _shortfall(U[:, None] - V, _large_swing(V, V[:, best], codes), rare))}
    swing = _large_swing(np.column_stack([V, *rv.values()]), V[:, best], codes)
    for name, x in rv.items():
        spare[name] = (_shortfall(V - x[:, None], swing, rare_loss), 0.0)
    if max_gain is not None:
        _check_seen("max_gain", max_gain, U - V[:, best], "gain")
        spare["hindsight oracle"] = (0.0, 0.0)  # the caller's bound replaces the gaps seen
    if max_loss is not None:
        for name, x in rv.items():
            _check_seen("max_loss", max_loss, V[:, best] - x, "loss")
            spare[name] = (0.0, 0.0)
    headroom, sure = _smallest(boot, gap(0), U.mean() - means[best], alpha, 1, *spare["hindsight oracle"])
    router_iv, sure_low = {}, []
    for j, (name, x) in enumerate(rv.items(), 1):
        router_iv[name], ends = _smallest(boot, gap(j), x.mean() - means[best], alpha, n_rout, *spare[name])
        sure_low.append(ends[0])
    # the allowance for tasks missing from the table, as far as the exact limit does not cover them
    reserve = 0.0 if max_gain is None else max(0.0, min(max_gain * rare, sure[1] - headroom.high))
    widest = headroom.high + reserve

    top = V == U[:, None]
    win = (top / top.sum(axis=1, keepdims=True)).mean(axis=0)
    lost = {}
    for i, e in enumerate(names):
        rest = np.delete(V, i, axis=1)
        lost[e] = float(U.mean() - rest.max(axis=1).mean())

    over = {}
    if relative_margin is not None:
        margin = relative_margin * abs(float(means[best]))
        start, wide = k * (len(rv) + 2) + 1, scaled.shape[1]

        def split(j):  # the gain and the margin apart, each at half the level, where few tasks bring the gain
            def limits(a_low, a_high):
                low, high = boot.sure(gap(j), a_low / 2, a_high / 2)
                least, most = boot.limits(slice(0, k), a_high / 2, a_low / 2)
                r = relative_margin
                low = [low - r * most if s > 0 else low + r * least for s in signs]
                high = [high - r * least if s > 0 else high + r * most for s in signs]
                return np.concatenate(low), np.concatenate(high)

            return limits

        ends = []
        for j, (name, x) in enumerate([("hindsight oracle", U), *rv.items()]):
            block = slice(start + j * wide, start + (j + 1) * wide)
            wide_by = [np.tile(s, len(signs)) if np.ndim(s) else s for s in spare[name]]
            over[name], x = _smallest(
                boot, block, x.mean() - means[best] - margin, alpha, 1 if j == 0 else n_rout, *wide_by, split(j)
            )
            ends.append(x)

        ceiling, floor = over["hindsight oracle"].high, max([over[r].low for r in rv], default=-math.inf)
        reserve = 0.0 if max_gain is None else max(0.0, min(max_gain * rare, ends[0][1] - ceiling))
        sure_low = [x[0] for x in ends[1:]]
        block = slice(start, start + wide)
        plain = [_smallest(boot, block, U.mean() - means[best] - margin, alpha, 1, sure=split(0))[0].high]
        for j, x in enumerate(rv.values(), 1):
            block = slice(start + j * wide, start + (j + 1) * wide)
            plain.append(_smallest(boot, block, x.mean() - means[best] - margin, alpha, n_rout, sure=split(j))[0].low)
    elif margin is not None:
        margin = float(margin)
        ceiling, floor = headroom.high - margin, max([i.low - margin for i in router_iv.values()], default=-math.inf)
        sure_low = [x - margin for x in sure_low]
        plain = [_smallest(boot, gap(0), U.mean() - means[best], alpha, 1)[0].high - margin]
        for j, x in enumerate(rv.values(), 1):
            plain.append(_smallest(boot, gap(j), x.mean() - means[best], alpha, n_rout)[0].low - margin)
    enough = n_eff >= MIN_TASKS
    if not enough:
        what = "for a decision" if margin is not None else "to rule out a gain"
        if n_groups < MIN_TASKS:
            notes.append(f"Only {n_groups} independent tasks; at least {MIN_TASKS} are needed {what}.")
        else:
            notes.append(
                f"The {n_groups} clusters differ so much in size that they count as {n_eff:.0f}; at least "
                f"{MIN_TASKS} are needed {what}."
            )
    elif n_eff < UNEVEN_SIZES * n_groups:
        notes.append(
            f"The {n_groups} clusters differ in size and count as {n_eff:.0f} equal ones; with skewed effects the "
            "error rate can then exceed the nominal one."
        )
    if margin is None:
        decision = NO_MARGIN
        if enough and max_gain is None:
            notes.append(
                f"Rare tasks can escape this table: a kind of task it does not contain could still make up {rare:.2g} "
                "of all tasks and add a gain of its own. If you know the largest gain a task can bring, pass max_gain."
            )
    else:
        # limits on the gain minus the margin
        no = ceiling + reserve < 0
        yes = _after_loss(floor, rare_loss, max_loss, margin) >= 0 or max(sure_low, default=-1) >= 0
        decision = UNRESOLVED if no == yes else SKIP if no else PURSUE
        if no and yes:
            notes.append(
                "The oracle bound and a router contradict each other; check that all outcomes come from the same runs."
            )
        if not enough:
            decision = UNRESOLVED
        if decision == UNRESOLVED and enough and not (no or yes):
            for name, bare, wide in (
                ("gain", plain[0] < 0, max_gain),
                ("loss", max(plain[1:], default=-1) >= 0, max_loss),
            ):
                if bare and wide is None:
                    notes.append(
                        "Only the allowance for tasks missing from this table keeps it from a decision: such a task "
                        f"could bring a {name} of {swing:.3g}, the size of the largest differences seen. If no task "
                        f"can, because that was an outlier or an error, cap such outcomes or pass max_{name}."
                    )
        few = int((U > V[:, best]).sum()) if codes is None else 0
        if decision == UNRESOLVED and enough and 0 < few < MIN_TASKS and pair is None and max_gain is None and not no:
            notes.append(
                f"Only {few} tasks have an expert better than {names[best]}, too few to limit the gain from their "
                "values alone. If you know the largest gain a task can bring, pass max_gain."
            )
        if ceiling < 0 <= ceiling + reserve:
            notes.append(
                f"The table rules out a gain of the margin, but rare tasks missing from it could add "
                f"up to {reserve:.3g}, given max_gain. More tasks would settle it."
            )
        if decision == SKIP and max_gain is None:
            notes.append(
                f"Rare tasks can escape this table: a kind of task it does not contain could still make up "
                f"{rare:.2g} of all tasks, and would change the decision if choosing well gained more than "
                f"{-ceiling / rare:.3g} on each beyond what this audit allows for. If you know the largest gain a task "
                "can bring, pass max_gain."
            )
        if floor >= 0 and not yes:
            notes.append(
                f"The table shows a gain of the margin, but rare tasks missing from it, up to {rare_loss:.2g} of all, "
                f"on which a router loses {max_loss:.3g} (max_loss) could undo it. More tasks would settle it."
            )
        if decision == PURSUE and max_loss is None and not max(sure_low) >= 0:
            notes.append(
                f"Rare failures can escape this table: a kind of task it does not contain could still make up "
                f"{rare_loss:.2g} of all tasks, and would change the decision if the router lost more than "
                f"{(1 - rare_loss) * floor / rare_loss - margin:.3g} on each. If you know the largest loss a "
                "task can bring, pass max_loss."
            )
    gaps, word = [(U - V[:, best], 1)], "gain"
    if decision == PURSUE:
        gaps, word = [(x - V[:, best], -1) for x in rv.values()], "loss"
    elif decision != SKIP:  # nothing is decided, so every comparison counts; an outlier may even set the best expert
        gaps += [(x - V[:, best], side) for x in [*V.T, *rv.values()] for side in (1, -1)]
        word = "differences between the choices"
    if codes is not None:
        gaps = [(np.bincount(codes, weights=x), side) for x, side in gaps]
    if (heavy := _heaviest(gaps, _unit_labels(rows, groups, n))) is not None:
        who = f"A few {'tasks' if codes is None else 'groups'} carry"
        who = f"{heavy[0].upper()}{heavy[1:]} alone carries" if heavy else who
        what = (
            "the error rate can exceed the nominal one"
            if decision in (SKIP, PURSUE)
            else "the limits are less reliable"
        )
        notes.append(f"{who} much of the {word}, so {what}. Check for errors; more tasks would help.")
    return OneShotReport(
        names,
        n,
        n_groups,
        names[best],
        utilities,
        oracle,
        headroom,
        router_iv,
        {e: float(w) for e, w in zip(names, win)},
        lost,
        margin,
        decision,
        1 - alpha,
        notes,
        relative_margin,
        over,
        n_eff,
        widest if enough else None,
    )
