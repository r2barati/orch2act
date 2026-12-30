"""Interval plots of the two reports: what was gained, what could be gained at most, and the margin."""

from __future__ import annotations

import textwrap

INK, MUTED, GRID, TESTED, BOUND = "#191919", "#666666", "#e3e3e3", "#257de0", "#f47230"


def shorten(name, most=48):
    """A long name, cut in the middle."""
    return name if len(name) <= most else f"{name[: most // 2]}…{name[-most // 2 + 1 :]}"


def _intervals(rows, margin, title, xlabel, ax):
    """rows: (label, Interval, is_upper_bound), drawn top to bottom."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(7, 1.75 + 0.42 * len(rows)), layout="constrained")
    y = range(len(rows))[::-1]
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    if margin is not None:
        ax.axvline(margin, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.annotate(
            f"margin {margin:.3g}",
            (margin, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, 2),
            textcoords="offset points",
            color=MUTED,
            fontsize=9,
            va="bottom",
        )
    for yi, (_label, i, upper) in zip(y, rows):
        c = BOUND if upper else TESTED
        ax.plot([i.low, i.high], [yi, yi], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(i.value, yi, "D" if upper else "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
        ax.annotate(
            f"{i.value:.3g}",
            (max(i.high, i.value), yi),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
            zorder=4,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"),
        )
    ax.set_yticks(list(y), [textwrap.fill(shorten(r[0]), 24) for r in rows], color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel(xlabel, color=MUTED)
    wide = 72 if own else max(24, int(ax.get_window_extent().width / ax.figure.dpi * 72 / 5.2))  # characters of 10 pt
    title = "\n".join(textwrap.fill(line, wide) for line in title.split("\n"))
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=18)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    for t in ax.get_yticklabels():
        t.set_color(INK)
    for s in ax.spines.values():
        s.set_visible(False)
    if len({r[2] for r in rows}) == 2:
        handles = [
            Line2D([], [], color=TESTED, marker="o", lw=2, label="tested, attainable"),
            Line2D([], [], color=BOUND, marker="D", lw=2, label="hindsight upper bound"),
        ]
        style = dict(handles=handles, frameon=False, fontsize=9, labelcolor=MUTED)
        if own:
            ax.figure.legend(loc="outside lower center", ncols=2, **style)
        else:
            ax.legend(loc="best", **style)
    ax.margins(x=0.1)
    return ax


def plot_oneshot(report, ax=None):
    rows = [(name, i, False) for name, i in report.routers.items()]
    rows.append(("hindsight oracle", report.headroom, True))
    return _intervals(
        rows,
        report.margin,
        f"Gain over the best fixed expert, {shorten(report.best_fixed)}\nDecision: {report.decision.replace('_', ' ')}",
        f"net utility per task, {report.confidence:.0%} intervals",
        ax,
    )


def plot_schedules(report, ax=None):
    rows = [("selected schedule", report.schedule_gain, False)]
    rows += [(name, d["fixed"], False) for name, d in report.gains.items()]
    rows.append(("hindsight bound", report.headroom, True))
    a = report.answers
    return _intervals(
        rows,
        report.margin,
        f"Gain over the selected fixed expert, {shorten(report.fixed)}\n"
        f"Opportunity: {a['opportunity']}. Schedule: {a['schedule']}. Feedback: {a['feedback']}. "
        f"Deploy a manager: {a['deploy']}.",
        f"value per run, {report.confidence:.0%} intervals",
        ax,
    )
