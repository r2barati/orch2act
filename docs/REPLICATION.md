# Replicating and re-auditing with orch2act

Many papers report that a router, selector or manager could gain, or did gain, over a single expert. Where the outcomes of
every expert on every task are public, `orch2act` checks such a claim in minutes, without running a model again.

It can answer three questions about existing work:

1. **Is there room?** Could any router over these experts gain the margin, or does even hindsight rule it out?
2. **Does the router gain it?** Is its lead over the best fixed expert, chosen from the same data, at least the margin?
3. **Is it the router, or something simpler?** Does a rule that needs no model, such as one expert per benchmark or one plan
   per run, gain as much?

It cannot recreate outcomes, repair a biased benchmark, or show that a new router would fail.

## Fix the environment

Pin the version, so that others get your numbers. The commands below work once version 0.1.0 is on PyPI. Until then,
replace `"orch2act==0.1.0"` with `"orch2act @ git+https://github.com/r2barati/orch2act"`.

With [uv](https://docs.astral.sh/uv/) nothing needs to be installed first:

```bash
uv run --with "orch2act==0.1.0" --with pandas python audit.py
```

With pip:

```bash
pip install "orch2act==0.1.0" pandas
```

Bootstrap intervals use a fixed seed. Store the report with the version and the checksum of the data file:

```python
import hashlib, json, pathlib
from importlib.metadata import version

record = {
    "orch2act": version("orch2act"),
    "data_sha256": hashlib.sha256(pathlib.Path("outcomes.csv").read_bytes()).hexdigest(),
    "report": report.to_dict(),
}
pathlib.Path("audit.json").write_text(json.dumps(record, indent=1))
```

## Before you trust a router: what did it know?

The audit takes a router's choices as given. It cannot see that they were fitted on information that did not exist yet when
the choice was made. Tasks that share a time period, a document or a source need a split along that line.

We made this mistake ourselves. On the M4 forecasting competition, a small random forest that picks a method per series
appeared to beat the winner of the competition. Its random folds had let it learn from other series of the same years.
Trained on earlier series only, it no longer showed a gain on yearly series
([protocol and check](https://doi.org/10.5281/zenodo.25742459)).

If a simple router beats years of published work, suspect the split first.

## Recipe 1: a released table of results

Most releases have one row per task and expert. Pivot it. A missing outcome is an error, not a zero: decide first whether
to drop the task or the expert, and report how many.

```python
>>> import pandas as pd
>>> from orch2act import audit
>>> rows = pd.DataFrame(
...     [(task, expert, 1.0 if task % 10 < wins else 0.0)
...      for task in range(300) for expert, wins in (("small", 6), ("medium", 7), ("large", 8))],
...     columns=["task", "expert", "correct"])
>>> table = rows.pivot(index="task", columns="expert", values="correct")
>>> audit(table, margin=0.02).decision      # whatever a small model solves, the large one solves too
'skip'

```

## Recipe 2: a published router

Pass its choices. Add the simple rule it should beat, fitted on other tasks. Here the "router" only recognizes which benchmark
a question came from, so a lookup table does as well:

```python
>>> import numpy as np
>>> benchmark = np.repeat(["code", "law"], 300)
>>> hard = np.tile(np.arange(300) % 5 == 0, 2)
>>> outcomes = pd.DataFrame({"coder": np.where(benchmark == "code", ~hard, hard),
...                          "lawyer": np.where(benchmark == "law", ~hard, hard)}).astype(float)
>>> lookup = np.where(benchmark == "code", "coder", "lawyer")
>>> report = audit(outcomes, margin=0.05, routers={"published": lookup.copy(), "lookup": lookup})
>>> report.decision, report.routers["published"].value == report.routers["lookup"].value
('pursue', True)

```

Report both gains. If the lookup explains the lead, the choice is one expert per benchmark, not one per question.

## Recipe 3: repeated runs, several questions per document

Tasks that share a dataset, document, user or repository are not independent. Name the cluster, or the intervals are too
narrow. Clusters count, not tasks: 30 is the minimum for a decision, and with 30 to 60 clusters of very uneven effects a `skip`
is wrong a little more often than the nominal 2.5% ([measured rates](https://doi.org/10.5281/zenodo.25742459)):

```python
>>> dataset = np.repeat(np.arange(60), 10)
>>> audit(outcomes, margin=0.05, groups=dataset).n_groups
60

```

## Recipe 4: a stream, where choices do not change the data

Forecasts, detectors or models that are switched over time, while the data arrive regardless. Log what every expert would have
earned at every step, for many independent streams:

```python
>>> from orch2act import audit_additive
>>> g = np.random.default_rng(0)
>>> regime = g.integers(2, size=(800, 1))                          # which model fits this stream
>>> r = np.stack([regime == 0, regime == 1], axis=2) * np.ones((800, 12, 1))
>>> follow = np.where(regime == 0, r[:, :, 0], r[:, :, 1])         # start with model 0, then follow the first outcome
>>> follow[:, 0] = r[:, 0, 0]
>>> report = audit_additive(r[:400], r[400:], margin=1.0, managers={"follow": follow[:400].sum(axis=1)})
>>> report.answers["feedback"]
'yes'

```

One long stream is one observation. Cut it into independent periods, or say that the result holds for that stream only.

## Recipe 5: a simulator, where choices change what comes next

Controllers, dispatching rules, trained policies. `audit_simulator` runs every sequence for you; the README has an
example. The comparison with the best *schedule* is what most papers on switching leave out.

## Areas

*Audited*: we did it, see the [archive](https://doi.org/10.5281/zenodo.25742459). *Tested*: studied in the
paper. *Open*: the format fits, nobody has tested it with this package.

**One choice per task: `audit`**

| Area | Experts, task | Released outcomes | Watch out for | Status |
|---|---|---|---|---|
| Language-model routing | models, prompt | RouterBench | gains that only reflect which benchmark a prompt came from | audited |
| Algorithm selection | solvers, instance | ASlib | cost of computing features | audited |
| Forecasting | methods, time series | M4 competition | series share a period: split routers by time | audited |
| Tabular learning | model families, dataset | TabArena | few datasets; splits of one dataset are related | audited |
| Software agents | agents, repository issue | SWE-bench submissions | pool picked from the leaderboard; one run per issue | open |
| Language-model evaluation | models, question | HELM, statistics per instance | models scored on different subsets | open |
| Machine translation | systems, segment | WMT human ratings | raters differ; segments share a document | open |
| Search | retrieval methods, query | TREC runs, where released | often about 50 queries, too few for a small margin | open |
| Human-AI teams | a model and human readers, case | labels of each reader | the reader's time is a cost | open |
| Tool selection | tools or none, request | your own logs of every tool | live tools change between runs | open |

**Repeated choices**

| Area | Experts, cadence | Use | Watch out for | Status |
|---|---|---|---|---|
| Controller switching (inventory, buildings, queues, market making) | controllers, blocks | `audit_simulator` | the next expert inherits the state | tested |
| Algorithm configuration | parameter settings, blocks | `audit_simulator` | a schedule is a strong baseline | tested |
| Models that continue each other's text | models, segments | `audit_schedules` | cache the generations | tested, one task |
| Forecasts, detectors or signals on a stream | models, period | `audit_additive` | one stream is one observation | open |
| Model cascades | models by cost, escalation | `audit_schedules` | the schedule is a fixed escalation depth | open |
| Multi-agent workflows | agents, turn | `audit_schedules` | sequences multiply; cache the generations | tested, one small case ([agent](https://doi.org/10.5281/zenodo.25742459)) |
| Skills in reinforcement learning and robotics | policies, every k steps | `audit_simulator` | results hold for the simulator | open |
| Traffic signals, dispatching | plans or rules, period | `audit_simulator` | replay the same demand | open |

Check the license and terms of released data before you use or redistribute them.

Logs that record only the expert that was chosen do not suffice: the audit needs every expert on every task.

Did you audit something? [Tell us](https://github.com/r2barati/orch2act/issues), including results that say *skip* or
*unresolved*.
