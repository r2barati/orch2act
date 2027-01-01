<div align="center">

<img src="docs/images/logo.png" width="130" alt="Orch2Act">

# Orch2Act

### Before you build an orchestrator, find out whether there is anything to orchestrate

[![Paper](https://img.shields.io/badge/Paper-Findings%20of%20AAMAS%202027-2a5fc4.svg)](https://arxiv.org/abs/2612.49512) [![arXiv](https://img.shields.io/badge/arXiv-2612.49512-b31b1b.svg)](https://arxiv.org/abs/2612.49512)
[![Data and studies](https://img.shields.io/badge/Zenodo-data%20and%20studies-1a8f7a.svg)](https://doi.org/10.5281/zenodo.25742459)
[![Tests](https://github.com/r2barati/orch2act/actions/workflows/test.yml/badge.svg)](https://github.com/r2barati/orch2act/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/r2barati/orch2act/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://github.com/r2barati/orch2act/blob/main/pyproject.toml)

<p align="center">
  <a href="#news">News</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#key-findings">Key Findings</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#what-to-rely-on">What to Rely On</a> ·
  <a href="#replicate-a-published-result">Replication</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

---

## News

- **Paper:** *Orch2Act: Is There Anything to Orchestrate?* is accepted to the **Findings of AAMAS 2027**; preprint on arXiv: [arXiv:2612.49512](https://arxiv.org/abs/2612.49512).
- **Software:** version 0.1.0 is the first release.
- **Archive:** the data, protocols and studies are on Zenodo: [doi:10.5281/zenodo.25742459](https://doi.org/10.5281/zenodo.25742459).

---

## Overview

<div align="center">

**168 test problems with a known optimum | 7 domains in the paper | 32 solver portfolios and 24 language-model tables re-audited**

</div>

You have several experts (models, tools, agents, solvers, controllers) and wonder whether a router or manager that
chooses among them would beat simply using the best one. `orch2act` answers that from outcomes you can collect before
building it: an upper bound on what any orchestrator could gain, the gain of the ones you have, and a decision against
a margin you declare.

<div align="center">
<img src="docs/images/overview.png" width="95%" alt="From a table of outcomes, over what could be gained, to the answers skip, pursue or unresolved">
</div>

### What's included

| Your situation | Use |
|---|---|
| One choice per task: route a prompt, pick a tool or a solver | [`audit`](#one-decision-per-task) |
| Choices repeat during a run, and you can replay every sequence of experts | [`audit_simulator`, `audit_schedules`](#repeated-decisions) |
| Choices repeat, there are too many sequences, and a choice does not change later rewards | [`audit_additive`](#many-experts-or-many-decisions) |

- **Decision rules with error control**, for a gain, for the value of a fixed schedule and for the value of feedback
- **Bundled data**: outcomes of three language models on math problems, from the paper
- **Guides**: [method](https://github.com/r2barati/orch2act/blob/main/docs/METHOD.md),
  [reliability](https://github.com/r2barati/orch2act/blob/main/docs/RELIABILITY.md) and
  [replication of published results](https://github.com/r2barati/orch2act/blob/main/docs/REPLICATION.md)

---

## Key Findings

### The same gap can mean opposite things

<div align="center">
<img src="docs/images/routing_gap.png" width="80%" alt="Share of the hindsight gap that a simple router gained">
</div>

We audited two public benchmarks. Hindsight leaves room almost everywhere in both. A simple router is shown to gain a 5%
margin in 19 of 32 solver portfolios (ASlib), and in none of 24 tables of a single language-model benchmark
(RouterBench). With all RouterBench prompts pooled, it does so at the highest of three prices only, where a lookup of the
best model per benchmark does so too. The gap alone does not tell you which case you are in. Protocol, tables and limits are in the [archive of the paper](https://doi.org/10.5281/zenodo.25742459); this study
came after the paper and is not part of it.

### Some gains need no feedback, and some gaps cannot be reached

In the paper, a manager chooses among experts again and again. All gains are in multiples of the margin.

| Domain | Hindsight gap | What it means |
|---|---:|---|
| Queueing, criss-cross network | 7.25 | The best possible manager gains only 0.14. |
| Building control, operating modes | 0.22 | Even hindsight gains too little. |
| Inventory, repeated orders | 1.9 | One schedule fixed in advance gains all of it on the held-out runs. |
| Building control, setpoints | 1.3 to 10.3 | Feedback is worth the margin in 11 of 14 climates (added after acceptance). |
| Three language models on math problems | 2.4 to 10.0 | No tested manager gains. Open whether a better one could. |

On 168 simulated market-making problems with a known optimum, no certified answer was wrong. More than half of the
questions about feedback stayed open.

---

## Installation

```bash
pip install "orch2act[plot]"
```

The latest version from GitHub:

```bash
pip install "orch2act[plot] @ git+https://github.com/r2barati/orch2act"
```

---

## Quick Start

### One decision per task

Give a table with the outcome of every expert on every task.

```python
from orch2act import audit

report = audit(rewards=expert_rewards, costs=expert_costs, margin=0.02)  # both: tasks x experts
report.summary()
report.plot()
```

Try it on the outcomes bundled with the package, three language models answering 400 math problems (start of the
output; an explanation and notes follow):

```python
from orch2act import audit, datasets

data = datasets.load_llm_routing()
rewards, costs = data.one_model("evaluation")
audit(rewards, costs, experts=data.models, relative_margin=0.05).summary()
```

```text
Orch2Act one-shot audit: 400 tasks, 3 experts, 95% intervals

Net utility of each fixed expert
  Qwen2.5-0.5B      0.5563 [0.5059, 0.606]   best on 65% of tasks
  Qwen2.5-1.5B      0.746 [0.7038, 0.7844]   best on 26% of tasks
  Qwen2.5-3B        0.7738 [0.7404, 0.8022]   best on 9% of tasks  <- best fixed
  hindsight oracle  0.8805 [0.8508, 0.9046]

Gain over the best fixed expert
  hindsight oracle  0.1067 [0.09221, 0.1357]   (upper bound, not attainable value)

Decision: UNRESOLVED
```

| Decision | Meaning |
|---|---|
| `skip` | Even a perfect per-task choice gains less than the margin. Use the best fixed expert. |
| `pursue` | A router you supplied (`routers={"mine": choices}`) is shown to gain at least the margin. |
| `unresolved` | Neither is shown. |
| `no_margin` | You declared no margin. With 30 tasks or more, the report still says which gains are ruled out. |

<details>
<summary><b>Inputs, noise and related tasks</b></summary>

Pandas inputs are matched by row and column labels; arrays and lists by position.

**A large oracle gap is never reported as a reason to build a router.** The oracle sees the outcome before choosing,
and with noisy outcomes part of its gain is luck. Only a router tested on tasks it was not fitted on can show that the
gain is attainable.

**Tasks count as independent unless you say otherwise.** Clustered tasks (several questions per document, several runs
per seed) need `groups=`. `help(audit)` describes every option.

</details>

### Repeated decisions

When an expert is chosen again and again during a run, a manager can beat the best fixed expert merely by following a
plan that needed no observation. `audit_schedules` separates the two, using the decision rules of the paper:

```python
from orch2act import audit_simulator

report = audit_simulator(
    simulate,  # simulate(policy, seed) -> value of one full run
    n_experts=3,
    horizon=4,  # all 3**4 sequences are run on every seed
    margin=0.5,
    managers={"mine": my_policy},  # my_policy(step, observation) -> expert index
    selection_seeds=range(500),
    evaluation_seeds=range(500, 1000),
    fresh_seeds=range(1000, 2000),
)
report.summary()
```

It answers yes, no or unresolved to four questions:

| Answer | Question |
|---|---|
| `opportunity` | Can orchestration gain the margin over the best fixed expert? |
| `schedule` | Can a schedule fixed in advance gain it, without feedback? (added after the paper) |
| `feedback` | Can feedback gain the margin over the best schedule? |
| `deploy` | Can a manager gain it over the expert and schedule you would otherwise deploy? |

If you already have the outcomes, call `audit_schedules` with them. Runnable examples:
[a queue simulator](https://github.com/r2barati/orch2act/blob/main/examples/simulator_feedback.py),
[eight tools over fifty steps](https://github.com/r2barati/orch2act/blob/main/examples/additive_tools.py) and
[the paper's language models](https://github.com/r2barati/orch2act/blob/main/examples/llm_routing.py).

<details>
<summary><b>Related seeds, stored runs, context and a stronger rule</b></summary>

**Seeds count as independent too.** If some belong together, such as runs on questions from one document, name their
clusters: `clusters=` (and `fresh_clusters=` for the fresh seeds). With ten related runs per cluster, leaving out the labels
raised wrong "no" answers from at most 4% to between 24 and 33%.

**Runs are kept.** `report.runs` holds every outcome, so a new margin or `max_gain` needs no new runs:
`audit_schedules(**report.runs, margin=0.8, max_gain=2)`. For a slow simulator, run the census once and save it:

```python
import numpy as np
from orch2act import audit_schedules, enumerate_sequences, run_census

sequences = enumerate_sequences(3, 4)  # 3 experts, 4 decisions
selection = run_census(simulate, sequences, range(500))
evaluation = run_census(simulate, sequences, range(500, 1000))
np.savez("census.npz", selection=selection, evaluation=evaluation)
audit_schedules(evaluation, selection, n_experts=3, margin=0.5)
```

If your managers see information before a run, such as the task text, a "yes" on feedback includes what that
information is worth. Compare them with the best schedule per context too.

A one-shot table cannot answer the feedback question: it holds no schedules. Add `paired=True` to also run your
managers on the evaluation seeds. When feedback was worth twice the margin, this certified
it in 94% of [repeated audits](https://doi.org/10.5281/zenodo.25742459), against 37% for the
paper's rule. Just below the margin it was wrong in 1.2%.

</details>

### Many experts or many decisions

Ten experts and a hundred decisions give 10^100 schedules. If a choice changes neither later rewards nor later
observations, none of them needs to be run: log what every expert would have earned at every decision.

```python
from orch2act import audit_additive

report = audit_additive(
    evaluation,
    selection,  # rewards: seeds x decisions x experts, on two disjoint seed sets
    margin=0.5,
    switch_cost=0.1,  # every change of expert costs switch_cost
    managers={"mine": my_values},  # value of your manager on each evaluation seed
)
```

If choices do change the state (stock, queues, a partial solution), this shortcut is wrong. Use `audit_schedules`.

---

## What to rely on

- **Declare the margin before you see results**, and use fresh tasks or seeds to test a router. A gain over the one schedule
  that you selected is not feedback value; `feedback` compares with every schedule.
- **Name what belongs together** with `groups=` or `clusters=`. Unlabeled clusters are the easiest way to a wrong answer.
- **Pass `max_gain` and `max_loss` if you know them**: the most that one task or run can gain or lose. With rewards of 0 or
  1 and no costs, both are 1. Your data cannot show a rare case that they miss, and the audits otherwise allow only for
  cases as large as those they have seen. They also help when few tasks show a gain or a loss.
- **Use enough data.** Fewer than 30 tasks, clusters or seeds never give an answer. A few hundred are a good start.
- **Read the notes.** The report names the rare gain or loss that would change its decision, and the task that carries
  much of a difference.

In simulated audits with a true value at or just below the margin, wrong answers were about as frequent as the nominal
2.5 or 5%, or rarer, for even and moderately skewed gains. They were more frequent for rare gains without `max_gain`, for very
heavy tails, for clusters of very different size, and for small tables in which few tasks tell the experts apart. On 150 audits of two published benchmarks with known optima, no answer
was wrong. [How far to trust an answer](https://github.com/r2barati/orch2act/blob/main/docs/RELIABILITY.md) has all rates, the
hard cases, and the differences from the paper's own code.

---

## Replicate a published result

Where a benchmark has released the outcome of every expert on every task, an audit takes minutes and no new runs. The
[replication guide](https://github.com/r2barati/orch2act/blob/main/docs/REPLICATION.md) has tested recipes and a list of areas:
language models, algorithm selection, forecasting, tabular learning, software agents, translation, search, control and more.

The audit takes a router's choices as given. Check yourself that the router used only what was known at decision time.

---

## Where it has been tested

The paper tested the method on language-model routing, building control, queueing, market making and other sequential
problems. After the paper we audited public benchmarks for algorithm selection, language models, forecasting and tabular
learning, and ran one small agent study: three specialized 1.5B models that take turns on math problems and use a tool.
Larger multi-agent systems, tool selection and mixtures of experts have the same data format, but are untested.

The [method guide](https://github.com/r2barati/orch2act/blob/main/docs/METHOD.md) explains the quantities, the rules
and how to choose a margin and seeds.

Data, protocols and code of all studies are in the [archive of the paper](https://doi.org/10.5281/zenodo.25742459).

---

## Citation

If you use Orch2Act, please cite the paper:

```bibtex
@inproceedings{barati2027orch2act,
  title     = {Orch2Act: Is There Anything to Orchestrate? Bounding the Value of Expert Orchestration},
  author    = {Barati, Reza and Hu, Qinmin Vivian},
  booktitle = {Findings of the 26th International Conference on Autonomous Agents and Multiagent Systems (AAMAS 2027)},
  year      = {2027},
  eprint    = {2612.49512},
  archivePrefix = {arXiv},
}
```

## License

The code is under the MIT license. The bundled outcomes are correctness and token counts of Qwen2.5-Instruct models on
GSM8K problems (MIT); they contain no question or model text. The 0.5B and 1.5B models are under Apache 2.0, the 3B model
under the Qwen Research License. Check that license before commercial use of outcomes generated with it.
