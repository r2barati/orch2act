# Method guide

## Four values

For a pool of experts, a set of decision times and a cost of switching:

| Value | Meaning |
|---|---|
| best fixed expert | use one expert throughout |
| best schedule | a sequence of experts chosen before the run |
| best manager | any rule that chooses while watching the run |
| hindsight | the best sequence of each run, chosen after seeing it |

Each is at least as large as the one above it. The gap from the first to the third is what orchestration can gain. Its
first part, up to the schedule, needs no feedback. Hindsight is only a ceiling: a large gap to it proves nothing.

## Four questions

| Question | "yes" needs | "no" needs |
|---|---|---|
| **opportunity**: can any manager gain the margin over the best fixed expert? | a manager's or the selected schedule's lower bound over every fixed expert reaches the margin | the hindsight gap over the selected expert is below the margin |
| **schedule**: can a schedule gain it over the best fixed expert, without feedback? | the selected schedule's lower bounds over every fixed expert reach the margin | every schedule's upper bound over the selected expert, or the hindsight gap, is below the margin |
| **feedback**: can any manager gain it over the best schedule? | a manager's lower bound minus an upper bound on the best schedule reaches the margin | hindsight is less than the margin above the selected expert or the selected schedule |
| **deploy**: can a manager gain it over the expert and schedule you selected? | simultaneous lower bounds on its gain over both reach the margin | as for feedback |

The paper has no rule for the question about schedules. It was added after acceptance and scored on the paper's 168 validation
configurations: no wrong answer at half, one or two margins.

"Feedback" means everything that one schedule for all runs cannot do. If your managers see information *before* a run, such as
the task text or the month, a schedule chosen per context may gain the same without watching the run. Compare your manager
with the best schedule per context before you credit feedback during the run.

Everything else is *unresolved*. That is a statement about the evidence, not about the experts. So are all answers if any
set has fewer than 30 seeds.

How often answers were wrong in simulations, and where the rules differ from the paper's code:
[How far to trust an answer](RELIABILITY.md).

Each rule has a 5% error level of its own. No correction is made for asking four questions, or for auditing many problems.
"Opportunity: yes" has two ways to come about, a manager or a schedule that gains the margin, because a "yes" to schedule value
implies it. Each has its own 5% level. If both gain almost the margin, a wrong "yes" is more frequent: 6 to 9% in a test, where 10% is the nominal limit.
The submitted version of the paper used a weaker rule for "deploy: yes": a significant gain *estimated* at or above the margin.
`deploy_rule="estimate"` reproduces it. It is wrong up to half the time when the true gain is just below the margin.

## Rare gains and rare losses

A kind of run that is missing from your seeds cannot be seen in them, and even one that occurs once or twice is badly measured.
This can break both answers:

- **"No" and `skip`:** the whole gain may come from a few runs. Pass `max_gain`, the most that choosing well can bring in one
  run, and a "no" must also hold with it.
- **"Yes" and `pursue`:** a manager may pick well almost always and fail badly in one run out of a hundred. Pass `max_loss`, the
  most that a manager can lose against a fixed expert or schedule in one run, and a "yes" must also hold with it.

If the reward is 0 or 1 and nothing has a cost, both are 1. A value below a gain or loss in your data is an error.

Without them, the audits still do not trust a limit of zero. With n runs, a kind of run that makes up a share u = 1 -
(0.025 / k)^(1 / n) of all runs can be missing by chance; k is the number of experts, routers or managers, each of which
gives chance another try. A limit is therefore never closer to the estimate than u times a typical large gap between
experts in your data (half of the sum of squared differences comes from gaps of this size or more), less the gains or losses of that size
that the data already show. For 100 tasks, ten experts and 0/1 rewards that is 0.058. This fades as the data grow. It
cannot help if the rare cases are far larger than anything you have seen, so the report also says how large a gain or loss
would change the answer. On the 144 random market-making configurations of the paper, at three margins, the allowance
changed none of the 1,296 answers. (The runs behind this count are not public, so you cannot repeat it from this release.)

If few tasks or runs show a gain, their values say little about the size of the others, and a resampled limit can become as
wide as the data allow. Where the largest possible gain is known, because outcomes are right or wrong or because you pass
`max_gain`, and fewer than 30 cases show a gain, the audits use an exact limit: that largest gain times the Clopper-Pearson
limit for the share of such cases. It counts cases that are missing by chance, so nothing is added to it. For the losses of
a router in `audit` the same holds with `max_loss`. In other tables the report asks for `max_gain` when this would matter.

Gains often come from a few runs even when none is missing. The usual interval then ends too low. Behind a "no", its upper
limit therefore carries a term for skewness and is never below a studentized bootstrap limit. With heavy tails the error
rate can still exceed the nominal one, and the report warns when a few runs carry much of the gain or loss.

## Before you start

1. **Margin.** The smallest gain that would pay for building and running a manager, in the units of your outcome. Fix it
   before you see results.
2. **Seeds.** Use separate sets to select the expert and schedule, to evaluate, to train managers and to test them. Start
   with a few hundred each. More seeds narrow the intervals, but do not lower a loose hindsight bound.
3. **Independent units.** Every interval counts tasks and seeds as independent. If some belong together (questions on one
   document, issues of one repository, runs that share a data set), name their clusters: `groups=` in `audit`,
   `clusters=` and `fresh_clusters=` in the other audits. Whole clusters are then the units. At least 30 are needed, more
   if their sizes differ, and no cluster may appear in two of the seed sets.
4. **Complete runs.** Run every sequence from the same initial state and seed, to the end. Taking the best expert of
   each step from separate runs ignores that experts change the state, and the result bounds nothing.
5. **Randomness.** A run must depend on the sequence and the seed alone. For language models, cache the generations.

## Which audit

- One choice per task: `audit`.
- Every sequence can be run: `audit_schedules`, or `audit_simulator` to run them for you. `experts ** decisions` runs per
  seed are feasible up to about a thousand sequences.
- Too many sequences, and a choice changes neither later rewards nor later observations: `audit_additive`.
- Too many sequences, and choices do change the state: only gains over the expert and schedule you selected can be
  certified. No method here settles the feedback question.

## Share random numbers between schedules

Hindsight picks the luckiest schedule of each seed. If the runs of one seed differ only through the choices, for example because
all experts face the same arrivals and service times, luck differs less and the hindsight bound is tighter. In a queueing
network this alone turned "unresolved" into "no".

One condition is required, not optional: on each seed, two schedules that agree up to a decision must produce the same states and
observations up to that decision. Restarting every run from the same seed is enough. If each schedule has a random stream of its
own, the hindsight value can fall below what a manager earns, and a "no" would be wrong. Managers must not see random numbers still
to come.

## The paired bound

The paper compares a manager's fresh-seed value with an upper bound on every schedule. If you also run the managers on the
evaluation seeds, a sharper comparison is possible: the lower bound of the manager's gain over each schedule, seed by seed.
The smallest of these bounds is a valid lower bound on feedback value. The truly best schedule is one of those compared, and
the smallest bound cannot exceed the bound against it. So no correction for the number of schedules is needed, only for the
number of managers. Just below the margin it was wrong in 1.2% of 2,400 audits. `audit_simulator(paired=True)` and the argument `evaluation_managers` of `audit_schedules` use it.
A manager's "opportunity: yes" then comes from the same kind of comparison with the fixed experts, on the evaluation and fresh
seeds together, and a "feedback: yes" must pass that comparison too. On its own seeds no manager can earn more than hindsight; if one does, the audit stops with an error. The usual
reason is a forgotten switching cost.

## The grouped bound

`audit_additive` covers problems with too many schedules to list, so neither the paper's rule nor the paired bound
applies. The grouped bound splits the evaluation seeds into groups and takes the best schedule *within* each group. On
average this is at least as good as the best schedule, so a manager's lead over it, measured on the same seeds,
understates the value of feedback. A Student interval over the groups needs no correction for the number of schedules.
Mak, Morton and Wood (Operations Research Letters 24, 1999) introduced the idea for stochastic programs.

The number of groups is a trade-off. In a small group the best schedule profits from luck, which makes the bound loose; few
groups make the interval wide. The default is one group per 200 seeds, at least 5 and at most 20. If you set `groups`
yourself, do so before you see results. If at most 1,000 schedules exist, `audit_additive` computes the value of each
from the step rewards and uses the paired bound instead, without new runs. In a test with 81 schedules and a feedback value of
1.25 margins, this gave a "yes" in 59% of 200 audits with 400 seeds and in 99% with 1,000. Five groups gave 6 and 57%,
twenty groups none.

## A tighter hindsight bound, if you know the simulator's transition probabilities

Hindsight profits from luck: it picks the sequence whose noise happened to be favorable. You can remove much of that luck. Take
any function `h(t, state)` that equals the terminal reward at the end, for example a rough estimate of the value to go. Score each
step of a run by

    E[reward + h(t+1, next state) | state, expert] - h(t, state)

instead of by its realized reward, and add `h(0, start)` to the total. No manager can gain from the noise you removed, so every
schedule and every manager keeps its expected value. The best sequence per seed is still an upper bound, and usually a much
lower one (Brown, Smith and Sun, Operations Research 58, 2010). A poor `h` loosens the bound but never makes it wrong.

Pass these scores to `audit_schedules` as `evaluation`, and the scores of your managers' runs on the same seeds as
`evaluation_managers`. Leave the fresh outcomes as they are. In the paper's market-making test this settled 79 of 96
feedback questions instead of 42, none wrong. At two margins it certified feedback value in 98% of repeated audits,
against 94% for the paired bound without adjusted scores and 37% for the paper's rule
([protocol and results](https://doi.org/10.5281/zenodo.25742459)).

## Reading "unresolved"

- A manager gains, but not by the margin: a better manager might.
- No manager gains, and hindsight is far above: the gap may be luck, or your managers may be weak.
- In both cases deploy the best certified option, and report the interval between the best manager and hindsight.
