# How far to trust an answer

Rates are from `ERROR_RATES.md` in the [archive of the paper](https://doi.org/10.5281/zenodo.25742459) unless another source is named. Each is the share of wrong
answers in 1,000 simulated audits per case. The true value lies at the margin or just below it, where mistakes are easiest.

## Agreement with the paper's code

The decision rules for repeated decisions are those of the paper. The tests compare the package with the paper's own analysis
code on 60 synthetic scenarios with three answers each, and a script in the archive on raw data of 8 market-making
configurations at 3 margins. They agree once the following deliberate differences are allowed for. The raw data of the second
check are not public, so you cannot repeat that part.

1. "Deploy: yes" needs a lower bound at the margin, as in the final paper; the script asked only for an estimate
   (`deploy_rule="estimate"`).
2. If the data contradict themselves (a "yes" and a "no" both hold), the package says "unresolved", the script "no".
3. "Opportunity: yes" also follows if the selected schedule alone gains the margin. The script looks at managers only.
4. The upper limit behind a "no" is higher when gains are skewed.
5. No limit rests on the absence of rare runs: each allows for a kind of run that is missing by chance.
6. A selection set with fewer than 30 seeds gives no answer.

Of the 180 answers in the scenarios, 5 differ with the default settings: 3 for the second reason (the scenarios are random numbers,
some of them inconsistent), 1 for the first and 1 for the third. With `deploy_rule="estimate"` 4 differ. A test pins these counts.

## Repeated decisions

- **"Deploy: yes"** was wrong in at most 2.5% of audits with evenly spread outcomes. The estimate rule was wrong in up to 48%.
- **A gain over the selected schedule is not feedback value.** The selected schedule may not be the best one. With 30
  selection seeds this reading was wrong in 9.5% of audits, with 100 in 2.0%, with 1,000 in none.
- **"Opportunity: yes" can come from a manager or from the schedule**, each at 5%. If both gain almost the margin, it was
  wrong in 6 to 9% of audits.
- **"Schedule: yes"** was wrong in at most 6.3% (nominal: 5%), also when the schedule loses a lot in 1% of the runs. With
  `max_loss` it was at most 1.1%.
- **Clusters.** With ten related runs per cluster, a "no" was wrong in 24 to 33% of audits without labels and in 1.9 to 3.8% with
  them. For "deploy: yes" the rates were 18 to 33% and at most 3.7%. With clusters of 1 to 9 runs and a gain that depended on
  their size, a wrong "no" to schedule value came in 2.4 to 5.3%.
- **Problems with exact answers.** `audit_additive` and `paired=True` came after the paper. On random problems, 900 for
  `audit_additive` and 500 for the paired bound, they gave no wrong answer. (With the older `deploy_rule="estimate"`, which the
  protocol had fixed, 2 of 900 answers on deployment were wrong.) The [protocol](https://doi.org/10.5281/zenodo.25742459) was fixed before the
  runs; the paired bound was added later and tested on the same problems. On
  [300 further problems](https://doi.org/10.5281/zenodo.25742459), with predictions fixed first, `audit_schedules` certified feedback
  value in 41 of the 45 that have it with the paired bound and in 33 without. Of 1,200 answers each, 1 and 0 were wrong.
- **Two published benchmarks with known optima.** [150 audits](https://doi.org/10.5281/zenodo.25742459) of DACBench's LeadingOnes
  task and QGym's criss-cross network, each at margins of 5 and 1%, settled 845 of 1,200 questions with the paired bound and
  830 without. No answer was wrong.

## One decision per task

- **The one-shot audit is an extension** of the paper's hindsight bound and fresh-seed test to a table of tasks, with
  bootstrap intervals. With a true gain exactly at the margin, `skip` should be wrong in at most 2.5% of audits. With two
  experts we measured 1.6 to 2.7% for independent tasks and moderate gains (1,000 simulated audits per case), 1.9 to 3.6%
  for skewed clusters of equal size, and 2.1 to 5.2% when a few clusters are much larger than the rest. The report warns
  if unequal sizes make the clusters count as fewer than 75% of their number, which covers those cases.
- **Experts who mostly agree are hard to tell apart in small tables.** With 2 to 30 experts and 0/1 rewards that differ on
  2 to 14% of the tasks, `skip` was wrong in at most 1.3% of audits if on average four or more tasks separated the experts,
  and in 5 to 8% if only two or three did. With costs that vary by task, `skip` was wrong in at most 3.3% of audits in nine
  of ten cases, and in 6.4% in the tenth (500 tasks, differences on 0.4% of them, an average cost of 0.05). The "no" of
  repeated decisions had similar rates. With `max_gain` (1, or with costs 1 plus the largest difference in cost) no
  `skip` rate exceeded 0.7%.
- **Without a margin** the report says which gains are ruled out, if there are 30 tasks or more. If one expert gains 1 on 5% of
  the tasks and loses 0.1 on the rest, that limit was too low in 21% of 500 audits with 30 tasks, 7% with 50 and at most 1.2%
  from 100: a small table can miss every such task. With `max_gain` it was too low in at most 1.2% for every size.

## How much data a decision needs

"Unresolved" is a common answer in small tables. These rates are for two experts, right-or-wrong outcomes and a margin of 0.05.
The best possible router is among the tested ones, so real routers will need more data for `pursue`.

| True gain of the best router | Correct answer | 100 tasks | 300 tasks | 1,000 tasks |
|---|---|---|---|---|
| a tenth of the margin | `skip` | 58 to 61% | 100% | 100% |
| half the margin | `skip` | 9 to 10% | 38% | 96 to 97% |
| 1.5 margins | `pursue` | 7 to 12% | 39 to 41% | 89% |
| 2 margins | `pursue` | 37 to 43% | 90 to 91% | 100% |

With five experts, 100 tasks never gave `skip`. In `audit_additive` with three decisions per run, "feedback: yes" at 1.5 margins
came in 45% of audits with 100 seeds and in 90% with 300.

## Rare cases and heavy tails

- **Pass `max_gain` if rare tasks or runs could bring much of the gain.** The audits allow for a kind of task that your
  data miss, but only of a size that your data show. If 1% of the tasks bring the whole gain and are unlike the rest,
  `skip` was wrong in 62% of audits with 50 tasks, 15% with 200 and none with 1,000. For repeated decisions, "no" was
  wrong in 56% with 30 seeds, 27% with 100 and 3% from 300. With `max_gain` (the most one task or run can bring; 1 when
  the reward is 0 or 1 without costs) every such rate was at most 2.3%, but larger margins or more data are then
  needed for a "no".
- **Pass `max_loss` if a manager could fail badly now and then.** With a manager that picks well but loses 1 to 1.5 on 1%
  of the cases, `pursue` and "deploy: yes" were wrong in at most 6% of audits. A router that always picks the cheapest
  expert, saves a little on every task and rarely loses 1 is harder to judge: `pursue` was wrong in at most 4.8% and
  "deploy: yes" in 2.1 to 11.3%. With one to twenty managers that each fail
  in a share of the cases of their own, `pursue` was wrong in at most 0.5% and a "yes" in at most 7.4%. With `max_loss`
  (the most a manager can lose in one task or run) no rate exceeded 0.5%.
- **The allowance has a price.** If one expert fails spectacularly now and then, the audits assume that the best one could
  too, until the data show otherwise. Drop hopeless experts, cap the loss of a failure, or pass `max_gain`.
- **Heavy tails raise the error of `skip` and "no".** With lognormal gains (standard deviation of the logarithm 1), `skip`
  was wrong in 1.3 to 2.3% of audits and "no" in 2.9 to 4.1% with 30 to 300 seeds. With 1.5 the rates were 7.7% with
  30 tasks and 5.7% with 100, and 9.9 and 7.9%. The report warns when a few cases carry much of the gain or loss.
