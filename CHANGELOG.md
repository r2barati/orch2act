# Changelog

## 0.1.0

First release.

- `audit`: one decision per task, from a table of outcomes.
- `audit_schedules`, `audit_simulator`: repeated decisions, with the decision rules of the paper.
- `audit_additive`: repeated decisions whose rewards add up, for any number of experts and decisions. Added after the paper.
- `paired=True`: a stronger bound on feedback value. Added after the paper.
- `schedule`: a fourth answer, whether a fixed schedule gains the margin. Added after the paper.
- Protection against rare gains and losses (`max_gain`, `max_loss`) and related tasks or seeds (`groups`, `clusters`).
- The paper's language-model routing outcomes as a bundled dataset, a tutorial and a replication guide.

`docs/RELIABILITY.md` lists the differences from the paper's own code.
