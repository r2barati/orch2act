# Contributing

Bug reports, new audits of public data and corrections are welcome.

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -m "not slow"       # about a minute
pytest                     # everything, five to ten minutes; the slow tests repeat audits to measure error rates
```

- **Decision rules.** A change to a rule needs a reason, a test against exact or simulated truth, and an entry in the
  changelog. Rules marked as the paper's must keep matching `tests/paper_reference.json`.
- **New rules** never replace a paper rule by default. Add them as an option.
- **Audits of public data.** Fix the margin, the routers and the predictions in a protocol before you run them. Report
  every table, including those that fail.
- **Claims.** Do not describe a hindsight gap as value that a router can gain.

Report a wrong decision with the smallest table or simulator that shows it.
