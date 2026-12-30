"""orch2act: is there anything to orchestrate?

``audit``            one decision per task: a table of rewards (and costs), tasks x experts
``audit_schedules``  repeated decisions: a census of expert sequences, plus managers on fresh seeds
``audit_simulator``  the same, running your simulator for you
``audit_additive``   repeated decisions whose rewards add up: any number of experts and decisions, no census
"""

from . import datasets
from .oneshot import OneShotReport, audit
from .sequential import (
    ScheduleReport,
    additive_values,
    audit_additive,
    audit_schedules,
    audit_simulator,
    best_additive_schedule,
    enumerate_sequences,
    run_census,
    run_policies,
    select_schedule,
)

__version__ = "0.1.0"
__all__ = [
    "audit",
    "OneShotReport",
    "audit_schedules",
    "audit_simulator",
    "audit_additive",
    "ScheduleReport",
    "enumerate_sequences",
    "best_additive_schedule",
    "additive_values",
    "run_census",
    "run_policies",
    "select_schedule",
    "datasets",
    "__version__",
]
