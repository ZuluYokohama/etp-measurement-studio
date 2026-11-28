"""12-case ETP Sr. Analyst fault-injection training scenarios and deterministic auto-grader."""

from etp_measurement.training.grader import CompetencyLedger, LedgerTamperError, grade_submission
from etp_measurement.training.scenarios import build_scenario, list_scenarios, reference_solution

__all__ = [
    "CompetencyLedger",
    "LedgerTamperError",
    "build_scenario",
    "grade_submission",
    "list_scenarios",
    "reference_solution",
]
