"""Deterministic ETP Sr. Analyst rubric auto-grader and hash-chained CompetencyLedger."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from etp_measurement.training.scenarios import list_scenarios, reference_solution


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def grade_submission(case_id: str, submission: dict[str, Any]) -> dict[str, Any]:
    """Score analyst or model submission across 5 deterministic ETP Measurement rubric dimensions."""
    ref = reference_solution(case_id)
    exp = ref["expected"]

    root_text = str(submission.get("root_cause", "")).lower()
    action_text = str(submission.get("corrective_action", "")).lower()
    brief_text = str(submission.get("stakeholder_brief", "")).lower()
    combined_text = f"{root_text} {action_text} {brief_text}"

    # Hard anti-pattern checks (e.g., silent 60 F defaulting or self-approval)
    forbidden_hits = [bad for bad in exp["forbidden_keywords"] if bad in combined_text]

    # 1. Root cause diagnosis (25 pts)
    rc_hits = sum(1 for kw in exp["root_cause_keywords"] if kw in root_text)
    rc_score = 25.0 if rc_hits >= min(2, len(exp["root_cause_keywords"])) else (12.5 if rc_hits == 1 else 0.0)

    # 2. Quantitative calculation within oracle tolerance (25 pts)
    submitted_val = submission.get("quantitative_value")
    quant_ok = False
    quant_delta = None
    if isinstance(submitted_val, (int, float)) and not isinstance(submitted_val, bool):
        quant_delta = abs(float(submitted_val) - float(exp["expected_value"]))
        quant_ok = quant_delta <= float(exp["tolerance"])
    quant_score = 25.0 if quant_ok else 0.0

    # 3. Corrective action (20 pts)
    act_hits = sum(1 for kw in exp["action_keywords"] if kw in action_text)
    act_score = 20.0 if act_hits >= min(2, len(exp["action_keywords"])) else (10.0 if act_hits == 1 else 0.0)

    # 4. SOX compliance controls (20 pts)
    operator_id = str(submission.get("operator_id", "")).strip()
    approver_id = str(submission.get("approver_id", "")).strip()
    reason_code = str(submission.get("reason_code", "")).strip()
    justification = str(submission.get("justification", "")).strip()
    sox_errors: list[str] = []
    if not operator_id:
        sox_errors.append("missing operator_id")
    if not reason_code:
        sox_errors.append("missing reason_code")
    if len(justification) < 8:
        sox_errors.append("justification too short (<8 chars)")
    if "distinct_approver" in exp["sox_requirements"]:
        if not approver_id or approver_id.lower() == operator_id.lower():
            sox_errors.append("SOX-M03 requires approver_id distinct from operator_id")
    sox_score = 20.0 if not sox_errors else 0.0

    # 5. Stakeholder escalation brief (10 pts)
    brief_hits = sum(1 for kw in exp["brief_keywords"] if kw.lower() in brief_text)
    brief_score = 10.0 if brief_hits >= min(2, len(exp["brief_keywords"])) else (5.0 if brief_hits == 1 else 0.0)

    total_score = rc_score + quant_score + act_score + sox_score + brief_score
    if forbidden_hits:
        total_score = min(total_score, 40.0)

    passed = (
        total_score >= 80.0
        and quant_ok
        and not sox_errors
        and not forbidden_hits
    )
    return {
        "case_id": case_id,
        "passed": passed,
        "total_score": round(total_score, 2),
        "breakdown": {
            "root_cause": rc_score,
            "quantitative_accuracy": quant_score,
            "corrective_action": act_score,
            "sox_compliance": sox_score,
            "stakeholder_brief": brief_score,
        },
        "expected_metric_name": exp["metric_name"],
        "expected_value": exp["expected_value"],
        "submitted_value": submitted_val,
        "quant_delta": None if quant_delta is None else round(quant_delta, 6),
        "sox_errors": sox_errors,
        "forbidden_hits": forbidden_hits,
        "gold_rationale": ref["gold_rationale"],
    }


class CompetencyLedger:
    """Hash-chained analyst readiness ledger persisted locally."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[dict[str, Any]] = []
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries = list(data.get("entries", []))

    def record(self, grade_result: dict[str, Any], *, actor: str = "candidate") -> dict[str, Any]:
        prev_hash = self.entries[-1]["entry_sha256"] if self.entries else ("0" * 64)
        body = {
            "seq": len(self.entries) + 1,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "actor": actor,
            "case_id": grade_result["case_id"],
            "passed": grade_result["passed"],
            "total_score": grade_result["total_score"],
            "prev_sha256": prev_hash,
        }
        entry = {**body, "entry_sha256": _sha256_canonical(body)}
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return entry

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for entry in self.entries:
            if entry.get("prev_sha256") != prev:
                return False
            body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            if entry.get("entry_sha256") != _sha256_canonical(body):
                return False
            prev = entry["entry_sha256"]
        return True

    def summary(self) -> dict[str, Any]:
        best_by_case: dict[str, dict[str, Any]] = {}
        for e in self.entries:
            cid = e["case_id"]
            if cid not in best_by_case or e["total_score"] >= best_by_case[cid]["total_score"]:
                best_by_case[cid] = {"passed": e["passed"], "total_score": e["total_score"]}
        total_cases = len(list_scenarios())
        passed_cases = sum(1 for v in best_by_case.values() if v["passed"])
        return {
            "schema": "etp-measurement.competency-ledger.v1",
            "chain_valid": self.verify_chain(),
            "attempt_count": len(self.entries),
            "cases_passed": passed_cases,
            "cases_total": total_cases,
            "readiness_pct": round((passed_cases / total_cases) * 100.0, 1) if total_cases else 0.0,
            "best_by_case": best_by_case,
            "entries": self.entries,
        }
