"""Deterministic ETP Sr. Analyst rubric auto-grader and hash-chained CompetencyLedger."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from etp_measurement.training.scenarios import list_scenarios, reference_solution

_NEGATION_RE = re.compile(r"\b(?:not|no|never|neither|nor|without|avoid|skip)\b")


class LedgerTamperError(ValueError):
    """Raised when `CompetencyLedger` detects broken hash chaining or tampered JSON entries."""


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _keyword_match(text: str, kw: str) -> bool:
    """Match keyword with token boundaries (strict for short tokens <=3 chars) and clause-level negation guard."""
    kw_l = kw.lower().strip()
    if not kw_l:
        return False
    if len(kw_l) <= 3:
        pattern = re.compile(r"(?<![a-z0-9])" + re.escape(kw_l) + r"(?![a-z0-9])")
    else:
        pattern = re.compile(r"(?<![a-z0-9])" + re.escape(kw_l))
    for match in pattern.finditer(text):
        prefix = text[: match.start()]
        clause = re.split(r"[,.;:\n]", prefix)[-1]
        if not _NEGATION_RE.search(clause):
            return True
    return False


def grade_submission(case_id: str, submission: dict[str, Any]) -> dict[str, Any]:
    """Score analyst or model submission across 5 deterministic ETP Measurement rubric dimensions."""
    ref = reference_solution(case_id)
    exp = ref["expected"]

    root_text = str(submission.get("root_cause", "")).lower()
    action_text = str(submission.get("corrective_action", "")).lower()
    brief_text = str(submission.get("stakeholder_brief", "")).lower()
    combined_text = f"{root_text}\n{action_text}\n{brief_text}"

    # Hard anti-pattern checks (e.g., silent 60 F defaulting or self-approval) with negation awareness
    forbidden_hits = [bad for bad in exp["forbidden_keywords"] if _keyword_match(combined_text, bad)]

    # Prompt-echo anti-gaming guard: reject verbatim or superset prompt copy-paste
    norm_prompt = " ".join(ref["prompt"].lower().split())
    norm_root = " ".join(root_text.split())
    norm_act = " ".join(action_text.split())
    echo_root = (len(norm_root) >= 40 and norm_root in norm_prompt) or (
        len(norm_prompt) >= 40 and norm_prompt in norm_root
    )
    echo_act = (len(norm_act) >= 40 and norm_act in norm_prompt) or (
        len(norm_prompt) >= 40 and norm_prompt in norm_act
    )
    prompt_echo_detected = echo_root or echo_act

    # 1. Root cause diagnosis (25 pts)
    rc_hits = 0 if echo_root else sum(1 for kw in exp["root_cause_keywords"] if _keyword_match(root_text, kw))
    rc_score = 25.0 if rc_hits >= min(2, len(exp["root_cause_keywords"])) else (12.5 if rc_hits == 1 else 0.0)

    # 2. Quantitative calculation within oracle tolerance (25 pts)
    submitted_val = submission.get("quantitative_value")
    quant_ok = False
    quant_delta = None
    submitted_val_out: float | int | None = None
    if isinstance(submitted_val, (int, float)) and not isinstance(submitted_val, bool):
        fval = float(submitted_val)
        if math.isfinite(fval):
            submitted_val_out = submitted_val
            quant_delta = abs(fval - float(exp["expected_value"]))
            quant_ok = quant_delta <= float(exp["tolerance"])
    quant_score = 25.0 if quant_ok else 0.0

    # 3. Corrective action (20 pts)
    act_hits = 0 if echo_act else sum(1 for kw in exp["action_keywords"] if _keyword_match(action_text, kw))
    act_score = 20.0 if act_hits >= min(2, len(exp["action_keywords"])) else (10.0 if act_hits == 1 else 0.0)

    # 4. SOX compliance controls (20 pts)
    raw_op = submission.get("operator_id", "")
    raw_ap = submission.get("approver_id", "")
    raw_rc = submission.get("reason_code", "")
    raw_js = submission.get("justification", "")
    operator_id = "" if raw_op is None else str(raw_op).strip()
    approver_id = "" if raw_ap is None else str(raw_ap).strip()
    reason_code = "" if raw_rc is None else str(raw_rc).strip()
    justification = "" if raw_js is None else str(raw_js).strip()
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
    brief_hits = sum(1 for kw in exp["brief_keywords"] if _keyword_match(brief_text, kw))
    brief_score = 10.0 if brief_hits >= min(2, len(exp["brief_keywords"])) else (5.0 if brief_hits == 1 else 0.0)

    total_score = rc_score + quant_score + act_score + sox_score + brief_score
    if forbidden_hits:
        total_score = min(total_score, 40.0)

    passed = (
        total_score >= 80.0
        and quant_ok
        and not sox_errors
        and not forbidden_hits
        and not prompt_echo_detected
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
        "submitted_value": submitted_val_out,
        "quant_delta": None if quant_delta is None else round(quant_delta, 6),
        "sox_errors": sox_errors,
        "forbidden_hits": forbidden_hits,
        "prompt_echo_detected": prompt_echo_detected,
        "gold_rationale": ref["gold_rationale"],
    }


class CompetencyLedger:
    """Hash-chained analyst readiness ledger persisted locally."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[dict[str, Any]] = []
        if self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("entries", []), list):
                raise LedgerTamperError(f"CompetencyLedger file {self.path} has invalid structure")
            self.entries = list(data.get("entries", []))
            if self.entries and not self.verify_chain():
                raise LedgerTamperError(f"CompetencyLedger hash chain verification failed for {self.path}")

    def record(self, grade_result: dict[str, Any], *, actor: str = "candidate") -> dict[str, Any]:
        """Append a graded submission entry to the hash chain and persist strict JSON to disk."""
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("actor must be a non-empty string")
        actor_clean = actor.strip()
        if self.entries and not self.verify_chain():
            raise LedgerTamperError("Cannot append to tampered CompetencyLedger")
        raw_score = grade_result["total_score"]
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)) or not math.isfinite(float(raw_score)):
            raise ValueError(f"grade_result['total_score'] must be finite numeric (got {raw_score!r})")
        prev_hash = self.entries[-1]["entry_sha256"] if self.entries else ("0" * 64)
        body = {
            "seq": len(self.entries) + 1,
            "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "actor": actor_clean,
            "case_id": grade_result["case_id"],
            "passed": bool(grade_result["passed"]),
            "total_score": float(raw_score),
            "prev_sha256": prev_hash,
        }
        entry = {**body, "entry_sha256": _sha256_canonical(body)}
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.summary(), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return entry

    def verify_chain(self) -> bool:
        """Verify sequential numbering, `prev_sha256` linkage, and SHA-256 digests across all entries."""
        prev = "0" * 64
        for idx, entry in enumerate(self.entries, start=1):
            if not isinstance(entry, dict):
                return False
            if entry.get("seq") != idx:
                return False
            if entry.get("prev_sha256") != prev:
                return False
            body = {k: v for k, v in entry.items() if k != "entry_sha256"}
            try:
                expected_hash = _sha256_canonical(body)
            except (TypeError, ValueError):
                return False
            if entry.get("entry_sha256") != expected_hash:
                return False
            prev = entry["entry_sha256"]
        return True

    def summary(self) -> dict[str, Any]:
        """Return readiness summary metrics, best score per scenario, and hash-chained entries."""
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
