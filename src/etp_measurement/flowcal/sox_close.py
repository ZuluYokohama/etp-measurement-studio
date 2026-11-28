"""SOX measurement compliance controls (M01-M04), period close, and Prior Period Adjustments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from etp_measurement.standards.oracle_bridge import liquid_adapter


class SoxViolationError(ValueError):
    """Raised when a SOX measurement control gate rejects an unsafe edit, variance, or close."""


def _req_sox_str(val: Any, name: str) -> str:
    """Validate that `val` is a string and return it stripped, raising SoxViolationError on non-strings."""
    if not isinstance(val, str):
        raise SoxViolationError(f"SOX violation: {name} must be a non-empty string (got {val!r})")
    return val.strip()


@dataclass(frozen=True)
class PriorPeriodAdjustment:
    """Non-destructive PPA ledger entry binding revised close to prior immutable Merkle root."""

    ppa_id: str
    system_id: str
    prior_close_id: str
    prior_merkle_root_sha256: str
    revised_close_id: str
    revised_merkle_root_sha256: str
    prior_gain_loss_bbl: float
    revised_gain_loss_bbl: float
    delta_gain_loss_bbl: float
    author_id: str
    approver_id: str
    reason_code: str
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the PPA restatement record."""
        return asdict(self)


class SoxCloseManager:
    """Enforces SOX-M01..M04 over `LiquidMeasurementAdapter` close & PPA workflows."""

    def __init__(self, adapter: liquid_adapter.LiquidMeasurementAdapter) -> None:
        self.adapter = adapter
        self.edit_authors: set[str] = set()
        self.variance_explanations: dict[str, dict[str, str]] = {}
        self.ppa_ledger: list[PriorPeriodAdjustment] = []

    def apply_governed_estimate(
        self,
        *,
        overlay_id: str,
        reading_id: str,
        actor: str,
        reason_code: str,
        justification: str,
        ingestion_time: str,
        status_kind: str = "estimated",
        override_T: float | None = None,
        override_P: float | None = None,
        override_indicated_volume: float | None = None,
    ) -> liquid_adapter.EstimateOverlay:
        """SOX-M01: Require explicit actor, reason code, and justification; never overwrite raw readings."""
        actor_s = _req_sox_str(actor, "actor")
        reason_s = _req_sox_str(reason_code, "reason_code")
        just_s = _req_sox_str(justification, "justification")
        if not actor_s or not reason_s or len(just_s) < 8:
            raise SoxViolationError(
                "SOX-M01 violation: actor, reason_code, and >=8-char justification are mandatory for estimates/edits"
            )
        self.edit_authors.add(actor_s.lower())
        return self.adapter.apply_controlled_estimate(
            overlay_id=overlay_id,
            reading_id=reading_id,
            actor=actor_s,
            reason=f"[{reason_s}] {just_s}",
            ingestion_time=ingestion_time,
            status_kind=status_kind,
            override_T=override_T,
            override_P=override_P,
            override_indicated_volume=override_indicated_volume,
        )

    def register_prover_author(self, actor: str) -> None:
        """Register an analyst who authored a meter-factor proving edit so SOX-M03 enforces segregation."""
        actor_s = _req_sox_str(actor, "actor")
        if not actor_s:
            raise SoxViolationError("SOX-M01 violation: actor cannot be empty")
        self.edit_authors.add(actor_s.lower())

    def record_variance_explanation(
        self,
        *,
        system_id: str,
        actor: str,
        root_cause_code: str,
        explanation: str,
    ) -> None:
        """Record a SOX-M02 root-cause explanation for a system whose |L&G|% exceeds threshold."""
        sys_s = _req_sox_str(system_id, "system_id")
        actor_s = _req_sox_str(actor, "actor")
        code_s = _req_sox_str(root_cause_code, "root_cause_code")
        exp_s = _req_sox_str(explanation, "explanation")
        if not sys_s or not actor_s or not code_s or len(exp_s) < 10:
            raise SoxViolationError("SOX-M02 violation: variance explanation requires actor, root_cause_code, and detail")
        self.variance_explanations[sys_s] = {
            "actor": actor_s,
            "root_cause_code": code_s,
            "explanation": exp_s,
        }

    def close_with_sox_controls(
        self,
        *,
        period_start: str,
        period_end: str,
        approver_id: str,
        closed_at: str,
        threshold_pct_override: float | None = None,
    ) -> tuple[liquid_adapter.PeriodCloseSnapshot, dict[str, Any]]:
        """Execute period close after validating SOX-M02 (variance) & SOX-M03 (segregation of duties)."""
        limit_override: float | None = None
        if threshold_pct_override is not None:
            if (
                isinstance(threshold_pct_override, bool)
                or not isinstance(threshold_pct_override, (int, float))
                or not math.isfinite(float(threshold_pct_override))
                or float(threshold_pct_override) <= 0.0
            ):
                raise SoxViolationError(
                    f"SOX-M02 violation: threshold_pct_override must be finite > 0 (got {threshold_pct_override!r})"
                )
            limit_override = float(threshold_pct_override)

        approver_s = _req_sox_str(approver_id, "approver_id")
        norm_approver = approver_s.lower()
        if not norm_approver:
            raise SoxViolationError("SOX-M03 violation: approver_id cannot be empty")
        if norm_approver in self.edit_authors:
            raise SoxViolationError(
                f"SOX-M03 segregation-of-duties violation: author {approver_id!r} cannot self-approve period close"
            )

        comm_balances = [
            b
            for b in self.adapter.balances.values()
            if b.manifest_ref == self.adapter.settlement_manifest.content_hash
            and b.period_start == period_start
            and b.period_end == period_end
        ]
        if not comm_balances:
            raise SoxViolationError(
                f"SOX-M02 violation: no commercial balances computed for {period_start}..{period_end}"
            )
        for bal in comm_balances:
            limit = limit_override if limit_override is not None else bal.unaccounted_threshold_pct
            if abs(bal.gain_loss_pct) > limit and bal.system_id not in self.variance_explanations:
                raise SoxViolationError(
                    f"SOX-M02 violation: system {bal.system_id} |L&G|={abs(bal.gain_loss_pct):.4f}% exceeds {limit:.2f}% "
                    "without documented variance explanation"
                )

        prior_snap = self.adapter.close_snapshots[-1] if self.adapter.close_snapshots else None
        current_gl = {
            b.system_id: b.gain_loss_nsv
            for b in comm_balances
        }
        snap, rcpt = self.adapter.close_period(
            period_start=period_start,
            period_end=period_end,
            closed_by=approver_id,
            closed_at=closed_at,
        )

        sox_report = {
            "close_id": snap.close_id,
            "merkle_root_sha256": snap.merkle_root_sha256,
            "prior_merkle_root_sha256": prior_snap.merkle_root_sha256 if prior_snap else None,
            "consistency_proof_nodes": len(snap.consistency_proof_from_prior),
            "segregation_of_duties_verified": True,
            "edit_authors": sorted(self.edit_authors),
            "approver_id": approver_id,
            "variance_explanations": dict(self.variance_explanations),
            "receipt_id": rcpt.receipt_id,
            "system_gain_loss_snapshot": current_gl,
        }
        return snap, sox_report

    def record_ppa_restatement(
        self,
        *,
        ppa_id: str,
        system_id: str,
        prior_snap: liquid_adapter.PeriodCloseSnapshot,
        prior_gain_loss_bbl: float,
        revised_snap: liquid_adapter.PeriodCloseSnapshot,
        revised_gain_loss_bbl: float,
        author_id: str,
        approver_id: str,
        reason_code: str,
        explanation: str,
    ) -> PriorPeriodAdjustment:
        """Append a SOX-M01/M03/M04 compliant Prior Period Adjustment linking revised close to prior Merkle root."""
        ppa_s = _req_sox_str(ppa_id, "ppa_id")
        sys_s = _req_sox_str(system_id, "system_id")
        author_s = _req_sox_str(author_id, "author_id")
        reason_s = _req_sox_str(reason_code, "reason_code")
        exp_s = _req_sox_str(explanation, "explanation")
        if not ppa_s or not sys_s or not author_s or not reason_s:
            raise SoxViolationError("SOX-M01 violation: ppa_id, system_id, author_id, and reason_code are required")
        if len(exp_s) < 8:
            raise SoxViolationError("SOX-M01 violation: PPA explanation must be at least 8 characters")
        norm_author = author_s.lower()
        approver_s = _req_sox_str(approver_id, "approver_id")
        norm_approver = approver_s.lower()
        if not norm_approver:
            raise SoxViolationError("SOX-M03 violation: approver_id cannot be empty")
        if norm_author == norm_approver:
            raise SoxViolationError("SOX-M03 violation: PPA author and approver must be distinct")
        if norm_approver in self.edit_authors:
            raise SoxViolationError(
                f"SOX-M03 segregation-of-duties violation: edit author {approver_id!r} cannot approve PPA restatement"
            )
        if revised_snap.prior_merkle_root_sha256 != prior_snap.merkle_root_sha256:
            raise SoxViolationError("SOX-M04 violation: revised snapshot must chain from prior Merkle root")
        for val_name, val in (
            ("prior_gain_loss_bbl", prior_gain_loss_bbl),
            ("revised_gain_loss_bbl", revised_gain_loss_bbl),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise SoxViolationError(f"SOX-M01 violation: {val_name} must be finite numeric (got {val!r})")
        prior_gl_f = float(prior_gain_loss_bbl)
        revised_gl_f = float(revised_gain_loss_bbl)
        self.edit_authors.add(norm_author)
        ppa = PriorPeriodAdjustment(
            ppa_id=ppa_id,
            system_id=system_id,
            prior_close_id=prior_snap.close_id,
            prior_merkle_root_sha256=prior_snap.merkle_root_sha256,
            revised_close_id=revised_snap.close_id,
            revised_merkle_root_sha256=revised_snap.merkle_root_sha256,
            prior_gain_loss_bbl=round(prior_gl_f, 4),
            revised_gain_loss_bbl=round(revised_gl_f, 4),
            delta_gain_loss_bbl=round(revised_gl_f - prior_gl_f, 4),
            author_id=author_id,
            approver_id=approver_id,
            reason_code=reason_code,
            explanation=explanation,
        )
        self.ppa_ledger.append(ppa)
        return ppa
