"""SOX measurement compliance controls (M01-M04), period close, and Prior Period Adjustments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from etp_measurement.standards.oracle_bridge import liquid_adapter


class SoxViolationError(ValueError):
    """Raised when a SOX measurement control gate rejects an unsafe edit, variance, or close."""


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
        if not actor.strip() or not reason_code.strip() or len(justification.strip()) < 8:
            raise SoxViolationError(
                "SOX-M01 violation: actor, reason_code, and >=8-char justification are mandatory for estimates/edits"
            )
        self.edit_authors.add(actor.strip().lower())
        return self.adapter.apply_controlled_estimate(
            overlay_id=overlay_id,
            reading_id=reading_id,
            actor=actor,
            reason=f"[{reason_code}] {justification}",
            ingestion_time=ingestion_time,
            status_kind=status_kind,
            override_T=override_T,
            override_P=override_P,
            override_indicated_volume=override_indicated_volume,
        )

    def register_prover_author(self, actor: str) -> None:
        if actor.strip():
            self.edit_authors.add(actor.strip().lower())

    def record_variance_explanation(
        self,
        *,
        system_id: str,
        actor: str,
        root_cause_code: str,
        explanation: str,
    ) -> None:
        if not actor.strip() or not root_cause_code.strip() or len(explanation.strip()) < 10:
            raise SoxViolationError("SOX-M02 violation: variance explanation requires actor, root_cause_code, and detail")
        self.variance_explanations[system_id] = {
            "actor": actor,
            "root_cause_code": root_cause_code,
            "explanation": explanation,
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
        norm_approver = approver_id.strip().lower()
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
        for bal in comm_balances:
            limit = threshold_pct_override if threshold_pct_override is not None else bal.unaccounted_threshold_pct
            if abs(bal.gain_loss_pct) > limit and bal.system_id not in self.variance_explanations:
                raise SoxViolationError(
                    f"SOX-M02 violation: system {bal.system_id} |L&G|={abs(bal.gain_loss_pct):.4f}% exceeds {limit:.2f}% "
                    "without documented variance explanation"
                )

        prior_snap = self.adapter.close_snapshots[-1] if self.adapter.close_snapshots else None
        prior_gl = {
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
            "system_gain_loss_snapshot": prior_gl,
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
        if author_id.strip().lower() == approver_id.strip().lower():
            raise SoxViolationError("SOX-M03 violation: PPA author and approver must be distinct")
        if revised_snap.prior_merkle_root_sha256 != prior_snap.merkle_root_sha256:
            raise SoxViolationError("SOX-M04 violation: revised snapshot must chain from prior Merkle root")
        ppa = PriorPeriodAdjustment(
            ppa_id=ppa_id,
            system_id=system_id,
            prior_close_id=prior_snap.close_id,
            prior_merkle_root_sha256=prior_snap.merkle_root_sha256,
            revised_close_id=revised_snap.close_id,
            revised_merkle_root_sha256=revised_snap.merkle_root_sha256,
            prior_gain_loss_bbl=round(prior_gain_loss_bbl, 4),
            revised_gain_loss_bbl=round(revised_gain_loss_bbl, 4),
            delta_gain_loss_bbl=round(revised_gain_loss_bbl - prior_gain_loss_bbl, 4),
            author_id=author_id,
            approver_id=approver_id,
            reason_code=reason_code,
            explanation=explanation,
        )
        self.ppa_ledger.append(ppa)
        return ppa
