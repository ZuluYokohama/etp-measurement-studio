"""Tests for Phase 2 FLOWCAL balance config, SCADA quarantine/recon, SOX close, and Excel export."""

from __future__ import annotations

import pytest
from openpyxl import load_workbook

from etp_measurement.flowcal import (
    SoxCloseManager,
    SoxViolationError,
    default_etp_balance_store,
    export_close_workbook,
    parse_scada_csv,
    reconcile_tickets_vs_scada,
    screen_scada_quarantine,
)
from etp_measurement.standards.oracle_bridge import build_cimarron_4h_witness_adapter


def test_balance_config_edit_and_staleness():
    store = default_etp_balance_store()
    rev = store.update_asset_role(
        system_id="SYS-PERMIAN-TRUNK",
        asset_id="MTR-TRB-201",
        new_role="receipt",
        actor="analyst-1",
        reason_code="TEST_EDIT",
        description="Test role flip",
    )
    assert rev.revision > 1
    assert "SYS-PERMIAN-TRUNK" in store.stale_systems
    assert store.groups["SYS-PERMIAN-TRUNK"].signed_roles()["MTR-TRB-201"] == -1


def test_scada_quarantine_and_reconciliation():
    csv_text = (
        "asset_id,scan_time,volume_bbl,temp_f,pressure_psig\n"
        "TNK-401,2026-11-27T01:00Z,-999.25,75.0,0\n"
        "MTR-COR-101,2026-11-27T01:00Z,500.0,NULL,45.0\n"
        "MTR-TRB-201,2026-11-27T01:00Z,600.0,82.0,110.0\n"
        "MTR-TRB-201,2026-11-27T02:00Z,600.0,83.0,110.0\n"
        "MTR-TRB-201,2026-11-27T03:00Z,600.0,81.0,110.0\n"
    )
    rows = parse_scada_csv(csv_text)
    flags = screen_scada_quarantine(rows)
    assert any("-999.25" in m for m in flags["TNK-401"])
    assert any("never default to 60 F" in m for m in flags["MTR-COR-101"])
    assert any("stuck pressure transmitter" in m for m in flags["MTR-TRB-201"])

    rec = reconcile_tickets_vs_scada(
        tickets=[{"ticket_id": "T-1", "asset_id": "TNK-401", "ticket_nsv_bbl": 450.0}],
        scada_rows=rows,
    )
    assert rec["passed"] is False
    assert rec["items"][0]["status"] == "QUARANTINED_SCADA_MISSING"


def test_sox_controls_and_ppa_merkle_chaining():
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)

    with pytest.raises(SoxViolationError, match="SOX-M01"):
        sox.apply_governed_estimate(
            overlay_id="OV-BAD",
            reading_id="RD-01-WH-4H",
            actor="analyst-a",
            reason_code="",
            justification="short",
            ingestion_time="2026-11-27T06:05:00Z",
            override_T=90.0,
        )

    sox.apply_governed_estimate(
        overlay_id="OV-1",
        reading_id="RD-01-WH-4H",
        actor="analyst-a",
        reason_code="BACKUP_RTD",
        justification="Confirmed with SCADA backup RTD gauge",
        ingestion_time="2026-11-27T06:05:00Z",
        override_T=92.6,
    )
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")

    # Segregation of duties blocks self-approval
    with pytest.raises(SoxViolationError, match="SOX-M03"):
        sox.close_with_sox_controls(
            period_start="2026-11-26T06:00:00Z",
            period_end="2026-11-27T06:00:00Z",
            approver_id="analyst-a",
            closed_at="2026-11-27T06:10:00Z",
        )

    # Strict variance threshold requires explanation first (SOX-M02)
    with pytest.raises(SoxViolationError, match="SOX-M02"):
        sox.close_with_sox_controls(
            period_start="2026-11-26T06:00:00Z",
            period_end="2026-11-27T06:00:00Z",
            approver_id="supervisor-b",
            closed_at="2026-11-27T06:10:00Z",
            threshold_pct_override=0.05,
        )

    sox.record_variance_explanation(
        system_id="SYS-CIMARRON-4H",
        actor="analyst-a",
        root_cause_code="LINE_PACK_TIMING",
        explanation="Observed -0.18% L&G explained by end-of-day temperature transient",
    )
    snap1, rep1 = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )
    assert rep1["segregation_of_duties_verified"] is True

    # Non-destructive PPA restatement preserves prior root as prefix
    sox.apply_governed_estimate(
        overlay_id="OV-PPA",
        reading_id="RD-01-WH-4H",
        actor="analyst-a",
        reason_code="PPA_TEMP_ADJ",
        justification="Late RTD calibration adjustment for prior period",
        ingestion_time="2026-11-27T07:00:00Z",
        override_T=91.0,
    )
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    snap2, _ = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T07:05:00Z",
    )
    ppa = sox.record_ppa_restatement(
        ppa_id="PPA-1",
        system_id="SYS-CIMARRON-4H",
        prior_snap=snap1,
        prior_gain_loss_bbl=-2.78,
        revised_snap=snap2,
        revised_gain_loss_bbl=-1.95,
        author_id="analyst-a",
        approver_id="supervisor-b",
        reason_code="PPA_TEMP_ADJ",
        explanation="Thermal adjustment applied post-close without mutating prior Merkle root",
    )
    assert ppa.prior_merkle_root_sha256 == snap1.merkle_root_sha256
    assert snap2.prior_merkle_root_sha256 == snap1.merkle_root_sha256


def test_excel_export_has_six_sheets_and_live_formulas(tmp_path):
    xlsx_path = tmp_path / "close.xlsx"
    csv_dir = tmp_path / "csv"
    rep = export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=csv_dir,
        balance_rows=[{"system_id": "SYS-1", "threshold_pct": 0.25}],
        ticket_rows=[
            {"ticket_id": "T1", "system_id": "SYS-1", "asset_id": "M1", "direction": "receipt", "indicated_bbl": 100.0, "meter_factor": 1.0, "ctpl": 0.99, "bsw_pct": 0.0}
        ],
        exception_rows=[],
        recon_rows=[],
        prover_rows=[],
        sox_rows=[{"close_id": "C1", "merkle_root_sha256": "abc", "approver_id": "sup"}],
    )
    assert rep["sheets"] == [
        "Balance_Summary",
        "Ticket_Ledger",
        "Exception_Queue",
        "SCADA_vs_Ticket_Recon",
        "Prover_MF_History",
        "SOX_Audit_Seal",
    ]
    wb = load_workbook(xlsx_path, data_only=False)
    assert str(wb["Balance_Summary"]["C2"].value).startswith("=SUMIFS(")
    assert str(wb["Balance_Summary"]["F2"].value) == "=(D2+E2)-(B2+C2)"
    assert str(wb["Ticket_Ledger"]["H2"].value) == "=E2*F2*G2"
    assert (csv_dir / "Balance_Summary.csv").is_file()
