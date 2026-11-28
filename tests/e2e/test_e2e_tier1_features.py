"""Tier 1 Opaque-Box E2E Tests: Happy-Path Feature Verification (40 tests: 5 per F1-F8).

All R2-R4 modules (`etp_measurement.analytics`, `etp_measurement.ml`, `etp_measurement.rlm`)
are imported strictly inside individual test function bodies (never at module top level)
and conditional test skipping is never used.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    HOST_VENV_PYTHON,
    MISSION_LAB_CHECK,
    MISSION_LAB_ROOT,
    OVERSIGHT_REPORT_PATH,
    STUDIO_ROOT,
    V150_CANONICAL_ANCHOR,
    V150_FREEZE_SHA256,
    V150_ROOT,
    VENV_PYTHON,
    http_request,
    make_gold_submission,
    make_scada_audit_log,
    make_telemetry_series,
    make_triangle_network,
    run_cli,
    strict_json_loads,
)
from openpyxl import load_workbook

from etp_measurement.corpus import synthesize_corpus
from etp_measurement.flowcal import (
    BalanceAsset,
    BalanceConfigStore,
    BalanceGroupConfig,
    SoxCloseManager,
    export_close_workbook,
    parse_scada_csv,
    reconcile_tickets_vs_scada,
    screen_scada_quarantine,
)
from etp_measurement.oversight import audit_standards_ast_and_anticheat, run_studio_oversight
from etp_measurement.standards import (
    ProverRun,
    ProverSpec,
    TankGaugeReading,
    TankShellSpec,
    balance_gas_system,
    build_cimarron_4h_witness_adapter,
    convert_ngl_mass_to_volume,
    evaluate_aga3_orifice,
    evaluate_aga7_turbine_usm,
    evaluate_gpa2172_gas_quality,
    evaluate_ngl_volume,
    evaluate_proving_runs,
    evaluate_tank_static,
    verify_holdfast_cimarron_parity,
)
from etp_measurement.training import (
    CompetencyLedger,
    build_scenario,
    grade_submission,
    list_scenarios,
)


class _ScriptedRLMBackend:
    """Dual-protocol scripted SubModelBackend supporting callable and `.complete`/`.generate`."""

    def __init__(self, turns: list[str], *, subcall_prefix: str = "CHUNK_OK") -> None:
        self._turns = list(turns)
        self._turn_idx = 0
        self._subcall_prefix = subcall_prefix
        self.prompts: list[str] = []

    def _respond(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        del args, kwargs
        text = str(prompt_or_messages)
        self.prompts.append(text)
        # Root orchestration prompts always start with the audit session guide; never classify them as sub-calls
        is_root_prompt = text.startswith("RLM external-context audit session.")
        if text.startswith("SUBCALL:") or (
            not is_root_prompt and ("sub-query" in text.lower() or "chunk" in text.lower())
        ):
            return f"{self._subcall_prefix}:len={len(text)}"
        if self._turn_idx < len(self._turns):
            out = self._turns[self._turn_idx]
            self._turn_idx += 1
            return out
        return self._turns[-1]

    def __call__(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        return self._respond(prompt_or_messages, *args, **kwargs)

    def complete(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        return self._respond(prompt_or_messages, *args, **kwargs)

    def generate(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        return self._respond(prompt_or_messages, *args, **kwargs)


# ---------------------------------------------------------------------------
# F1: Metrology Standards & Holdfast Cross-Oracle Parity (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f1_holdfast_cimarron_parity() -> None:
    rep = verify_holdfast_cimarron_parity()
    assert rep["passed"] is True
    w = rep["api11_1_2004_witness"]
    assert w["rho60_ok"] is True
    assert w["ctl_ok"] is True
    assert abs(w["rho_60_kg_m3"] - 832.024) < 0.01
    assert abs(w["ctl"] - 0.989995) < 1e-5
    c = rep["cimarron_4h_witness"]
    assert c["lact_parity_ok"] is True
    assert c["lg_parity_ok"] is True
    assert abs(c["lact_7_nsv_5dec_cents_bbl"] - 1169.95) <= 0.02
    assert abs(c["system_gain_loss_5dec_bbl"] - (-2.77)) <= 0.05


def test_t1_f1_proving_ch12_2_accepted() -> None:
    prover = ProverSpec("PV-1", base_volume_bbl=12.5, diameter_in=16.0, wall_thickness_in=0.5)
    runs = [
        ProverRun(i, iv, 82.0, 48.0, 82.2, 48.0)
        for i, iv in enumerate((12.4095, 12.4110, 12.4088, 12.4102, 12.4090), 1)
    ]
    res = evaluate_proving_runs(
        prover=prover,
        meter_id="MTR-PD-102",
        runs=runs,
        density_value=38.0,
        prior_meter_factor=1.0004,
    )
    assert res.accepted is True
    assert res.repeatability_passed is True
    assert res.repeatability_pct <= 0.05
    assert res.shift_alert is True
    assert len(res.run_details) == 5


def test_t1_f1_tank_ch12_1_fra_positive_denser_oil() -> None:
    spec_roof = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
    )
    spec_fixed = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (20.0, 10000.0)),
        floating_roof_weight_lb=0.0,
        roof_ref_api60=40.0,
    )
    reading = TankGaugeReading(
        innage_ft=12.0,
        free_water_ft=0.2,
        liquid_temp_f=78.0,
        ambient_temp_f=68.0,
        api60=32.0,
        bsw_pct=0.25,
    )
    res_roof = evaluate_tank_static(spec_roof, reading)
    res_no_roof = evaluate_tank_static(spec_fixed, reading)
    assert res_roof.fra_bbl > 0.0
    assert res_roof.gsv_bbl > res_no_roof.gsv_bbl
    expected_gsv = (res_roof.gov_bbl * res_roof.ctsh + res_roof.fra_bbl) * res_roof.ctl
    assert abs(res_roof.gsv_bbl - expected_gsv) < 1e-2


def test_t1_f1_ngl_ch11_2_and_gpa2145_mass_to_vol() -> None:
    ngl = evaluate_ngl_volume(
        indicated_volume_bbl=10000.0,
        rd_60_60=0.5072,
        t_obs_f=78.4,
        p_obs_psig=420.0,
        pe_psig=165.0,
    )
    assert ngl["dp_above_vapor_psig"] == 255.0
    assert ngl["CPL"] > 1.0
    assert ngl["f_per_psi"] > 0.0
    assert 9500.0 < ngl["nsv_60f_pe_bbl"] < 10000.0

    m2v = convert_ngl_mass_to_volume(total_mass_lb=42285.0, weight_fractions={"C3": 1.0})
    assert abs(m2v["total_gallons_60f"] - 10000.0) < 0.01


def test_t1_f1_aga_gas_and_gpa2172_dynamic_wv_zb() -> None:
    orif = evaluate_aga3_orifice(hw_in_h2o=49.0, pf_psia=900.0, tf_f=75.0, c_prime=100.0, hours=24.0)
    assert orif["period_volume_mcf"] == pytest.approx(504.0, abs=0.01)

    turb = evaluate_aga7_turbine_usm(vf_acf=10000.0, pf_psig=585.27, tf_f=60.0, zf=0.92, patm_psia=14.73)
    assert turb["volume_mcf"] > 0.0

    mix = {"C1": 0.90, "C2": 0.06, "C3": 0.02, "N2": 0.01, "CO2": 0.01}
    qual_dry = evaluate_gpa2172_gas_quality(
        mole_fractions=mix,
        volume_mcf=orif["period_volume_mcf"],
        water_basis="dry",
        pb_psia=14.65,
        zb=1.0,
    )
    qual_sat = evaluate_gpa2172_gas_quality(
        mole_fractions=mix,
        volume_mcf=orif["period_volume_mcf"],
        water_basis="saturated",
        pb_psia=14.65,
        zb=0.997,
    )
    expected_ratio = (1.0 - 0.25636 / 14.65) / 0.997
    actual_ratio = qual_sat["hv_effective_btu_scf"] / qual_dry["hv_dry_btu_scf"]
    assert actual_ratio == pytest.approx(expected_ratio, abs=5e-4)

    bal = balance_gas_system(
        receipts=[{"mcf": 504.0, "hv_btu_scf": qual_sat["hv_effective_btu_scf"]}],
        deliveries=[{"mcf": 503.2, "hv_btu_scf": qual_sat["hv_effective_btu_scf"]}],
    )
    assert bal["gain_loss_mcf"] == pytest.approx(-0.8, abs=1e-4)
    assert bal["lauf_pct"] < 0.0


# ---------------------------------------------------------------------------
# F2: FLOWCAL, SOX M01-M04 & 6-Sheet Excel / Evaluated CSV Export (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f2_balance_config_update_and_parent_staleness() -> None:
    parent = BalanceGroupConfig(
        system_id="SYS-PARENT",
        name="Parent Hub",
        region="Permian",
        commodity_group="crude_oil",
        tolerance_pct=0.25,
        parent_system_id=None,
        assets=(
            BalanceAsset("MTR-P1", "Parent Meter", "SYS-PARENT", "FAC-1", "delivery", "crude_oil", "turbine"),
        ),
    )
    child = BalanceGroupConfig(
        system_id="SYS-CHILD",
        name="Child Gathering",
        region="Permian",
        commodity_group="crude_oil",
        tolerance_pct=0.25,
        parent_system_id="SYS-PARENT",
        assets=(
            BalanceAsset("MTR-C1", "Child Meter", "SYS-CHILD", "FAC-2", "receipt", "crude_oil", "Coriolis"),
        ),
    )
    store = BalanceConfigStore({"SYS-PARENT": parent, "SYS-CHILD": child})
    rev = store.update_asset_role(
        system_id="SYS-CHILD",
        asset_id="MTR-C1",
        new_role="delivery",
        actor="analyst-1",
        reason_code="FIX_SIGN",
        description="Correct meter role from receipt to delivery",
    )
    assert len(rev.config_sha256) == 64
    assert store.groups["SYS-CHILD"].signed_roles()["MTR-C1"] == 1
    assert "SYS-CHILD" in store.stale_systems
    assert "SYS-PARENT" in store.stale_systems
    store.clear_stale("SYS-CHILD")
    store.clear_stale("SYS-PARENT")
    assert store.stale_systems == set()


def test_t1_f2_scada_quarantine_and_ticket_reconcile() -> None:
    csv_text = (
        "asset_id,scan_time,volume_bbl,temp_f,pressure_psig\n"
        "MTR-CLEAN,2026-11-27T01:00Z,500.0,78.0,45.0\n"
        "MTR-CLEAN,2026-11-27T02:00Z,500.0,79.0,46.0\n"
        "TNK-401,2026-11-27T01:00Z,-999.25,NULL,0.0\n"
    )
    rows = parse_scada_csv(csv_text)
    flags = screen_scada_quarantine(rows)
    assert "MTR-CLEAN" not in flags
    assert any("-999.25" in msg for msg in flags["TNK-401"])
    assert any("never default to 60 F" in msg for msg in flags["TNK-401"])

    rec = reconcile_tickets_vs_scada(
        tickets=[
            {"ticket_id": "TK-OK", "asset_id": "MTR-CLEAN", "ticket_nsv_bbl": 1001.0},
            {"ticket_id": "TK-BAD", "asset_id": "TNK-401", "ticket_nsv_bbl": 450.0},
        ],
        scada_rows=rows,
        tolerance_pct=0.25,
    )
    by_id = {item["ticket_id"]: item for item in rec["items"]}
    assert by_id["TK-OK"]["status"] == "RECONCILED"
    assert by_id["TK-OK"]["within_tolerance"] is True
    assert by_id["TK-BAD"]["status"] == "QUARANTINED_SCADA_MISSING"


def test_t1_f2_sox_m01_m03_close_happy_path() -> None:
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    sox.apply_governed_estimate(
        overlay_id="OV-1",
        reading_id="RD-01-WH-4H",
        actor="analyst-a",
        reason_code="BACKUP_RTD",
        justification="Confirmed with SCADA backup RTD gauge",
        ingestion_time="2026-11-27T06:05:00Z",
        override_T=91.5,
    )
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    sox.record_variance_explanation(
        system_id="SYS-CIMARRON-4H",
        actor="analyst-a",
        root_cause_code="LINE_PACK_TIMING",
        explanation="Observed L&G explained by end-of-day thermal transient",
    )
    snap, report = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )
    assert snap.merkle_root_sha256
    assert report["segregation_of_duties_verified"] is True
    assert report["receipt_id"]
    assert ad.readings["RD-01-WH-4H"].T == 92.6
    assert ad.readings["RD-01-WH-4H"].T != 91.5
    assert len(ad.estimates) == 1


def test_t1_f2_sox_m04_ppa_restatement_merkle_chain() -> None:
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    sox.record_variance_explanation(
        system_id="SYS-CIMARRON-4H",
        actor="analyst-a",
        root_cause_code="INITIAL_VARIANCE",
        explanation="Initial close variance documented before prover audit",
    )
    snap1, _ = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )
    orig_root = snap1.merkle_root_sha256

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
    assert snap2.prior_merkle_root_sha256 == orig_root
    assert ppa.delta_gain_loss_bbl == round(-1.95 - (-2.78), 4)
    assert ppa in sox.ppa_ledger
    assert snap1.merkle_root_sha256 == orig_root


def test_t1_f2_excel_6_sheets_and_evaluated_csv_export(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "close.xlsx"
    csv_dir = tmp_path / "csv"
    rep = export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=csv_dir,
        balance_rows=[{"system_id": "SYS-1", "threshold_pct": 0.25}],
        ticket_rows=[
            {
                "ticket_id": "T-IN",
                "system_id": "SYS-1",
                "asset_id": "M1",
                "direction": "receipt",
                "indicated_bbl": 1000.0,
                "meter_factor": 1.0,
                "ctpl": 0.99,
                "bsw_pct": 0.0,
            },
            {
                "ticket_id": "T-OUT",
                "system_id": "SYS-1",
                "asset_id": "M2",
                "direction": "delivery",
                "indicated_bbl": 998.0,
                "meter_factor": 1.0,
                "ctpl": 0.99,
                "bsw_pct": 0.0,
            },
        ],
        exception_rows=[],
        recon_rows=[],
        prover_rows=[],
        sox_rows=[{"close_id": "C1", "merkle_root_sha256": "abc123", "approver_id": "sup-b"}],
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

    for csv_name in ("Balance_Summary.csv", "Ticket_Ledger.csv"):
        csv_path = csv_dir / csv_name
        assert csv_path.is_file()
        with csv_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        assert len(rows) >= 2
        for row in rows[1:]:
            for cell in row:
                assert not str(cell).startswith("=SUMIFS"), f"Raw formula leaked to {csv_name}: {cell!r}"
                assert not str(cell).startswith("=E2*"), f"Raw formula leaked to {csv_name}: {cell!r}"
                assert not str(cell).startswith("=(D2+E2)"), f"Raw formula leaked to {csv_name}: {cell!r}"


# ---------------------------------------------------------------------------
# F3: Training Drills, CompetencyLedger & Corpus Synthesis (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f3_all_12_scenarios_and_clean_etp11_prompt() -> None:
    scenarios = list_scenarios()
    assert len(scenarios) == 12
    for item in scenarios:
        prob = build_scenario(item["case_id"])
        assert "gold_rationale" not in prob
        assert prob["case_id"] == item["case_id"]
        assert prob["expected_metric_name"]
    etp11 = build_scenario("ETP-11")
    assert "Check sign:" not in etp11["prompt"]
    assert "or +4.85?" not in etp11["prompt"]


def test_t1_f3_gold_submissions_pass_all_12_drills() -> None:
    for item in list_scenarios():
        cid = item["case_id"]
        res = grade_submission(cid, make_gold_submission(cid))
        assert res["passed"] is True, f"{cid} failed: {res}"
        assert res["total_score"] >= 80.0
        assert res["sox_errors"] == []
        assert res["forbidden_hits"] == []


def test_t1_f3_competency_ledger_chain_and_persistence(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    ledger = CompetencyLedger(ledger_path)
    for cid in ("ETP-01", "ETP-02", "ETP-03"):
        ledger.record(grade_submission(cid, make_gold_submission(cid)), actor="analyst-a")

    reloaded = CompetencyLedger(ledger_path)
    assert reloaded.verify_chain() is True
    summary = reloaded.summary()
    assert summary["chain_valid"] is True
    assert summary["attempt_count"] == 3
    assert summary["cases_passed"] == 3
    assert summary["readiness_pct"] == 25.0


def test_t1_f3_corpus_synthesis_60_episodes_verified(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    rep = synthesize_corpus(corpus_dir)
    assert rep["all_verified"] is True
    assert rep["total_episodes"] == 60
    assert rep["train_count"] + rep["eval_count"] == 60
    for fname in ("etp_measurement_train.jsonl", "etp_measurement_eval.jsonl"):
        fpath = corpus_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size == rep["files"][fname]["bytes"]
        for line in fpath.read_text(encoding="utf-8").splitlines():
            ep = strict_json_loads(line)
            assert ep["verified"] is True


def test_t1_f3_corpus_grouped_split_zero_leakage(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    synthesize_corpus(corpus_dir)
    train_eps = [json.loads(line) for line in (corpus_dir / "etp_measurement_train.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_eps = [json.loads(line) for line in (corpus_dir / "etp_measurement_eval.jsonl").read_text(encoding="utf-8").splitlines()]

    train_ids = {ep["episode_id"] for ep in train_eps}
    eval_ids = {ep["episode_id"] for ep in eval_eps}
    assert train_ids.isdisjoint(eval_ids)

    train_cases = {ep["case_id"] for ep in train_eps if "case_id" in ep}
    eval_cases = {ep["case_id"] for ep in eval_eps if "case_id" in ep}
    assert train_cases.isdisjoint(eval_cases), f"Group leakage on case_ids: {train_cases & eval_cases}"


# ---------------------------------------------------------------------------
# F4: R2 Kernel, Rational Dimensional Algebra, Sheaf/Hodge & TDA (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f4_dimensional_qfraction_siunit_algebra() -> None:
    from etp_measurement.analytics.dimensional import BBL, KG_M3, SECOND, QFraction, SIUnit

    assert QFraction(2, 4) == QFraction(1, 2)
    assert QFraction(1, 2) + QFraction(1, 3) == QFraction(5, 6)
    assert QFraction(3, 4) - QFraction(1, 4) == QFraction(1, 2)
    assert QFraction(2, 3) * QFraction(3, 4) == QFraction(1, 2)

    assert isinstance(BBL, SIUnit)
    assert isinstance(BBL.dims, tuple) and len(BBL.dims) == 7
    assert BBL.scale > 0.0
    flow = BBL / SECOND
    assert flow.dims != KG_M3.dims
    assert not BBL.same_dims(KG_M3)
    assert flow.same_dims(BBL / SECOND)
    assert flow.dims == (BBL / SECOND).dims
    vol = flow * SECOND
    assert vol.same_dims(BBL)
    assert vol.dims == BBL.dims
    assert ((BBL * KG_M3) / BBL).dims == KG_M3.dims


def test_t1_f4_telemetry_kernel_deterministic_finite() -> None:
    from etp_measurement.analytics import analyze_telemetry_kernel

    ts, vals = make_telemetry_series(256, freq=0.07, drift=0.05, seed=42)
    r1 = analyze_telemetry_kernel(ts, vals, unit_symbol="BBL")
    r2 = analyze_telemetry_kernel(ts, vals, unit_symbol="BBL")
    assert r1 == r2
    strict_json_loads(json.dumps(r1, allow_nan=False))
    assert r1["tau_star"] >= 1
    assert 2 <= r1["m_star"] <= 6
    assert r1["sigma_mad"] >= 0.0
    assert r1["snr"] >= 0.0
    assert 0.0 <= r1["hvg_ks_p"] <= 1.0
    assert r1["cayley_spectral_norm"] <= 1.0 + 1e-9


def test_t1_f4_telemetry_kernel_haar_quadratic_scaling() -> None:
    from etp_measurement.analytics import analyze_telemetry_kernel

    ts_q, vals_q = make_telemetry_series(256, freq=0.0, quadratic=0.05, noise_amp=0.001, seed=7)
    ts_s, vals_s = make_telemetry_series(256, freq=0.25, quadratic=0.0, noise_amp=0.5, seed=7)
    res_q = analyze_telemetry_kernel(ts_q, vals_q, unit_symbol="BBL")
    res_s = analyze_telemetry_kernel(ts_s, vals_s, unit_symbol="BBL")
    assert res_q["haar_scaling_alpha"] > res_s["haar_scaling_alpha"]


def test_t1_f4_sheaf_hodge_spectral_orthogonality() -> None:
    from etp_measurement.analytics import analyze_network_sheaf_hodge

    b0, b1, w_curl, node_sig = make_triangle_network()
    curl_res = analyze_network_sheaf_hodge(b0, w_curl, node_sig, incidence_b1=b1)
    assert curl_res["h0_share"] + curl_res["coexact_share"] + curl_res["h1_share"] == pytest.approx(1.0, abs=1e-5)
    assert curl_res["energy_identity_err"] < 1e-12
    assert curl_res["coexact_share"] > 0.95
    assert curl_res["fiedler_value"] >= 0.0
    assert len(curl_res["ricci_curvatures"]) == 3
    assert len(curl_res["diffusion_coords"]) == 3
    assert len(curl_res["gnn_embedded"]) == 3

    harm_res = analyze_network_sheaf_hodge(b0, [24.0, 24.0, -24.0], node_sig, incidence_b1=None)
    assert harm_res["h1_share"] > 0.95
    assert harm_res["energy_identity_err"] < 1e-12


def test_t1_f4_tda_zigzag_betti_and_null_control() -> None:
    import math as _math

    from etp_measurement.analytics import analyze_tda_zigzag

    cloud_cluster = [[0.1 * (i % 4), 0.1 * (i // 4)] for i in range(16)]
    cloud_ring = [[2.0 * _math.cos(2.0 * _math.pi * i / 16), 2.0 * _math.sin(2.0 * _math.pi * i / 16)] for i in range(16)]
    cloud_shifted = [[p[0] + 0.5, p[1] - 0.3] for p in cloud_ring]

    res = analyze_tda_zigzag([cloud_cluster, cloud_ring, cloud_shifted], k_nn=4)
    strict_json_loads(json.dumps(res, allow_nan=False))
    assert res["w1_drift"] >= 0.0
    assert len(res["betti_0"]) == 3
    assert len(res["betti_1"]) == 3
    assert "births_rel_freq" in res
    assert "inter_layer_persistence" in res
    assert "pruned_layers" in res
    assert "null_control_delta" in res


# ---------------------------------------------------------------------------
# F5: R3 Predictive Maintenance, L&G Attribution & Bayesian UQ (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f5_predictive_maintenance_metrics_and_leakage_flag() -> None:
    from etp_measurement.ml import train_and_evaluate_maintenance

    rep = train_and_evaluate_maintenance(seed=42, n_samples=600, imbalance_ratio=0.12)
    strict_json_loads(json.dumps(rep, allow_nan=False))
    assert rep["leakage_verified"] is True
    assert "decision_tree_metrics" in rep
    assert "random_forest_metrics" in rep
    assert "lg_attribution_metrics" in rep
    assert rep["roc_auc"] >= 0.70
    assert rep["macro_f1"] >= 0.55
    assert rep["weighted_f1"] >= 0.75
    assert len(rep["confusion_matrix"]) >= 2
    assert len(rep["feature_importances"]) > 0


def test_t1_f5_predictive_maintenance_seed_reproducibility() -> None:
    from etp_measurement.ml import train_and_evaluate_maintenance

    r1 = train_and_evaluate_maintenance(seed=77, n_samples=400, imbalance_ratio=0.15)
    r2 = train_and_evaluate_maintenance(seed=77, n_samples=400, imbalance_ratio=0.15)
    assert r1["roc_auc"] == r2["roc_auc"]
    assert r1["macro_f1"] == r2["macro_f1"]
    assert r1["weighted_f1"] == r2["weighted_f1"]
    assert r1["confusion_matrix"] == r2["confusion_matrix"]


def test_t1_f5_bayesian_uq_gp_posterior_and_reject_option() -> None:
    import random as _random

    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    rng = _random.Random(101)
    x_data = []
    y_data = []
    for i in range(60):
        cls = 0 if i < 30 else 1
        center = -2.0 if cls == 0 else 2.0
        x_data.append([center + rng.gauss(0.0, 0.35) for _ in range(4)])
        y_data.append(cls)

    queries = [[2.0, 2.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0], [-2.0, -2.0, -2.0, -2.0]]
    rep = run_bayesian_uq_and_diagnostics(x_data, y_data, query_points=queries, reject_cost_ratio=0.35)
    strict_json_loads(json.dumps(rep, allow_nan=False))
    assert len(rep["gp_mean"]) == len(queries)
    assert all(s > 0.0 for s in rep["gp_std"])
    for row in rep["posterior_probs"]:
        assert sum(row) == pytest.approx(1.0, abs=1e-5)
    trace = rep["em_free_energy_trace"]
    assert len(trace) >= 1
    assert all(trace[i + 1] >= trace[i] - 1e-8 for i in range(len(trace) - 1))


def test_t1_f5_bayesian_ood_uncertainty_and_reject_queue() -> None:
    import random as _random

    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    rng = _random.Random(202)
    x_data = []
    y_data = []
    for i in range(80):
        cls = 0 if i < 40 else 1
        center = -2.5 if cls == 0 else 2.5
        x_data.append([center + rng.gauss(0.0, 0.3) for _ in range(4)])
        y_data.append(cls)

    queries = [
        [2.5, 2.5, 2.5, 2.5],      # index 0: in-distribution
        [0.0, 0.0, 0.0, 0.0],      # index 1: ambiguous boundary
        [40.0, -40.0, 40.0, -40.0],  # index 2: far OOD
    ]
    rep = run_bayesian_uq_and_diagnostics(x_data, y_data, query_points=queries, reject_cost_ratio=0.35)
    assert rep["gp_std"][2] > rep["gp_std"][0]
    assert 1 in rep["rejected_indices"]


def test_t1_f5_generalization_diagnostics_rademacher_stability() -> None:
    import random as _random

    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    def _make_ds(n: int) -> tuple[list[list[float]], list[int]]:
        rng = _random.Random(303)
        xs = []
        ys = []
        for i in range(n):
            cls = i % 2
            c = -1.5 if cls == 0 else 1.5
            xs.append([c + rng.gauss(0.0, 0.4) for _ in range(4)])
            ys.append(cls)
        return xs, ys

    x80, y80 = _make_ds(80)
    x240, y240 = _make_ds(240)
    r80 = run_bayesian_uq_and_diagnostics(x80, y80)
    r240 = run_bayesian_uq_and_diagnostics(x240, y240)
    assert r80["rademacher_complexity"] > 0.0
    assert r80["margin_bound"] > 0.0
    assert r240["tikhonov_stability_bound"] < r80["tikhonov_stability_bound"]


# ---------------------------------------------------------------------------
# F6: R4 RLM External-Context REPL, Sub-Calls & Benchmarks (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f6_rlm_audit_s_niah_needle_extraction() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    log = make_scada_audit_log(1200, dead_asset="MTR-909", stuck_asset="PT-404")
    cfg = RLMConfig(max_iterations=8, max_stdout_chars=4000, max_subcalls=32, max_concurrency=4, timeout_s=10.0)
    res = run_rlm_audit(
        log,
        "Find the dead channel asset with -999.25 and DEAD_CHANNEL_NEEDLE in the SCADA audit log.",
        config=cfg,
    )
    assert res["verified"] is True
    assert res["iterations"] <= cfg.max_iterations
    combined = f"{res['answer']} {res['final_var_value']}"
    assert "MTR-909" in combined


def test_t1_f6_rlm_batched_subcalls_and_final_var() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    log = make_scada_audit_log(600, dead_asset="MTR-909", stuck_asset="PT-404")
    backend = _ScriptedRLMBackend(
        [
            (
                "```repl\n"
                "lines = context.splitlines()\n"
                "chunks = [lines[1:201], lines[201:401], lines[401:]]\n"
                "prompts = ['SUBCALL: chunk ' + str(i) for i in range(len(chunks))]\n"
                "sub_res = llm_query_batch(prompts)\n"
                "dead_hits = [ln for ln in lines if '-999.25' in ln]\n"
                "agg_summary = {'chunks': len(sub_res), 'dead_count': len(dead_hits), 'first': dead_hits[0]}\n"
                "print('BATCHED', len(sub_res))\n"
                "```\n"
            ),
            'FINAL_VAR("agg_summary")',
        ]
    )
    cfg = RLMConfig(max_iterations=6, max_stdout_chars=4000, max_subcalls=16, max_concurrency=4, timeout_s=10.0)
    res = run_rlm_audit(log, "Aggregate dead-channel occurrences across chunks.", backend=backend, config=cfg)
    assert res["verified"] is True
    assert res["final_var_name"] == "agg_summary"
    assert isinstance(res["final_var_value"], dict)
    assert res["final_var_value"]["dead_count"] == 1
    assert 0 < res["subcall_count"] <= cfg.max_subcalls
    assert len(res["trace"]) >= 1


def test_t1_f6_rlm_benchmarks_all_three_pass() -> None:
    from etp_measurement.rlm import run_rlm_benchmarks

    rep = run_rlm_benchmarks(seed=42)
    strict_json_loads(json.dumps(rep, allow_nan=False))
    assert rep["s_niah"]["passed"] is True
    assert rep["oolong"]["passed"] is True
    assert rep["oolong_pairs"]["passed"] is True


def test_t1_f6_rlm_sandbox_allows_safe_math_regex_json() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    payload = json.dumps({"volumes": [100.0, 200.0, 300.0], "tag": "CIMARRON-4H"})
    backend = _ScriptedRLMBackend(
        [
            (
                "```repl\n"
                "import json, math, re, statistics\n"
                "data = json.loads(context)\n"
                "mean_v = statistics.mean(data['volumes'])\n"
                "tag_ok = bool(re.search(r'CIMARRON-\\d+H', data['tag']))\n"
                "```\n"
            ),
            (
                "```repl\n"
                "safe_report = {'mean': round(mean_v, 2), 'sqrt_mean': round(math.sqrt(mean_v), 4), 'tag_ok': tag_ok}\n"
                "```\n"
            ),
            'FINAL_VAR("safe_report")',
        ]
    )
    res = run_rlm_audit(payload, "Compute safe statistics over JSON context.", backend=backend, config=RLMConfig())
    assert res["verified"] is True
    assert res["final_var_value"] == {"mean": 200.0, "sqrt_mean": 14.1421, "tag_ok": True}


def test_t1_f6_rlm_custom_submodel_backend_protocol() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    backend = _ScriptedRLMBackend(
        [
            (
                "```repl\n"
                "sub_out = llm_query('SUBCALL: summarize ' + context[:40])\n"
                "final_payload = {'sub': sub_out, 'len': len(context)}\n"
                "```\n"
            ),
            'FINAL_VAR("final_payload")',
        ],
        subcall_prefix="HOOK_VERIFIED",
    )
    res = run_rlm_audit("SCADA_SERIES_OK_" * 10, "Verify custom backend hook.", backend=backend, config=RLMConfig())
    assert res["verified"] is True
    assert res["subcall_count"] >= 1
    assert "HOOK_VERIFIED" in str(res["final_var_value"])


# ---------------------------------------------------------------------------
# F7: R5 CLI (`etp-studio`) & Zero-CDN Web Training Studio (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f7_cli_baseline_commands(tmp_path: Path) -> None:
    parity_proc = run_cli(["parity"])
    assert parity_proc.returncode == 0, parity_proc.stderr
    assert strict_json_loads(parity_proc.stdout)["passed"] is True

    scen_proc = run_cli(["scenarios"])
    assert scen_proc.returncode == 0, scen_proc.stderr
    assert len(strict_json_loads(scen_proc.stdout)) == 12

    drill_dir = tmp_path / "drill_art"
    drill_proc = run_cli(["drill", "ETP-01", "--grade-reference", "--artifacts-dir", str(drill_dir)])
    assert drill_proc.returncode == 0, drill_proc.stderr
    assert strict_json_loads(drill_proc.stdout)["passed"] is True
    assert (drill_dir / "competency_ledger.json").is_file()

    xlsx_dir = tmp_path / "xlsx_out"
    exp_proc = run_cli(["export-xlsx", "--out-dir", str(xlsx_dir)])
    assert exp_proc.returncode == 0, exp_proc.stderr
    exp_json = strict_json_loads(exp_proc.stdout)
    assert Path(exp_json["xlsx_path"]).is_file()

    corp_dir = tmp_path / "corpus_out"
    syn_proc = run_cli(["synthesize-corpus", "--out-dir", str(corp_dir)])
    assert syn_proc.returncode == 0, syn_proc.stderr
    assert strict_json_loads(syn_proc.stdout)["all_verified"] is True


def test_t1_f7_cli_new_r2_r3_r4_subcommands() -> None:
    for subcmd in ("analytics", "train-ml", "rlm-probe"):
        help_proc = run_cli([subcmd, "--help"])
        assert help_proc.returncode == 0, f"{subcmd} --help failed: {help_proc.stderr}"
        run_proc = run_cli([subcmd], timeout=120.0)
        assert run_proc.returncode == 0, f"{subcmd} failed: {run_proc.stderr}"
        parsed = strict_json_loads(run_proc.stdout)
        assert isinstance(parsed, dict)


def test_t1_f7_web_zero_cdn_and_baseline_routes(studio_http_server: str) -> None:
    status, _, html_bytes, _ = http_request(studio_http_server, "/")
    assert status == 200
    html = html_bytes.decode("utf-8")
    assert re.search(r"<script\b[^>]*\bsrc\s*=", html, re.I) is None
    assert len(html_bytes) < 300 * 1024
    assert "ETP Sr. Analyst" in html
    assert "/api/analytics/kernel" in html
    assert "/api/ml/train-eval" in html
    assert "/api/rlm/investigate" in html

    for route in (
        "/api/health",
        "/api/scenarios",
        "/api/balance/config",
        "/api/scorecard",
        "/api/corpus/preview",
    ):
        st, _, _, data = http_request(studio_http_server, route)
        assert st == 200, f"GET {route} failed with {st}"
        assert isinstance(data, dict)


def test_t1_f7_web_post_standards_balance_grade_export(studio_http_server: str) -> None:
    st, _, _, calc = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        json_body={
            "standard": "ngl_11_2",
            "indicated_bbl": 1000.0,
            "rd_60_60": 0.5072,
            "temp_f": 78.4,
            "pressure_psig": 420.0,
            "pe_psig": 165.0,
        },
    )
    assert st == 200
    assert calc["standard"] == "API-MPMS-11.2.2+11.2.4-TP27"

    st, _, _, bal = http_request(
        studio_http_server,
        "/api/balance/config",
        method="POST",
        json_body={
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": "e2e-tester",
            "reason_code": "E2E_CHECK",
            "description": "E2E role update",
        },
    )
    assert st == 200
    assert "SYS-PERMIAN-TRUNK" in bal["store"]["stale_systems"]

    st, _, _, graded = http_request(
        studio_http_server,
        "/api/scenarios/ETP-02/grade",
        method="POST",
        json_body=make_gold_submission("ETP-02"),
    )
    assert st == 200
    assert graded["grade"]["passed"] is True
    assert graded["scorecard"]["cases_passed"] >= 1

    st, _, _, xl = http_request(
        studio_http_server,
        "/api/export/xlsx?mode=path",
        method="POST",
        json_body={},
    )
    assert st == 200
    assert Path(xl["xlsx_path"]).is_file()


def test_t1_f7_web_post_new_analytics_ml_rlm_endpoints(studio_http_server: str) -> None:
    ts, vals = make_telemetry_series(128, seed=11)
    st, _, _, a_res = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        json_body={"timestamps": ts, "values": vals, "unit_symbol": "BBL"},
    )
    assert st == 200
    assert "tau_star" in a_res and "hvg_ks_stat" in a_res

    st, _, _, ml_res = http_request(
        studio_http_server,
        "/api/ml/train-eval",
        method="POST",
        json_body={"seed": 42, "n_samples": 300, "imbalance_ratio": 0.15},
    )
    assert st == 200
    assert ml_res["leakage_verified"] is True
    assert ml_res["roc_auc"] >= 0.70

    log = make_scada_audit_log(200, dead_asset="MTR-909")
    st, _, _, rlm_res = http_request(
        studio_http_server,
        "/api/rlm/investigate",
        method="POST",
        json_body={"context": log, "query": "Find asset with -999.25 and DEAD_CHANNEL_NEEDLE"},
    )
    assert st == 200
    assert rlm_res["verified"] is True


# ---------------------------------------------------------------------------
# F8: R6 Oversight, Pure-Stdlib Parity & Workspace Invariants (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f8_standards_ast_and_anticheat_pure_stdlib() -> None:
    rep = audit_standards_ast_and_anticheat()
    assert rep["passed"] is True
    assert rep["module_count"] >= 5
    assert rep["import_violations"] == []
    assert all(entry["ok"] is True for entry in rep["anticheat"].values())


def test_t1_f8_studio_oversight_full_run(tmp_path: Path) -> None:
    corpus_rep = synthesize_corpus(tmp_path / "corpus")
    xlsx_path = tmp_path / "close.xlsx"
    export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=None,
        balance_rows=[{"system_id": "SYS-1", "threshold_pct": 0.25}],
        ticket_rows=[
            {
                "ticket_id": "T1",
                "system_id": "SYS-1",
                "asset_id": "M1",
                "direction": "receipt",
                "indicated_bbl": 100.0,
                "meter_factor": 1.0,
                "ctpl": 0.99,
                "bsw_pct": 0.0,
            }
        ],
        exception_rows=[],
        recon_rows=[],
        prover_rows=[],
        sox_rows=[{"close_id": "C1", "merkle_root_sha256": "abc", "approver_id": "sup"}],
    )
    rep = run_studio_oversight(extra_artifacts=[Path(corpus_rep["manifest_path"]), xlsx_path])
    assert rep["passed"] is True
    assert rep["ast"]["passed"] is True
    assert rep["mission_lab"]["passed"] is True
    assert rep["mission_lab"]["accepted"] is True
    assert rep["mission_lab"]["replay_verified"] is True
    assert rep["mission_lab"]["signature_status"] == "verified"


def test_t1_f8_r6_hadukenn_v150_freeze_hash_intact() -> None:
    assert OVERSIGHT_REPORT_PATH.is_file()
    report = json.loads(OVERSIGHT_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["overall_passed"] is True
    assert report["ast"]["runtime_freeze_and_anticheat"]["freeze"]["module_freeze_sha256"] == V150_FREEZE_SHA256

    v150_report = json.loads((V150_ROOT / "ANTIGRAVITY_VERIFICATION_REPORT.json").read_text(encoding="utf-8"))
    assert v150_report["ok"] is True
    assert v150_report["canonical_fixture"]["anchor_sha256"] == V150_CANONICAL_ANCHOR

    # Live check in clean subprocess (without sklearn loaded in sys.modules)
    probe_script = (
        "import json\n"
        "from pathlib import Path\n"
        "from sheaf_verify.liquid_scene_ops import audit_runtime_stdlib_freeze\n"
        "from sheaf_verify.seal import load_key\n"
        "from sheaf_verify.store import Store\n"
        "from sheaf_verify.verify import verify_store\n"
        f"root = Path({str(V150_ROOT)!r})\n"
        "freeze = audit_runtime_stdlib_freeze()\n"
        "vrep = verify_store(Store(root / 'fixtures' / 'passing'), key=load_key(root / 'fixtures' / 'test_seal.key'))\n"
        "print(json.dumps({'freeze_sha': freeze['module_freeze_sha256'], 'pure': freeze['pure_stdlib_verified'], 'anchor': vrep.head, 'ok': vrep.ok}))\n"
    )
    proc = subprocess.run(
        [str(VENV_PYTHON), "-c", probe_script],
        cwd=V150_ROOT,
        env={"PYTHONPATH": f"{V150_ROOT}:{V150_ROOT / 'src'}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    live = json.loads(proc.stdout)
    assert live["pure"] is True
    assert live["freeze_sha"] == V150_FREEZE_SHA256
    assert live["ok"] is True
    assert live["anchor"] == V150_CANONICAL_ANCHOR


def test_t1_f8_r6_mission_lab_repo_check_clean() -> None:
    proc = subprocess.run(
        [str(HOST_VENV_PYTHON), str(MISSION_LAB_CHECK)],
        cwd=MISSION_LAB_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_t1_f8_r6_git_pr_readiness_and_no_data_leak() -> None:
    assert (STUDIO_ROOT / ".git").is_dir()
    branch_proc = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=STUDIO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert branch_proc.returncode == 0
    assert branch_proc.stdout.strip() != ""

    ls_proc = subprocess.run(
        ["git", "ls-files"],
        cwd=STUDIO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ls_proc.returncode == 0
    tracked = ls_proc.stdout.splitlines()
    assert len(tracked) > 0
    for rel in tracked:
        assert "/home/roguegringo/data/" not in rel
        assert not rel.startswith(".venv/")
        assert "__pycache__/" not in rel
        assert not rel.startswith("artifacts/")
        assert not rel.endswith(".xlsx")

    for py_file in (STUDIO_ROOT / "src").rglob("*.py"):
        assert "/home/roguegringo/data/" not in py_file.read_text(encoding="utf-8")
