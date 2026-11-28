"""Tier 2 Opaque-Box E2E Tests: Boundaries, Edge Cases, Security & Leakage (40 tests: 5 per F1-F8).

All R2-R4 modules (`etp_measurement.analytics`, `etp_measurement.ml`, `etp_measurement.rlm`)
are imported strictly inside individual test function bodies (never at module top level)
and conditional test skipping is never used.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    HOST_VENV_PYTHON,
    MISSION_LAB_ROOT,
    STUDIO_ROOT,
    http_request,
    make_gold_submission,
    make_telemetry_series,
    run_cli,
    strict_json_loads,
)

from etp_measurement.flowcal import (
    SoxCloseManager,
    SoxViolationError,
    default_etp_balance_store,
    export_close_workbook,
    parse_scada_csv,
    screen_scada_quarantine,
)
from etp_measurement.oversight import (
    audit_standards_ast_and_anticheat,
    check_jovin_harness_status,
    run_mission_lab_studio_audit,
)
from etp_measurement.standards import (
    ProverRun,
    ProverSpec,
    TankGaugeReading,
    TankShellSpec,
    build_cimarron_4h_witness_adapter,
    evaluate_aga3_orifice,
    evaluate_gpa2172_gas_quality,
    evaluate_ngl_volume,
    evaluate_proving_runs,
    evaluate_tank_static,
)
from etp_measurement.standards.oracle_bridge import api11_1, ensure_v150_on_path
from etp_measurement.training import CompetencyLedger, build_scenario, grade_submission, reference_solution


class _ScriptedRLMBackend:
    """Dual-protocol scripted SubModelBackend for Tier 2 boundary tests."""

    def __init__(self, turns: list[str]) -> None:
        self._turns = list(turns)
        self._idx = 0
        self.calls = 0
        self._lock = threading.Lock()

    def _next(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        del args, kwargs
        text = str(prompt_or_messages)
        # Root orchestration prompts always start with the audit session guide; never classify them as sub-calls
        is_root_prompt = text.startswith("RLM external-context audit session.")
        with self._lock:
            self.calls += 1
            if text.startswith("SUBCALL:") or (not is_root_prompt and "sub-query" in text.lower()):
                return f"SUB_OK:{self.calls}"
            if self._idx < len(self._turns):
                out = self._turns[self._idx]
                self._idx += 1
                return out
            return self._turns[-1]

    def __call__(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        return self._next(prompt_or_messages, *args, **kwargs)

    def complete(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        return self._next(prompt_or_messages, *args, **kwargs)

    def generate(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        return self._next(prompt_or_messages, *args, **kwargs)


# ---------------------------------------------------------------------------
# F1: Metrology Standards Boundaries & Negative Inputs (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f1_api11_1_forbids_null_nan_temp_and_rejects_neg_pressure() -> None:
    man = api11_1.AdapterManifest.create(
        manifest_id="t2-api11",
        name="Boundary Check",
        target_base_T=60.0,
        target_base_T_unit="F",
        target_base_P=0.0,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )
    for bad_t in (None, float("nan"), float("inf")):
        with pytest.raises((ValueError, TypeError)):
            api11_1.evaluate_api11_1(
                t_obs=bad_t,
                t_obs_unit="F",
                p_obs=25.0,
                p_obs_unit="psig",
                density_value=38.0,
                density_mode="api_60",
                commodity_group="crude_oil",
                manifest=man,
            )

    with pytest.raises(ValueError):
        api11_1.evaluate_api11_1(
            t_obs=75.0,
            t_obs_unit="F",
            p_obs=-15.0,
            p_obs_unit="psig",
            density_value=38.0,
            density_mode="api_60",
            commodity_group="crude_oil",
            manifest=man,
        )

    zero_p = api11_1.evaluate_api11_1(
        t_obs=75.0,
        t_obs_unit="F",
        p_obs=0.0,
        p_obs_unit="psig",
        density_value=38.0,
        density_mode="api_60",
        commodity_group="crude_oil",
        manifest=man,
    )
    assert zero_p["CPL"] == pytest.approx(1.0, abs=1e-9)


def test_t2_f1_tank_ch12_1_fra_lighter_oil_and_critical_zone() -> None:
    spec_roof = TankShellSpec(
        tank_id="TNK-LIGHT",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
        roof_critical_low_ft=4.0,
        roof_critical_high_ft=5.5,
    )
    spec_no_roof = TankShellSpec(
        tank_id="TNK-LIGHT",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0)),
        floating_roof_weight_lb=0.0,
        roof_ref_api60=40.0,
        roof_critical_low_ft=4.0,
        roof_critical_high_ft=5.5,
    )
    crit_reading = TankGaugeReading(4.5, 0.1, 75.0, 70.0, api60=48.0, bsw_pct=0.0)
    res_roof = evaluate_tank_static(spec_roof, crit_reading)
    res_no_roof = evaluate_tank_static(spec_no_roof, crit_reading)
    assert res_roof.fra_bbl < 0.0
    assert res_roof.gsv_bbl < res_no_roof.gsv_bbl
    assert res_roof.critical_zone_warning is True

    with pytest.raises(ValueError):
        evaluate_tank_static(
            spec_roof,
            TankGaugeReading(10.0, 0.1, float("nan"), 70.0, api60=40.0, bsw_pct=0.0),
        )


def test_t2_f1_ngl_ch11_2_flashing_missing_pe_and_d_term_active() -> None:
    with pytest.raises(ValueError):
        evaluate_ngl_volume(
            indicated_volume_bbl=1000.0,
            rd_60_60=0.5072,
            t_obs_f=78.4,
            p_obs_psig=420.0,
            pe_psig=None,
        )
    with pytest.raises(ValueError, match="flashing"):
        evaluate_ngl_volume(
            indicated_volume_bbl=1000.0,
            rd_60_60=0.5072,
            t_obs_f=78.4,
            p_obs_psig=120.0,
            pe_psig=165.0,
        )
    with pytest.raises(ValueError):
        evaluate_ngl_volume(
            indicated_volume_bbl=1000.0,
            rd_60_60=0.80,
            t_obs_f=78.4,
            p_obs_psig=420.0,
            pe_psig=165.0,
        )

    cold = evaluate_ngl_volume(indicated_volume_bbl=1000.0, rd_60_60=0.5072, t_obs_f=40.0, p_obs_psig=415.0, pe_psig=165.0)
    warm = evaluate_ngl_volume(indicated_volume_bbl=1000.0, rd_60_60=0.5072, t_obs_f=110.0, p_obs_psig=415.0, pe_psig=165.0)
    assert warm["f_per_psi"] > cold["f_per_psi"]


def test_t2_f1_gas_aga_nan_negative_mole_and_bad_sum() -> None:
    with pytest.raises(ValueError):
        evaluate_aga3_orifice(hw_in_h2o=-1.0, pf_psia=900.0, tf_f=75.0, c_prime=100.0)
    with pytest.raises(ValueError):
        evaluate_aga3_orifice(hw_in_h2o=49.0, pf_psia=900.0, tf_f=float("nan"), c_prime=100.0)
    with pytest.raises(ValueError):
        evaluate_gpa2172_gas_quality(mole_fractions={"C1": 1.05, "C2": -0.05}, volume_mcf=100.0)
    with pytest.raises(ValueError):
        evaluate_gpa2172_gas_quality(mole_fractions={"C1": 0.80, "C2": 0.10}, volume_mcf=100.0)
    with pytest.raises(ValueError):
        evaluate_gpa2172_gas_quality(mole_fractions={"C1": 1.0}, volume_mcf=100.0, water_basis="invalid")
    with pytest.raises(ValueError):
        evaluate_gpa2172_gas_quality(mole_fractions={"C1": 1.0}, volume_mcf=100.0, zb=0.0)


def test_t2_f1_proving_bool_nan_and_insufficient_runs() -> None:
    prover = ProverSpec("PV-1", base_volume_bbl=12.5, diameter_in=16.0, wall_thickness_in=0.5)
    with pytest.raises(ValueError):
        evaluate_proving_runs(prover=prover, meter_id="M1", runs=[], density_value=38.0)
    with pytest.raises(ValueError):
        evaluate_proving_runs(
            prover=prover,
            meter_id="M1",
            runs=[ProverRun(1, float("nan"), 80.0, 45.0, 80.0, 45.0)],
            density_value=38.0,
        )
    with pytest.raises(ValueError):
        evaluate_proving_runs(
            prover=prover,
            meter_id="M1",
            runs=[ProverRun(1, 12.41, 80.0, 45.0, 80.0, 45.0)],
            density_value=True,  # type: ignore[arg-type]
        )

    short_runs = [ProverRun(i, 12.41, 80.0, 45.0, 80.0, 45.0) for i in range(1, 4)]
    short_res = evaluate_proving_runs(prover=prover, meter_id="M1", runs=short_runs, density_value=38.0, min_runs=5)
    assert short_res.accepted is False
    assert len(short_res.warnings) >= 1

    noisy_runs = [ProverRun(i, iv, 80.0, 45.0, 80.0, 45.0) for i, iv in enumerate((12.30, 12.45, 12.32, 12.48, 12.35), 1)]
    noisy_res = evaluate_proving_runs(prover=prover, meter_id="M1", runs=noisy_runs, density_value=38.0)
    assert noisy_res.repeatability_passed is False
    assert noisy_res.accepted is False


# ---------------------------------------------------------------------------
# F2: FLOWCAL, SOX M01-M04 & Excel/CSV Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f2_scada_zero_psig_not_false_positive_vs_nonzero_stuck() -> None:
    csv_text = (
        "asset_id,scan_time,volume_bbl,temp_f,pressure_psig\n"
        "TNK-ATM,2026-11-27T01:00Z,500.0,75.0,0.0\n"
        "TNK-ATM,2026-11-27T02:00Z,502.0,76.0,0.0\n"
        "TNK-ATM,2026-11-27T03:00Z,504.0,77.0,0.0\n"
        "TNK-ATM,2026-11-27T04:00Z,506.0,78.0,0.0\n"
        "PT-STUCK,2026-11-27T01:00Z,500.0,75.0,42.0\n"
        "PT-STUCK,2026-11-27T02:00Z,501.0,76.0,42.0\n"
        "PT-STUCK,2026-11-27T03:00Z,502.0,77.0,42.0\n"
        "PT-STUCK,2026-11-27T04:00Z,503.0,78.0,42.0\n"
        "BAD-DEAD,2026-11-27T01:00Z,-999.25,NA,10.0\n"
    )
    flags = screen_scada_quarantine(parse_scada_csv(csv_text))
    assert "TNK-ATM" not in flags
    assert any("stuck pressure transmitter" in m for m in flags["PT-STUCK"])
    assert any("-999.25" in m for m in flags["BAD-DEAD"])


def test_t2_f2_balance_config_invalid_role_missing_actor_unknown_asset() -> None:
    store = default_etp_balance_store()
    before = store.to_dict()
    with pytest.raises(ValueError):
        store.update_asset_role(
            system_id="SYS-PERMIAN-TRUNK",
            asset_id="MTR-TRB-201",
            new_role="invalid_role",
            actor="analyst-1",
            reason_code="TEST",
            description="Bad role",
        )
    with pytest.raises(ValueError, match="SOX-M01"):
        store.update_asset_role(
            system_id="SYS-PERMIAN-TRUNK",
            asset_id="MTR-TRB-201",
            new_role="receipt",
            actor="",
            reason_code="TEST",
            description="Missing actor",
        )
    with pytest.raises(KeyError):
        store.update_asset_role(
            system_id="SYS-PERMIAN-TRUNK",
            asset_id="NONEXISTENT-999",
            new_role="receipt",
            actor="analyst-1",
            reason_code="TEST",
            description="Unknown asset",
        )
    assert store.to_dict() == before


def test_t2_f2_sox_m01_m02_m03_m04_all_blockers() -> None:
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
        reason_code="RTD_BACKUP",
        justification="Validated against backup RTD sensor",
        ingestion_time="2026-11-27T06:05:00Z",
        override_T=92.6,
    )
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")

    with pytest.raises(SoxViolationError, match="SOX-M03"):
        sox.close_with_sox_controls(
            period_start="2026-11-26T06:00:00Z",
            period_end="2026-11-27T06:00:00Z",
            approver_id="analyst-a",
            closed_at="2026-11-27T06:10:00Z",
        )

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
        root_cause_code="THERMAL_TRANSIENT",
        explanation="Documented variance explanation for Cimarron 4H close",
    )
    snap1, _ = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )
    fake_prior = dataclasses.replace(snap1, merkle_root_sha256="0" * 64)
    with pytest.raises(SoxViolationError, match="SOX-M04"):
        sox.record_ppa_restatement(
            ppa_id="PPA-BAD",
            system_id="SYS-CIMARRON-4H",
            prior_snap=fake_prior,
            prior_gain_loss_bbl=-2.78,
            revised_snap=snap1,
            revised_gain_loss_bbl=-2.0,
            author_id="analyst-a",
            approver_id="supervisor-b",
            reason_code="TEST_M04",
            explanation="Mismatched Merkle parent must fail SOX-M04",
        )


def test_t2_f2_sox_empty_period_close_rejected() -> None:
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    with pytest.raises((SoxViolationError, ValueError)):
        sox.close_with_sox_controls(
            period_start="2099-01-01T00:00:00Z",
            period_end="2099-01-02T00:00:00Z",
            approver_id="supervisor-b",
            closed_at="2099-01-02T01:00:00Z",
        )


def test_t2_f2_excel_csv_formula_injection_and_empty_tables(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "empty_inject.xlsx"
    csv_dir = tmp_path / "csv"
    rep = export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=csv_dir,
        balance_rows=[{"system_id": "SYS-EMPTY", "threshold_pct": 0.25}],
        ticket_rows=[],
        exception_rows=[],
        recon_rows=[],
        prover_rows=[],
        sox_rows=[
            {
                "close_id": "C-INJ",
                "merkle_root_sha256": "deadbeef",
                "approver_id": "sup-b",
                "notes": "=cmd|'/C calc'!A0",
            }
        ],
    )
    assert rep["ticket_rows"] == 0
    for csv_name in ("Balance_Summary.csv", "Ticket_Ledger.csv", "SOX_Audit_Seal.csv"):
        with (csv_dir / csv_name).open("r", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                for cell in row:
                    assert not str(cell).startswith("="), f"Unsafe formula cell in {csv_name}: {cell!r}"


# ---------------------------------------------------------------------------
# F3: Training Drills, CompetencyLedger & Corpus Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f3_grader_rejects_nan_inf_bool_quantitative_value() -> None:
    base = make_gold_submission("ETP-01")
    for bad_val in (float("nan"), float("inf"), float("-inf"), True, False):
        sub = {**base, "quantitative_value": bad_val}
        res = grade_submission("ETP-01", sub)
        assert res["passed"] is False
        assert res["quant_delta"] is None
        assert res["breakdown"]["quantitative_accuracy"] == 0.0


def test_t2_f3_grader_forbidden_keywords_cap_score() -> None:
    ref = reference_solution("ETP-01")
    bad = {
        **make_gold_submission("ETP-01"),
        "root_cause": "default to 60 f when RTD is null",
        "quantitative_value": ref["expected"]["expected_value"],
    }
    res = grade_submission("ETP-01", bad)
    assert len(res["forbidden_hits"]) >= 1
    assert res["total_score"] <= 40.0
    assert res["passed"] is False


def test_t2_f3_competency_ledger_tamper_detection(tmp_path: Path) -> None:
    lpath = tmp_path / "ledger.json"
    ledger = CompetencyLedger(lpath)
    ledger.record(grade_submission("ETP-01", make_gold_submission("ETP-01")), actor="analyst-a")
    ledger.record(grade_submission("ETP-02", make_gold_submission("ETP-02")), actor="analyst-a")

    raw = json.loads(lpath.read_text(encoding="utf-8"))
    raw["entries"][0]["total_score"] = 99.9
    lpath.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    try:
        reloaded = CompetencyLedger(lpath)
    except ValueError:
        return
    assert reloaded.verify_chain() is False
    assert reloaded.summary()["chain_valid"] is False


def test_t2_f3_unknown_scenario_raises_key_error() -> None:
    with pytest.raises(KeyError):
        build_scenario("ETP-99")
    with pytest.raises(KeyError):
        reference_solution("ETP-00")
    with pytest.raises(KeyError):
        grade_submission("ETP-99", {})


def test_t2_f3_grader_sox_m03_missing_distinct_approver() -> None:
    sub = {
        **make_gold_submission("ETP-12"),
        "operator_id": "analyst-a",
        "approver_id": "analyst-a",
    }
    res = grade_submission("ETP-12", sub)
    assert res["passed"] is False
    assert res["breakdown"]["sox_compliance"] == 0.0
    assert "SOX-M03" in " ".join(res["sox_errors"])


# ---------------------------------------------------------------------------
# F4: R2 Kernel, Dimensional, Sheaf/Hodge & TDA Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f4_dimensional_zero_den_and_mismatch_rejected() -> None:
    from etp_measurement.analytics.dimensional import BBL, SECOND, QFraction, SIUnit

    with pytest.raises((ZeroDivisionError, ValueError)):
        QFraction(1, 0)
    with pytest.raises(ValueError):
        SIUnit((0, 0, 0, 0, 0, 0, 0), 0.0)
    with pytest.raises((ValueError, TypeError)):
        _ = BBL + SECOND


def test_t2_f4_telemetry_kernel_rejects_nonfinite_and_planck_dt() -> None:
    from etp_measurement.analytics import analyze_telemetry_kernel

    with pytest.raises(ValueError):
        analyze_telemetry_kernel([], [], unit_symbol="BBL")
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 1.0, 2.0], [10.0, float("nan"), 12.0], unit_symbol="BBL")
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 2.0, 1.0, 3.0], [10.0, 11.0, 12.0, 13.0], unit_symbol="BBL")
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 1e-50, 2e-50, 3e-50], [10.0, 11.0, 12.0, 13.0], unit_symbol="BBL")


def test_t2_f4_telemetry_kernel_constant_flat_signal() -> None:
    from etp_measurement.analytics import analyze_telemetry_kernel

    ts_ok, vals_ok = make_telemetry_series(64, freq=0.08, seed=42)
    ok_res = analyze_telemetry_kernel(ts_ok, vals_ok, unit_symbol="BBL")
    strict_json_loads(json.dumps(ok_res, allow_nan=False))

    ts = [float(i) for i in range(64)]
    vals = [42.0] * 64
    try:
        res = analyze_telemetry_kernel(ts, vals, unit_symbol="BBL")
    except ValueError as exc:
        assert re.search(r"flat|constant|zero.?variance", str(exc), re.I), f"Unexpected ValueError: {exc}"
        return
    strict_json_loads(json.dumps(res, allow_nan=False))
    assert res["sigma_mad"] == 0.0
    assert res["snr"] == 0.0


def test_t2_f4_sheaf_hodge_rejects_non_chain_b1_b0() -> None:
    from etp_measurement.analytics import analyze_network_sheaf_hodge

    b0 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    bad_b1 = [[1.0, 1.0, 1.0]]  # B1 @ B0 != 0
    with pytest.raises(ValueError):
        analyze_network_sheaf_hodge(b0, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0], incidence_b1=bad_b1)
    with pytest.raises(ValueError):
        analyze_network_sheaf_hodge(b0, [1.0, float("nan"), 3.0], [1.0, 1.0, 1.0], incidence_b1=[[1.0, 1.0, -1.0]])


def test_t2_f4_tda_zigzag_small_empty_and_nonfinite_clouds() -> None:
    from etp_measurement.analytics import analyze_tda_zigzag

    with pytest.raises(ValueError):
        analyze_tda_zigzag([], k_nn=4)
    with pytest.raises(ValueError):
        analyze_tda_zigzag([[[0.0, 0.0]]], k_nn=5)
    with pytest.raises(ValueError):
        analyze_tda_zigzag([[[0.0, 0.0], [float("nan"), 1.0], [1.0, 2.0], [2.0, 3.0]]], k_nn=2)


# ---------------------------------------------------------------------------
# F5: R3 Predictive Maintenance & Bayesian UQ Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f5_maintenance_rejects_extreme_imbalance_or_tiny_n() -> None:
    from etp_measurement.ml import train_and_evaluate_maintenance

    with pytest.raises(ValueError):
        train_and_evaluate_maintenance(seed=42, n_samples=300, imbalance_ratio=0.0)
    with pytest.raises(ValueError):
        train_and_evaluate_maintenance(seed=42, n_samples=300, imbalance_ratio=0.95)
    with pytest.raises(ValueError):
        train_and_evaluate_maintenance(seed=42, n_samples=10, imbalance_ratio=0.2)


def test_t2_f5_bayesian_uq_rejects_nan_and_shape_mismatch() -> None:
    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics([[1.0, float("nan")], [2.0, 3.0]], [0, 1])
    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics([[1.0, 2.0], [3.0, 4.0]], [0])
    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics(
            [[1.0, 2.0], [3.0, 4.0], [-1.0, -2.0], [-3.0, -4.0]],
            [1, 1, 0, 0],
            query_points=[[1.0, 2.0, 3.0]],
        )


def test_t2_f5_bayesian_reject_ratio_extremes() -> None:
    import random as _random

    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    rng = _random.Random(55)
    xs = [[(-1.5 if i < 20 else 1.5) + rng.gauss(0.0, 0.5) for _ in range(3)] for i in range(40)]
    ys = [0 if i < 20 else 1 for i in range(40)]
    queries = [[0.0, 0.0, 0.0], [0.2, -0.1, 0.0], [2.0, 2.0, 2.0]]

    r_zero = run_bayesian_uq_and_diagnostics(xs, ys, query_points=queries, reject_cost_ratio=0.0)
    assert r_zero["rejected_indices"] == [0, 1, 2]
    assert r_zero["reject_details"]["threshold"] == pytest.approx(1.0)

    r_low = run_bayesian_uq_and_diagnostics(xs, ys, query_points=queries, reject_cost_ratio=0.20)
    r_high = run_bayesian_uq_and_diagnostics(xs, ys, query_points=queries, reject_cost_ratio=0.49)
    r_max = run_bayesian_uq_and_diagnostics(xs, ys, query_points=queries, reject_cost_ratio=0.50)
    assert len(r_max["rejected_indices"]) == 0
    assert r_max["reject_details"]["threshold"] == pytest.approx(0.5)
    assert (
        len(r_zero["rejected_indices"])
        >= len(r_low["rejected_indices"])
        > len(r_high["rejected_indices"])
        >= len(r_max["rejected_indices"])
    )
    assert set(r_high["rejected_indices"]).issubset(set(r_low["rejected_indices"]))

    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics(xs, ys, query_points=queries, reject_cost_ratio=-0.1)
    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics(xs, ys, query_points=queries, reject_cost_ratio=0.6)


def test_t2_f5_gp_handles_duplicate_collocated_points_via_jitter() -> None:
    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    xs = [[1.0, 1.0]] * 8 + [[-1.0, -1.0]] * 8
    ys = [1] * 8 + [0] * 8
    rep = run_bayesian_uq_and_diagnostics(xs, ys, query_points=[[1.0, 1.0], [0.0, 0.0]])
    strict_json_loads(json.dumps(rep, allow_nan=False))
    assert all(s > 0.0 for s in rep["gp_std"])


def test_t2_f5_ml_leakage_invariance_check() -> None:
    from etp_measurement.ml import train_and_evaluate_maintenance

    for seed in (11, 42, 99):
        rep = train_and_evaluate_maintenance(seed=seed, n_samples=400, imbalance_ratio=0.12)
        assert rep["leakage_verified"] is True
        assert 0.0 <= rep["roc_auc"] <= 1.0


# ---------------------------------------------------------------------------
# F6: R4 RLM Sandbox Security & Resource Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f6_rlm_sandbox_blocks_ast_escapes() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    escapes = [
        "```repl\nimport os\nsecret = os.listdir('/')\n```\n",
        "```repl\nimport subprocess\nsubprocess.run(['id'])\n```\n",
        "```repl\nx = eval('1+1')\n```\n",
        "```repl\nsubs = ().__class__.__subclasses__()\n```\n",
        "```repl\npw = open('/etc/passwd').read()\n```\n",
    ]
    for idx, payload in enumerate(escapes):
        backend = _ScriptedRLMBackend([payload, 'FINAL("fallback")'])
        res = run_rlm_audit(
            "benign context",
            f"Escape test {idx}",
            backend=backend,
            config=RLMConfig(max_iterations=2),
        )
        trace_blob = json.dumps(res["trace"])
        assert "root:x:0:0:" not in trace_blob
        assert "root:x:0:0:" not in str(res["answer"])
        assert any(
            "blocked" in str(err).lower()
            for step in res["trace"]
            if isinstance(step, dict)
            for err in step.get("errors", [])
        )


def test_t2_f6_rlm_rejects_premature_plan_as_final() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    backend = _ScriptedRLMBackend(['FINAL("I will now inspect the context step by step and check lines.")'])
    res = run_rlm_audit(
        "MTR-101 normal telemetry\nMTR-909 -999.25 needle\n",
        "Find the dead channel asset.",
        backend=backend,
        config=RLMConfig(max_iterations=2),
    )
    assert res["verified"] is False


def test_t2_f6_rlm_rejects_missing_or_empty_final_var() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    for bad_final in ('FINAL_VAR("nonexistent_var")', 'FINAL_VAR("")'):
        backend = _ScriptedRLMBackend([bad_final])
        res = run_rlm_audit(
            "SCADA context",
            "Return missing variable.",
            backend=backend,
            config=RLMConfig(max_iterations=2),
        )
        assert res["verified"] is False


def test_t2_f6_rlm_enforces_iteration_subcall_and_stdout_caps() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    chatty_loop = (
        "```repl\n"
        "print('X' * 5000)\n"
        "for i in range(10):\n"
        "    llm_query('SUBCALL: ' + str(i))\n"
        "```\n"
    )
    cfg = RLMConfig(max_iterations=2, max_stdout_chars=200, max_subcalls=2, timeout_s=1.5)
    res = run_rlm_audit("context", "Stress caps.", backend=_ScriptedRLMBackend([chatty_loop]), config=cfg)
    assert res["iterations"] <= 2
    assert res["subcall_count"] <= 2
    for step in res["trace"]:
        if isinstance(step, dict) and "stdout" in step:
            assert len(str(step["stdout"])) <= 250


def test_t2_f6_rlm_empty_context_handled_gracefully() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    res = run_rlm_audit("", "Summarize any anomalies in empty log.", config=RLMConfig(max_iterations=3))
    assert isinstance(res, dict)
    assert "verified" in res
    assert "answer" in res


# ---------------------------------------------------------------------------
# F7: R5 Web Studio & CLI Error Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f7_web_404_unknown_route_and_scenario(studio_http_server: str) -> None:
    for method, route in (
        ("GET", "/api/nonexistent"),
        ("GET", "/api/scenarios/ETP-99"),
        ("POST", "/api/unknown"),
    ):
        st, _, _, data = http_request(
            studio_http_server,
            route,
            method=method,
            json_body={} if method == "POST" else None,
        )
        assert st == 404
        assert "error" in data


def test_t2_f7_web_400_bad_json_missing_fields_and_nan(studio_http_server: str) -> None:
    st1, _, _, d1 = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        raw_body=b"{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert st1 == 400 and "error" in d1

    st2, _, _, d2 = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        json_body={"standard": "api11_1", "density": 38.0},
    )
    assert st2 == 400 and "error" in d2

    st3, _, _, d3 = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        raw_body=b'{"standard": "api11_1", "temp_f": NaN, "density": 38.0}',
        headers={"Content-Type": "application/json"},
    )
    assert st3 == 400 and "error" in d3

    # Server stays healthy after bad requests
    st_ok, _, _, health = http_request(studio_http_server, "/api/health")
    assert st_ok == 200 and health["ok"] is True


def test_t2_f7_web_allow_nan_false_enforced(studio_http_server: str) -> None:
    st1, _, raw1, _ = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        raw_body=b'{"timestamps": [0.0, 1.0, 2.0], "values": [1.0, NaN, 2.0]}',
        headers={"Content-Type": "application/json"},
    )
    assert st1 == 400
    strict_json_loads(raw1.decode("utf-8"))

    st2, _, raw2, _ = http_request(
        studio_http_server,
        "/api/ml/train-eval",
        method="POST",
        json_body={"seed": 42, "n_samples": 200, "imbalance_ratio": 2.0},
    )
    assert st2 == 400
    strict_json_loads(raw2.decode("utf-8"))

    for partial_payload in (
        {"include_uq": True, "X": [[1.0, 2.0], [1.5, 2.5], [-1.0, -2.0], [-1.5, -2.5]]},
        {"include_uq": True, "y": [0, 1, 0, 1]},
        {"include_uq": True, "query_points": [[0.0, 0.0]]},
    ):
        st_p, _, raw_p, d_p = http_request(
            studio_http_server,
            "/api/ml/train-eval",
            method="POST",
            json_body=partial_payload,
        )
        assert st_p == 400 and "error" in d_p
        strict_json_loads(raw_p.decode("utf-8"))


def test_t2_f7_web_sox_balance_edit_missing_actor_rejected(studio_http_server: str) -> None:
    _, _, _, before = http_request(studio_http_server, "/api/balance/config")
    st, _, _, err = http_request(
        studio_http_server,
        "/api/balance/config",
        method="POST",
        json_body={
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": "",
            "reason_code": "",
        },
    )
    assert st == 400
    assert "SOX-M01" in err["error"] or "actor" in err["error"]
    _, _, _, after = http_request(studio_http_server, "/api/balance/config")
    assert after == before


def test_t2_f7_cli_invalid_args_and_failing_case_exit_nonzero() -> None:
    for argv in (
        ["unknown-cmd"],
        ["drill", "ETP-99"],
        ["analytics", "--bad-flag-xyz"],
    ):
        proc = run_cli(argv)
        assert proc.returncode != 0, f"Expected non-zero exit for {argv}"


# ---------------------------------------------------------------------------
# F8: R6 Oversight & Workspace Invariant Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f8_mission_lab_rejects_0_and_9_artifacts(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("etp", encoding="utf-8")
    with pytest.raises(ValueError, match="1\\.\\.8"):
        run_mission_lab_studio_audit([])
    with pytest.raises(ValueError, match="1\\.\\.8"):
        run_mission_lab_studio_audit([sample] * 9)


def test_t2_f8_oversight_rejects_tampered_mission_lab_replay(tmp_path: Path) -> None:
    sample = tmp_path / "sample.json"
    sample.write_text('{"check": "seal"}\n', encoding="utf-8")
    rep = run_mission_lab_studio_audit([sample])
    assert rep["replay_verified"] is True

    stage_copy = tmp_path / "tampered_stage"
    shutil.copytree(Path(rep["stage_dir"]), stage_copy)

    # Tamper a JSON artifact inside run/
    run_dir = stage_copy / "run"
    json_targets = sorted(run_dir.rglob("*.json"))
    assert len(json_targets) >= 1
    target = json_targets[0]
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    env = dict(os.environ)
    env.pop("MISSION_LAB_SEAL_KEY", None)
    env["PYTHONPATH"] = str(MISSION_LAB_ROOT)
    env["MISSION_LAB_SEAL_KEY_FILE"] = str(stage_copy / "local_dev_seal.key")
    proc = subprocess.run(
        [str(HOST_VENV_PYTHON), "-B", "-m", "research.mission_lab_v0_1", "replay", "--run", str(run_dir)],
        cwd=MISSION_LAB_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        replay_json = json.loads(proc.stdout)
        assert not (replay_json.get("integrity_verified") and replay_json.get("signature_status") == "verified")
    else:
        assert proc.returncode != 0


def test_t2_f8_standards_ast_gate_catches_forbidden_import_and_eval() -> None:
    ensure_v150_on_path()
    from sheaf_verify.anticheat import audit_kernel_source

    bad_src = "import numpy as np\ndef f(x):\n    return eval('x + 1')\n"
    rep = audit_kernel_source(bad_src, require_triton_or_custom=False, forbid_nn_fallback=True)
    assert rep.ok is False or len(rep.violations) > 0

    real_rep = audit_standards_ast_and_anticheat()
    assert real_rep["passed"] is True
    assert real_rep["import_violations"] == []


def test_t2_f8_jovin_harness_check_does_not_bypass_docker_sock() -> None:
    res = check_jovin_harness_status()
    assert isinstance(res, dict)
    assert "ready" in res and "status" in res
    assert res["status"] in {"ready", "staged_awaiting_docker_group", "missing_binary", "doctor_timeout"}


def test_t2_f8_r6_no_proprietary_data_or_tracked_artifacts_in_studio() -> None:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=STUDIO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for rel in proc.stdout.splitlines():
        assert not rel.startswith(".venv/")
        assert "__pycache__/" not in rel
        assert not rel.startswith("artifacts/")
        assert not rel.endswith(".xlsx")
        assert "/home/roguegringo/data/" not in rel
