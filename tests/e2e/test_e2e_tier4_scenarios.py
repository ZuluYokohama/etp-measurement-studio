"""Tier 4 Opaque-Box E2E Tests: Realistic ETP Sr. Analyst End-to-End Scenarios (7 tests).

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

import pytest
from conftest import (
    HOST_VENV_PYTHON,
    MISSION_LAB_CHECK,
    MISSION_LAB_ROOT,
    STUDIO_ROOT,
    V150_CANONICAL_ANCHOR,
    V150_FREEZE_SHA256,
    V150_ROOT,
    VENV_PYTHON,
    http_request,
    make_gold_submission,
    make_scada_audit_log,
    make_telemetry_series,
    run_cli,
    strict_json_loads,
)
from openpyxl import load_workbook

from etp_measurement.corpus import synthesize_corpus
from etp_measurement.flowcal import (
    SoxCloseManager,
    SoxViolationError,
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
    evaluate_tank_movement,
    verify_holdfast_cimarron_parity,
)
from etp_measurement.training import CompetencyLedger


def test_t4_01_month_end_cimarron_close_sox_excel_csv(tmp_path: Path) -> None:
    parity = verify_holdfast_cimarron_parity()
    assert parity["passed"] is True

    scada_csv = (
        "asset_id,scan_time,volume_bbl,temp_f,pressure_psig\n"
        "MTR-COR-101,2026-11-27T01:00Z,1816.5,84.5,55.0\n"
        "TNK-401,2026-11-27T01:00Z,-999.25,NULL,0.0\n"
    )
    scada_rows = parse_scada_csv(scada_csv)
    flags = screen_scada_quarantine(scada_rows)
    assert "TNK-401" in flags
    recon = reconcile_tickets_vs_scada(
        tickets=[
            {"ticket_id": "TK-101", "asset_id": "MTR-COR-101", "ticket_nsv_bbl": 1817.0},
            {"ticket_id": "TK-401", "asset_id": "TNK-401", "ticket_nsv_bbl": 500.0},
        ],
        scada_rows=scada_rows,
    )
    assert recon["passed"] is False

    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    sox.apply_governed_estimate(
        overlay_id="OV-ME-1",
        reading_id="RD-01-WH-4H",
        actor="analyst-a",
        reason_code="BACKUP_RTD",
        justification="SCADA backup RTD confirmed at 92.6 F",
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

    sox.record_variance_explanation(
        system_id="SYS-CIMARRON-4H",
        actor="analyst-a",
        root_cause_code="LINE_PACK_TIMING",
        explanation="Month-end Cimarron 4-H variance explained by thermal swing",
    )
    snap, rep = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )
    assert rep["segregation_of_duties_verified"] is True

    xlsx_path = tmp_path / "month_end.xlsx"
    csv_dir = tmp_path / "csv"
    export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=csv_dir,
        balance_rows=[{"system_id": "SYS-CIMARRON-4H", "threshold_pct": 0.25}],
        ticket_rows=[
            {
                "ticket_id": "TK-101",
                "system_id": "SYS-CIMARRON-4H",
                "asset_id": "MTR-COR-101",
                "direction": "receipt",
                "indicated_bbl": 1850.0,
                "meter_factor": 0.9994,
                "ctpl": 0.9862,
                "bsw_pct": 0.35,
            },
            {
                "ticket_id": "TK-201",
                "system_id": "SYS-CIMARRON-4H",
                "asset_id": "MTR-LACT-7",
                "direction": "delivery",
                "indicated_bbl": 1848.0,
                "meter_factor": 1.0000,
                "ctpl": 0.9862,
                "bsw_pct": 0.35,
            },
        ],
        exception_rows=[],
        recon_rows=recon["items"],
        prover_rows=[],
        sox_rows=[{"close_id": snap.close_id, "merkle_root_sha256": snap.merkle_root_sha256, "approver_id": "supervisor-b"}],
    )
    wb = load_workbook(xlsx_path, data_only=False)
    assert len(wb.sheetnames) == 6
    assert str(wb["Balance_Summary"]["C2"].value).startswith("=SUMIFS(")
    for csv_name in ("Balance_Summary.csv", "Ticket_Ledger.csv"):
        with (csv_dir / csv_name).open("r", encoding="utf-8") as handle:
            for row in csv.reader(handle):
                for cell in row:
                    assert not str(cell).startswith("=")

    ovs = run_studio_oversight(extra_artifacts=[xlsx_path])
    assert ovs["passed"] is True


def test_t4_02_ppa_restatement_and_ledger_audit(
    studio_http_server: str,
    tmp_artifacts_dir: Path,
    tmp_path: Path,
) -> None:
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    sox.record_variance_explanation(
        system_id="SYS-CIMARRON-4H",
        actor="analyst-a",
        root_cause_code="PRE_PPA",
        explanation="Initial day-1 close variance documented prior to late prover ticket",
    )
    snap1, _ = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )

    prov = evaluate_proving_runs(
        prover=ProverSpec("PV-1", 12.5, 16.0, 0.5),
        meter_id="MTR-PD-102",
        runs=[
            ProverRun(i, iv, 82.0, 48.0, 82.2, 48.0)
            for i, iv in enumerate((12.4095, 12.4110, 12.4088, 12.4102, 12.4090), 1)
        ],
        density_value=38.0,
        prior_meter_factor=1.0004,
    )
    assert prov.accepted is True and prov.shift_alert is True

    sox.apply_governed_estimate(
        overlay_id="OV-PPA-LATE",
        reading_id="RD-01-WH-4H",
        actor="analyst-a",
        reason_code="PPA_PROVER_MF",
        justification="Late prover run adjustment applied as non-destructive PPA",
        ingestion_time="2026-11-27T08:00:00Z",
        override_T=91.5,
    )
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    snap2, _ = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T08:05:00Z",
    )
    ppa = sox.record_ppa_restatement(
        ppa_id="PPA-DAY1",
        system_id="SYS-CIMARRON-4H",
        prior_snap=snap1,
        prior_gain_loss_bbl=-2.78,
        revised_snap=snap2,
        revised_gain_loss_bbl=-1.95,
        author_id="analyst-a",
        approver_id="supervisor-b",
        reason_code="PPA_PROVER_MF",
        explanation="Restatement chained onto Day-1 Merkle root",
    )
    assert snap2.prior_merkle_root_sha256 == snap1.merkle_root_sha256
    assert ppa.delta_gain_loss_bbl == round(-1.95 - (-2.78), 4)

    for cid in ("ETP-02", "ETP-11"):
        st, _, _, resp = http_request(
            studio_http_server,
            f"/api/scenarios/{cid}/grade",
            method="POST",
            json_body=make_gold_submission(cid),
        )
        assert st == 200 and resp["grade"]["passed"] is True

    st_sc, _, _, scorecard = http_request(studio_http_server, "/api/scorecard")
    assert st_sc == 200
    assert scorecard["chain_valid"] is True
    assert scorecard["cases_passed"] >= 2

    ledger_disk = tmp_artifacts_dir / "competency_ledger.json"
    assert CompetencyLedger(ledger_disk).verify_chain() is True

    tampered = tmp_path / "tampered_ledger.json"
    raw = json.loads(ledger_disk.read_text(encoding="utf-8"))
    raw["entries"][0]["total_score"] = 12.34
    tampered.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    try:
        reloaded = CompetencyLedger(tampered)
    except ValueError:
        return
    assert reloaded.verify_chain() is False


def test_t4_03_pipeline_leak_bypass_isolation_sheaf_tda_uq() -> None:
    import math as _math

    from etp_measurement.analytics import (
        analyze_network_sheaf_hodge,
        analyze_tda_zigzag,
        analyze_telemetry_kernel,
    )
    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    # 4-node / 5-edge manifold with bypass triangle (e0, e1, -e2) where B1 @ B0 == 0
    b0 = [
        [-1.0, 1.0, 0.0, 0.0],
        [0.0, -1.0, 1.0, 0.0],
        [-1.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0, 1.0],
        [-1.0, 0.0, 0.0, 1.0],
    ]
    b1 = [[1.0, 1.0, -1.0, 0.0, 0.0]]
    edge_flows = [40.0, 40.0, -40.0, 100.0, 100.0]
    hodge = analyze_network_sheaf_hodge(b0, edge_flows, [100.0, 99.0, 98.0, 0.0], incidence_b1=b1)
    assert hodge["energy_identity_err"] < 1e-12
    assert hodge["coexact_share"] > 0.1
    assert len(hodge["ricci_curvatures"]) == 5

    ts_norm, vals_norm = make_telemetry_series(128, drift=0.0, noise_amp=0.03, seed=1)
    ts_leak, vals_leak = make_telemetry_series(128, drift=0.6, noise_amp=0.5, seed=2)
    k_norm = analyze_telemetry_kernel(ts_norm, vals_norm, unit_symbol="BBL")
    k_leak = analyze_telemetry_kernel(ts_leak, vals_leak, unit_symbol="BBL")

    cloud_a = [[0.2 * (i % 4), 0.2 * (i // 4)] for i in range(16)]
    cloud_b = [[3.0 * _math.cos(2.0 * _math.pi * i / 16), 3.0 * _math.sin(2.0 * _math.pi * i / 16)] for i in range(16)]
    tda = analyze_tda_zigzag([cloud_a, cloud_b], k_nn=4)
    assert tda["w1_drift"] > 0.0

    # Train Bayesian UQ + Reject Queue over extracted multi-modal features
    import random as _random

    rng = _random.Random(77)
    x_train = []
    y_train = []
    for i in range(60):
        cls = 0 if i < 30 else 1
        base = -2.0 if cls == 0 else 2.0
        x_train.append([base + rng.gauss(0.0, 0.35), base + rng.gauss(0.0, 0.35), float(k_norm["tau_star"]) if cls == 0 else float(k_leak["tau_star"])])
        y_train.append(cls)

    ambig_mid = [0.0, 0.0, 0.5 * (float(k_norm["tau_star"]) + float(k_leak["tau_star"]))]
    far_anom = [35.0, -35.0, float(k_leak["tau_star"]) + 20.0]
    in_dist = [-2.0, -2.0, float(k_norm["tau_star"])]
    uq = run_bayesian_uq_and_diagnostics(
        x_train,
        y_train,
        query_points=[in_dist, ambig_mid, far_anom],
        reject_cost_ratio=0.35,
    )
    assert uq["gp_std"][2] > uq["gp_std"][0]
    assert 1 in uq["rejected_indices"]


def test_t4_04_prover_maintenance_smote_and_rlm_scada_audit() -> None:
    from etp_measurement.ml import train_and_evaluate_maintenance
    from etp_measurement.rlm import RLMConfig, run_rlm_audit, run_rlm_benchmarks

    prov = evaluate_proving_runs(
        prover=ProverSpec("PV-1", 12.5, 16.0, 0.5),
        meter_id="MTR-PD-102",
        runs=[
            ProverRun(i, iv, 82.0, 48.0, 82.2, 48.0)
            for i, iv in enumerate((12.4095, 12.4110, 12.4088, 12.4102, 12.4090), 1)
        ],
        density_value=38.0,
        prior_meter_factor=1.0004,
    )
    assert prov.shift_alert is True

    ml_rep = train_and_evaluate_maintenance(seed=42, n_samples=600, imbalance_ratio=0.12)
    assert ml_rep["leakage_verified"] is True
    assert ml_rep["roc_auc"] >= 0.70
    assert ml_rep["macro_f1"] >= 0.55

    log = make_scada_audit_log(1800, dead_asset="MTR-909", stuck_asset="PT-404")
    rlm_res = run_rlm_audit(
        log,
        "Find all faulted assets: the dead-channel asset (-999.25 / DEAD_CHANNEL_NEEDLE) and stuck pressure asset (PT-404).",
        config=RLMConfig(max_iterations=8, max_subcalls=32),
    )
    assert rlm_res["verified"] is True
    combined_rlm = f"{rlm_res['answer']} {rlm_res['final_var_value']}"
    assert "MTR-909" in combined_rlm and "PT-404" in combined_rlm

    benches = run_rlm_benchmarks(seed=42)
    assert benches["s_niah"]["passed"] is True
    assert benches["oolong"]["passed"] is True
    assert benches["oolong_pairs"]["passed"] is True


def test_t4_05_full_cli_and_zero_cdn_web_studio_operator_session(
    studio_http_server: str,
    tmp_path: Path,
) -> None:
    p_proc = run_cli(["parity"])
    assert p_proc.returncode == 0
    assert strict_json_loads(p_proc.stdout)["passed"] is True

    c_proc = run_cli(["synthesize-corpus", "--out-dir", str(tmp_path / "corpus")])
    assert c_proc.returncode == 0
    assert strict_json_loads(c_proc.stdout)["all_verified"] is True

    st, _, html_bytes, _ = http_request(studio_http_server, "/")
    assert st == 200
    assert re.search(r"<script\b[^>]*\bsrc\s*=", html_bytes.decode("utf-8"), re.I) is None

    st_sc, _, _, scen = http_request(studio_http_server, "/api/scenarios/ETP-06")
    assert st_sc == 200 and scen["case_id"] == "ETP-06"

    st_gr, _, _, grade = http_request(
        studio_http_server,
        "/api/scenarios/ETP-06/grade",
        method="POST",
        json_body=make_gold_submission("ETP-06"),
    )
    assert st_gr == 200 and grade["grade"]["passed"] is True

    st_tnk, _, _, tnk = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        json_body={"standard": "tank_gauging", "innage_ft": 12.0, "free_water_ft": 0.2, "liquid_temp_f": 78.0, "ambient_temp_f": 68.0, "api60": 32.0, "roof_weight_lb": 40000.0},
    )
    assert st_tnk == 200 and tnk["fra_bbl"] > 0.0

    st_ngl, _, _, ngl = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        json_body={"standard": "ngl_11_2", "indicated_bbl": 1000.0, "rd_60_60": 0.5072, "temp_f": 78.4, "pressure_psig": 420.0, "pe_psig": 165.0},
    )
    assert st_ngl == 200 and ngl["CPL"] > 1.0

    ts, vals = make_telemetry_series(128, seed=5)
    st_an, _, _, an = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        json_body={"timestamps": ts, "values": vals, "unit_symbol": "BBL"},
    )
    assert st_an == 200 and an["tau_star"] >= 1

    st_ml, _, _, ml = http_request(
        studio_http_server,
        "/api/ml/train-eval",
        method="POST",
        json_body={"seed": 42, "n_samples": 300, "imbalance_ratio": 0.12},
    )
    assert st_ml == 200 and ml["leakage_verified"] is True

    st_rlm, _, _, rlm = http_request(
        studio_http_server,
        "/api/rlm/investigate",
        method="POST",
        json_body={"context": make_scada_audit_log(200), "query": "Find dead channel asset MTR-909."},
    )
    assert st_rlm == 200 and rlm["verified"] is True

    st_bal, _, _, bal = http_request(
        studio_http_server,
        "/api/balance/config",
        method="POST",
        json_body={
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": "operator-1",
            "reason_code": "SESSION_TEST",
        },
    )
    assert st_bal == 200 and "SYS-PERMIAN-TRUNK" in bal["store"]["stale_systems"]

    st_xl, _, _, xl = http_request(
        studio_http_server,
        "/api/export/xlsx?mode=path",
        method="POST",
        json_body={},
    )
    assert st_xl == 200 and Path(xl["xlsx_path"]).is_file()


def test_t4_06_multi_system_gas_ngl_crude_custody_and_corpus(tmp_path: Path) -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    # 1. Crude Tank Movement w/ FRA (api60 < roof_ref)
    tank_spec = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
    )
    crude_mv = evaluate_tank_movement(
        tank_spec,
        TankGaugeReading(10.0, 0.2, 78.0, 68.0, api60=32.0, bsw_pct=0.25),
        TankGaugeReading(16.0, 0.2, 80.0, 72.0, api60=32.0, bsw_pct=0.25),
    )
    assert crude_mv["opening"]["fra_bbl"] > 0.0

    # 2. NGL Ch. 11.2 + GPA 2145
    ngl = evaluate_ngl_volume(indicated_volume_bbl=10000.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=420.0, pe_psig=165.0)
    m2v = convert_ngl_mass_to_volume(total_mass_lb=42285.0, weight_fractions={"C3": 1.0})
    assert abs(m2v["total_gallons_60f"] - 10000.0) < 0.01

    # 3. Gas AGA 3/7 + GPA 2172 (saturated @ 14.65 psia, zb=0.997)
    orif = evaluate_aga3_orifice(hw_in_h2o=49.0, pf_psia=900.0, tf_f=75.0, c_prime=100.0, hours=24.0)
    turb = evaluate_aga7_turbine_usm(vf_acf=10000.0, pf_psig=585.27, tf_f=60.0, zf=0.92)
    assert turb["volume_mcf"] > 0.0
    qual = evaluate_gpa2172_gas_quality(
        mole_fractions={"C1": 0.90, "C2": 0.06, "C3": 0.02, "N2": 0.01, "CO2": 0.01},
        volume_mcf=orif["period_volume_mcf"],
        water_basis="saturated",
        pb_psia=14.65,
        zb=0.997,
    )
    g_bal = balance_gas_system(
        receipts=[{"mcf": orif["period_volume_mcf"], "hv_btu_scf": qual["hv_effective_btu_scf"]}],
        deliveries=[{"mcf": orif["period_volume_mcf"] * 0.999, "hv_btu_scf": qual["hv_effective_btu_scf"]}],
    )
    assert g_bal["gain_loss_mcf"] < 0.0

    xlsx_path = tmp_path / "multi_system.xlsx"
    csv_dir = tmp_path / "csv"
    export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=csv_dir,
        balance_rows=[
            {"system_id": "SYS-CRUDE", "threshold_pct": 0.25},
            {"system_id": "SYS-NGL", "threshold_pct": 0.50},
        ],
        ticket_rows=[
            {"ticket_id": "TK-C", "system_id": "SYS-CRUDE", "asset_id": "TNK-401", "direction": "inventory_close", "indicated_bbl": crude_mv["closing"]["gov_bbl"], "meter_factor": crude_mv["closing"]["ctsh"], "ctpl": crude_mv["closing"]["ctl"], "bsw_pct": 0.25},
            {"ticket_id": "TK-N", "system_id": "SYS-NGL", "asset_id": "NGL-101", "direction": "receipt", "indicated_bbl": ngl["indicated_bbl"], "meter_factor": 1.0, "ctpl": ngl["CTPL"], "bsw_pct": 0.0},
        ],
        exception_rows=[],
        recon_rows=[],
        prover_rows=[],
        sox_rows=[{"close_id": "MULTI-1", "merkle_root_sha256": "root123", "approver_id": "sup-b"}],
    )
    with (csv_dir / "Balance_Summary.csv").open("r", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            for cell in row:
                assert not str(cell).startswith("=")

    corpus_dir = tmp_path / "corpus"
    crep = synthesize_corpus(corpus_dir)
    assert crep["all_verified"] is True and crep["total_episodes"] == 60
    train_text = (corpus_dir / "etp_measurement_train.jsonl").read_text(encoding="utf-8")
    eval_text = (corpus_dir / "etp_measurement_eval.jsonl").read_text(encoding="utf-8")
    train_cases = {json.loads(ln)["case_id"] for ln in train_text.splitlines() if "case_id" in json.loads(ln)}
    eval_cases = {json.loads(ln)["case_id"] for ln in eval_text.splitlines() if "case_id" in json.loads(ln)}
    assert train_cases.isdisjoint(eval_cases)

    rlm_res = run_rlm_audit(
        train_text + eval_text,
        "Count the total number of JSONL episodes across the corpus context.",
        config=RLMConfig(max_iterations=8, max_subcalls=16),
    )
    assert rlm_res["verified"] is True


def test_t4_07_release_gate_oversight_and_r6_invariants(tmp_path: Path) -> None:
    assert run_cli(["parity"]).returncode == 0
    assert run_cli(["synthesize-corpus", "--out-dir", str(tmp_path / "corpus")]).returncode == 0
    assert run_cli(["export-xlsx", "--out-dir", str(tmp_path)]).returncode == 0
    assert (tmp_path / "etp_measurement_close.xlsx").is_file()

    ovs_out = tmp_path / "oversight_report.json"
    ovs_proc = run_cli(["oversight", "--artifacts-dir", str(tmp_path), "--out", str(ovs_out)], timeout=120.0)
    assert ovs_proc.returncode == 0, ovs_proc.stderr
    ovs_json = strict_json_loads(ovs_out.read_text(encoding="utf-8"))
    assert ovs_json["passed"] is True
    assert ovs_json["mission_lab"]["replay_verified"] is True

    ast_rep = audit_standards_ast_and_anticheat()
    assert ast_rep["passed"] is True
    assert ast_rep["import_violations"] == []

    ml_check = subprocess.run(
        [str(HOST_VENV_PYTHON), str(MISSION_LAB_CHECK)],
        cwd=MISSION_LAB_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ml_check.returncode == 0, ml_check.stdout + "\n" + ml_check.stderr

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
        "print(json.dumps({'freeze_sha': freeze['module_freeze_sha256'], 'anchor': vrep.head, 'ok': vrep.ok}))\n"
    )
    v150_proc = subprocess.run(
        [str(VENV_PYTHON), "-c", probe_script],
        cwd=V150_ROOT,
        env={"PYTHONPATH": f"{V150_ROOT}:{V150_ROOT / 'src'}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert v150_proc.returncode == 0, v150_proc.stderr
    v150_live = json.loads(v150_proc.stdout)
    assert v150_live["freeze_sha"] == V150_FREEZE_SHA256
    assert v150_live["ok"] is True and v150_live["anchor"] == V150_CANONICAL_ANCHOR

    ls_proc = subprocess.run(["git", "ls-files"], cwd=STUDIO_ROOT, capture_output=True, text=True, check=False)
    assert ls_proc.returncode == 0
    for rel in ls_proc.stdout.splitlines():
        assert "/home/roguegringo/data/" not in rel
        assert not rel.startswith("artifacts/")
        assert not rel.startswith(".venv/")
