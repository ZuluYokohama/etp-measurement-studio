"""Tier 3 Opaque-Box E2E Tests: Pairwise Cross-Feature Integrations (12 tests).

All R2-R4 modules (`etp_measurement.analytics`, `etp_measurement.ml`, `etp_measurement.rlm`)
are imported strictly inside individual test function bodies (never at module top level)
and conditional test skipping is never used.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from conftest import (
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
    default_etp_balance_store,
    export_close_workbook,
    parse_scada_csv,
    screen_scada_quarantine,
)
from etp_measurement.oversight import audit_standards_ast_and_anticheat, run_studio_oversight
from etp_measurement.standards import (
    ProverRun,
    ProverSpec,
    TankGaugeReading,
    TankShellSpec,
    build_cimarron_4h_witness_adapter,
    evaluate_ngl_volume,
    evaluate_proving_runs,
    evaluate_tank_movement,
    evaluate_tank_static,
    verify_holdfast_cimarron_parity,
)
from etp_measurement.training import CompetencyLedger, build_scenario, grade_submission


def test_t3_f1_standards_into_flowcal_sox_and_excel_csv(tmp_path: Path) -> None:
    ngl = evaluate_ngl_volume(
        indicated_volume_bbl=10000.0,
        rd_60_60=0.5072,
        t_obs_f=78.4,
        p_obs_psig=420.0,
        pe_psig=165.0,
    )
    tank_spec = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
    )
    tank = evaluate_tank_static(
        tank_spec,
        TankGaugeReading(12.0, 0.2, 78.0, 68.0, api60=32.0, bsw_pct=0.25),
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

    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    sox.register_prover_author("prover-tech")
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    sox.record_variance_explanation(
        system_id="SYS-CIMARRON-4H",
        actor="analyst-a",
        root_cause_code="T3_TEST",
        explanation="Cross-feature NGL, tank FRA, and proving close seal",
    )
    snap, _ = sox.close_with_sox_controls(
        period_start="2026-11-26T06:00:00Z",
        period_end="2026-11-27T06:00:00Z",
        approver_id="supervisor-b",
        closed_at="2026-11-27T06:10:00Z",
    )

    xlsx_path = tmp_path / "cross.xlsx"
    csv_dir = tmp_path / "csv"
    export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=csv_dir,
        balance_rows=[{"system_id": "SYS-MIX", "threshold_pct": 0.25}],
        ticket_rows=[
            {
                "ticket_id": "TK-NGL",
                "system_id": "SYS-MIX",
                "asset_id": "NGL-101",
                "direction": "receipt",
                "indicated_bbl": ngl["indicated_bbl"],
                "meter_factor": 1.0,
                "ctpl": ngl["CTPL"],
                "bsw_pct": 0.0,
            },
            {
                "ticket_id": "TK-TNK",
                "system_id": "SYS-MIX",
                "asset_id": "TNK-401",
                "direction": "inventory_close",
                "indicated_bbl": tank.gov_bbl,
                "meter_factor": tank.ctsh,
                "ctpl": tank.ctl,
                "bsw_pct": 0.25,
            },
        ],
        exception_rows=[],
        recon_rows=[],
        prover_rows=[prov.to_dict()],
        sox_rows=[{"close_id": snap.close_id, "merkle_root_sha256": snap.merkle_root_sha256, "approver_id": "supervisor-b"}],
    )
    wb = load_workbook(xlsx_path, data_only=False)
    assert wb["Prover_MF_History"]["C2"].value == pytest.approx(prov.composite_meter_factor, abs=1e-6)
    with (csv_dir / "Ticket_Ledger.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert not any(str(c).startswith("=") for r in rows[1:] for c in r)


def test_t3_f1_cimarron_network_into_sheaf_hodge_and_dimensional() -> None:
    from etp_measurement.analytics import analyze_network_sheaf_hodge
    from etp_measurement.analytics.dimensional import BBL, SECOND

    ad = build_cimarron_4h_witness_adapter()
    ad.validate()
    ad.correct()
    balances, _ = ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    gl = balances["SYS-CIMARRON-4H"].gain_loss_nsv
    assert ((BBL / SECOND) * SECOND).same_dims(BBL)

    # 3-node custody balance topology carrying Cimarron residual
    b0 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    b1 = [[1.0, 1.0, -1.0]]
    edge_flows = [1170.0, 1170.0 + gl, gl]
    res = analyze_network_sheaf_hodge(b0, edge_flows, [1170.0, 0.0, -1170.0], incidence_b1=b1)
    assert res["energy_identity_err"] < 1e-12
    assert res["h0_share"] + res["coexact_share"] + res["h1_share"] == pytest.approx(1.0, abs=1e-5)


def test_t3_f4_kernel_tda_features_into_bayesian_uq() -> None:
    import math as _math

    from etp_measurement.analytics import analyze_tda_zigzag, analyze_telemetry_kernel
    from etp_measurement.ml import run_bayesian_uq_and_diagnostics

    xs = []
    ys = []
    for idx in range(24):
        drifted = idx >= 12
        ts, vals = make_telemetry_series(
            128,
            freq=0.08,
            drift=0.4 if drifted else 0.0,
            noise_amp=0.5 if drifted else 0.03,
            seed=100 + idx,
        )
        kres = analyze_telemetry_kernel(ts, vals, unit_symbol="BBL")
        cloud = [
            [vals[j], vals[j + 1]] if not drifted else [2.0 * _math.cos(j), 2.0 * _math.sin(j)]
            for j in range(12)
        ]
        tres = analyze_tda_zigzag([cloud, [[p[0] * (1.5 if drifted else 1.0) + 0.1, p[1]] for p in cloud]], k_nn=3)
        if drifted:
            assert tres["w1_drift"] > 0.0
        xs.append(
            [
                float(kres["tau_star"]),
                float(kres["sigma_mad"]),
                float(kres["hvg_ks_stat"]),
                float(kres["haar_scaling_alpha"]),
                float(tres["w1_drift"]),
            ]
        )
        ys.append(1 if drifted else 0)

    uq = run_bayesian_uq_and_diagnostics(xs, ys, query_points=[xs[0], xs[-1]], reject_cost_ratio=0.35)
    strict_json_loads(json.dumps(uq, allow_nan=False))
    assert len(uq["posterior_probs"]) == 2
    assert uq["posterior_probs"][0][0] > uq["posterior_probs"][0][1]
    assert uq["posterior_probs"][1][1] > uq["posterior_probs"][1][0]
    assert uq["gp_mean"][1] > uq["gp_mean"][0]
    assert uq["rademacher_complexity"] > 0.0
    assert uq["margin_bound"] > 0.0


def test_t3_f2_rlm_audits_multiday_scada_and_sox_logs() -> None:
    from etp_measurement.rlm import RLMConfig, run_rlm_audit

    log = make_scada_audit_log(1050, dead_asset="MTR-909", stuck_asset="PT-404")
    # Confirm F2 parser/quarantine agrees on a slice containing the dead channel
    slice_lines = ["asset_id,scan_time,volume_bbl,temp_f,pressure_psig"]
    for raw in log.splitlines()[1:]:
        parts = raw.split(",")
        if parts[1] in {"MTR-909", "PT-404"}:
            slice_lines.append(",".join(parts[1:6]))
    flags = screen_scada_quarantine(parse_scada_csv("\n".join(slice_lines)))
    assert "MTR-909" in flags and "PT-404" in flags

    res = run_rlm_audit(
        log,
        "Identify the dead-channel asset (-999.25) and stuck pressure transmitter asset (42.0) in the SCADA log.",
        config=RLMConfig(max_iterations=8, max_subcalls=24),
    )
    assert res["verified"] is True
    combined = f"{res['answer']} {res['final_var_value']}"
    assert "MTR-909" in combined and "PT-404" in combined


def test_t3_f5_ml_uq_via_cli_and_web_api(studio_http_server: str) -> None:
    cli_proc = run_cli(["train-ml"], timeout=120.0)
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_json = strict_json_loads(cli_proc.stdout)
    assert cli_json["leakage_verified"] is True

    st, _, _, web_json = http_request(
        studio_http_server,
        "/api/ml/train-eval",
        method="POST",
        json_body={"seed": 42, "n_samples": 400, "imbalance_ratio": 0.12},
    )
    assert st == 200
    assert web_json["leakage_verified"] is True
    assert web_json["roc_auc"] >= 0.70
    assert web_json["macro_f1"] >= 0.55


def test_t3_f4_kernel_sheaf_tda_via_cli_and_web_api(studio_http_server: str) -> None:
    cli_proc = run_cli(["analytics"], timeout=120.0)
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_json = strict_json_loads(cli_proc.stdout)
    assert cli_json["tau_star"] >= 1

    ts, vals = make_telemetry_series(128, seed=19)
    st, _, _, web_json = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        json_body={"timestamps": ts, "values": vals, "unit_symbol": "BBL"},
    )
    assert st == 200
    assert web_json["tau_star"] >= 1
    assert web_json["cayley_spectral_norm"] <= 1.0 + 1e-9
    assert "hvg_ks_stat" in web_json


def test_t3_f6_rlm_investigate_via_cli_and_web_api(studio_http_server: str) -> None:
    cli_proc = run_cli(["rlm-probe"], timeout=120.0)
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_json = strict_json_loads(cli_proc.stdout)
    assert cli_json["verified"] is True

    log = make_scada_audit_log(300, dead_asset="MTR-909")
    st, _, _, web_json = http_request(
        studio_http_server,
        "/api/rlm/investigate",
        method="POST",
        json_body={"context": log, "query": "Locate the dead channel asset with -999.25 and DEAD_CHANNEL_NEEDLE."},
    )
    assert st == 200
    assert web_json["verified"] is True
    assert web_json["subcall_count"] >= 0


def test_t3_f3_drills_ledger_corpus_via_cli_and_web(studio_http_server: str, tmp_path: Path) -> None:
    st0, _, _, scen = http_request(studio_http_server, "/api/scenarios/ETP-01")
    assert st0 == 200 and scen["case_id"] == "ETP-01"

    st1, _, _, graded = http_request(
        studio_http_server,
        "/api/scenarios/ETP-01/grade",
        method="POST",
        json_body=make_gold_submission("ETP-01"),
    )
    assert st1 == 200 and graded["grade"]["passed"] is True

    st2, _, _, scorecard = http_request(studio_http_server, "/api/scorecard")
    assert st2 == 200
    assert scorecard["chain_valid"] is True
    assert scorecard["cases_passed"] >= 1

    st3, _, _, prev = http_request(studio_http_server, "/api/corpus/preview")
    assert st3 == 200
    assert prev["manifest"]["total_episodes"] == 60

    drill_dir = tmp_path / "drill_art"
    cli_proc = run_cli(["drill", "ETP-03", "--grade-reference", "--artifacts-dir", str(drill_dir)])
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert strict_json_loads(cli_proc.stdout)["passed"] is True
    assert (drill_dir / "competency_ledger.json").is_file()


def test_t3_f1_standards_parity_verified_by_oversight_ast_and_replay() -> None:
    parity = verify_holdfast_cimarron_parity()
    assert parity["passed"] is True
    ast_rep = audit_standards_ast_and_anticheat()
    assert ast_rep["passed"] is True
    assert ast_rep["import_violations"] == []
    ovs = run_studio_oversight()
    assert ovs["passed"] is True
    assert ovs["mission_lab"]["replay_verified"] is True


def test_t3_f2_excel_and_ledger_sealed_in_oversight_dag(tmp_path: Path) -> None:
    xlsx_path = tmp_path / "close.xlsx"
    export_close_workbook(
        output_xlsx=xlsx_path,
        csv_dir=tmp_path / "csv",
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
    ledger_path = tmp_path / "ledger.json"
    CompetencyLedger(ledger_path).record(
        grade_submission("ETP-01", make_gold_submission("ETP-01")),
        actor="analyst-a",
    )
    corpus_rep = synthesize_corpus(tmp_path / "corpus")
    ovs = run_studio_oversight(
        extra_artifacts=[xlsx_path, ledger_path, Path(corpus_rep["manifest_path"])],
    )
    assert ovs["mission_lab"]["accepted"] is True
    assert ovs["mission_lab"]["replay_verified"] is True


def test_t3_f1_standards_oracle_drives_scenario_grading() -> None:
    # Compute ETP-03 directly from public tank_gauging API
    prob03 = build_scenario("ETP-03")
    t03 = prob03["telemetry"]
    tank_spec = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0), (30.0, 15000.0)),
        floating_roof_weight_lb=42000.0,
        roof_ref_api60=40.0,
    )
    mv = evaluate_tank_movement(
        tank_spec,
        TankGaugeReading(**t03["opening"]),
        TankGaugeReading(**t03["closing"]),
    )
    sub03 = {
        **make_gold_submission("ETP-03"),
        "quantitative_value": mv["net_inventory_change_nsv_bbl"],
    }
    res03 = grade_submission("ETP-03", sub03)
    assert res03["passed"] is True
    assert res03["total_score"] >= 80.0

    # Compute ETP-08 directly from public ngl_11_2 API
    prob08 = build_scenario("ETP-08")
    t08 = prob08["telemetry"]
    ngl = evaluate_ngl_volume(
        indicated_volume_bbl=t08["iv_bbl"],
        rd_60_60=t08["rd_60_60"],
        t_obs_f=t08["t_obs_f"],
        p_obs_psig=t08["p_obs_psig"],
        pe_psig=t08["pe_psig"],
        meter_factor=t08["mf"],
    )
    sub08 = {
        **make_gold_submission("ETP-08"),
        "quantitative_value": ngl["nsv_60f_pe_bbl"],
    }
    res08 = grade_submission("ETP-08", sub08)
    assert res08["passed"] is True
    assert res08["total_score"] >= 80.0


def test_t3_f2_balance_config_role_flip_detected_by_sheaf_hodge() -> None:
    from etp_measurement.analytics import analyze_network_sheaf_hodge

    store = default_etp_balance_store()
    # Flip delivery meter MTR-TRB-201 to receipt (like ETP-10)
    store.update_asset_role(
        system_id="SYS-PERMIAN-TRUNK",
        asset_id="MTR-TRB-201",
        new_role="receipt",
        actor="fault-test",
        reason_code="FLIP_TEST",
        description="Simulate inverted sign role",
    )
    bad_sign = store.groups["SYS-PERMIAN-TRUNK"].signed_roles()["MTR-TRB-201"]
    assert bad_sign == -1

    # 2-node balance graph: node 0 = pipeline header, node 1 = boundary sink
    b0 = [[-1.0, 1.0], [-1.0, 1.0]]
    # Edge 0: receipt +1500; Edge 1: delivery signed inversely (-1500 vs +1500)
    bad_flows = [1500.0, bad_sign * 1500.0]
    bad_hodge = analyze_network_sheaf_hodge(b0, bad_flows, [0.0, 0.0])

    # Restore delivery role (+1)
    store.update_asset_role(
        system_id="SYS-PERMIAN-TRUNK",
        asset_id="MTR-TRB-201",
        new_role="delivery",
        actor="analyst-a",
        reason_code="RESTORE_ROLE",
        description="Restore delivery role",
    )
    good_sign = store.groups["SYS-PERMIAN-TRUNK"].signed_roles()["MTR-TRB-201"]
    assert good_sign == 1
    good_flows = [1500.0, good_sign * 1500.0]
    good_hodge = analyze_network_sheaf_hodge(b0, good_flows, [0.0, 0.0])

    assert bad_hodge["energy_identity_err"] < 1e-12
    assert good_hodge["energy_identity_err"] < 1e-12
    assert bad_hodge["h0_share"] == pytest.approx(0.0, abs=1e-6)
    assert bad_hodge["h1_share"] == pytest.approx(1.0, abs=1e-6)
    assert good_hodge["h0_share"] == pytest.approx(1.0, abs=1e-6)
    assert good_hodge["h1_share"] == pytest.approx(0.0, abs=1e-6)
