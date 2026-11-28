"""Tier 5 White-Box Adversarial E2E Tests: Validation, Security, Physics & Edge Cases.

All R2-R4 modules (`etp_measurement.analytics`, `etp_measurement.ml`, `etp_measurement.rlm`)
are imported strictly inside individual test function bodies (never at module top level)
and conditional test skipping is never used.
"""

from __future__ import annotations

import csv
import http.client
import json
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import (
    http_request,
    make_gold_submission,
    make_scada_audit_log,
    run_cli,
    strict_json_loads,
)

from etp_measurement.flowcal import (
    SoxCloseManager,
    SoxViolationError,
    export_close_workbook,
)
from etp_measurement.standards import (
    TankGaugeReading,
    TankShellSpec,
    balance_gas_system,
    build_cimarron_4h_witness_adapter,
    evaluate_aga3_orifice,
    evaluate_tank_movement,
    evaluate_tank_static,
)
from etp_measurement.training import CompetencyLedger, LedgerTamperError, grade_submission

# ---------------------------------------------------------------------------
# 1. Web Server Adversarial Input & Validation Tests
# ---------------------------------------------------------------------------


def test_t5_web_gas_aga_rejects_falsy_mole_fractions(studio_http_server: str) -> None:
    """Falsy mole_fractions ({}, [], 0, '', False, None) must return HTTP 400, never silently default."""
    for bad_mf in ({}, [], 0, "", False, None):
        st, _, _, data = http_request(
            studio_http_server,
            "/api/standards/calculate",
            method="POST",
            json_body={
                "standard": "gas_aga",
                "hw_in_h2o": 42.0,
                "pf_psia": 810.0,
                "temp_f": 74.0,
                "mole_fractions": bad_mf,
            },
        )
        assert st == 400, f"Expected HTTP 400 for mole_fractions={bad_mf!r}, got {st}: {data}"
        assert "error" in data


def test_t5_web_api11_1_rejects_negative_iv_mf_and_out_of_range_bsw(studio_http_server: str) -> None:
    """api11_1 endpoint must reject negative indicated_bbl, non-positive meter_factor, and BS&W outside [0, 100]."""
    for extra in (
        {"indicated_bbl": -1000.0},
        {"meter_factor": 0.0},
        {"meter_factor": -1.0},
        {"bsw_pct": -0.5},
        {"bsw_pct": 100.5},
        {"bsw_pct": 500.0},
    ):
        st, _, _, data = http_request(
            studio_http_server,
            "/api/standards/calculate",
            method="POST",
            json_body={"standard": "api11_1", "temp_f": 80.0, "density": 38.0, **extra},
        )
        assert st == 400, f"Expected HTTP 400 for {extra!r}, got {st}: {data}"
        assert "error" in data


def test_t5_web_sox_balance_and_grade_reject_null_or_non_str_actor(studio_http_server: str) -> None:
    """SOX actor/reason_code/description must reject null/non-string values instead of coercing str(None) -> 'None'."""
    _, _, _, before = http_request(studio_http_server, "/api/balance/config")
    for bad_payload in (
        {
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": None,
            "reason_code": "TEST",
        },
        {
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": "analyst-a",
            "reason_code": None,
        },
        {
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": "analyst-a",
            "reason_code": "TEST",
            "description": None,
        },
        {
            "system_id": "SYS-PERMIAN-TRUNK",
            "asset_id": "MTR-TRB-201",
            "new_role": "receipt",
            "actor": 123,
            "reason_code": "TEST",
        },
    ):
        st, _, _, err = http_request(
            studio_http_server,
            "/api/balance/config",
            method="POST",
            json_body=bad_payload,
        )
        assert st == 400, f"Expected HTTP 400 for {bad_payload!r}, got {st}"
        assert "error" in err
    _, _, _, after = http_request(studio_http_server, "/api/balance/config")
    assert after == before

    bad_grade = {**make_gold_submission("ETP-01"), "operator_id": None}
    st_g, _, _, err_g = http_request(
        studio_http_server,
        "/api/scenarios/ETP-01/grade",
        method="POST",
        json_body=bad_grade,
    )
    assert st_g == 400 and "error" in err_g


def test_t5_web_malformed_http_oversized_nonobject_and_methods(studio_http_server: str) -> None:
    """Server must return 400 on malformed UTF-8, JSON array, oversized/negative Content-Length, and 501 on PUT."""
    host, port_s = studio_http_server.removeprefix("http://").split(":")
    port = int(port_s)

    # 1. Invalid UTF-8 bytes
    st_utf, _, _, d_utf = http_request(
        studio_http_server,
        "/api/standards/calculate",
        method="POST",
        raw_body=b"\xff\xfe\xfd",
        headers={"Content-Type": "application/json"},
    )
    assert st_utf == 400 and "error" in d_utf

    # 2. JSON array instead of object
    st_arr, _, _, d_arr = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        raw_body=b"[1, 2, 3]",
        headers={"Content-Type": "application/json"},
    )
    assert st_arr == 400 and "error" in d_arr

    # 3. Oversized and negative Content-Length headers
    for bad_len in ("20000000", "-5"):
        conn = http.client.HTTPConnection(host, port, timeout=10)
        conn.putrequest("POST", "/api/standards/calculate")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", bad_len)
        conn.endheaders()
        resp = conn.getresponse()
        assert resp.status == 400
        strict_json_loads(resp.read().decode("utf-8"))
        conn.close()

    # 4. Unsupported HTTP method PUT
    st_put, _, _, _ = http_request(studio_http_server, "/api/health", method="PUT")
    assert st_put == 501

    # 5. Server remains healthy
    st_ok, _, _, health = http_request(studio_http_server, "/api/health")
    assert st_ok == 200 and health["ok"] is True


def test_t5_web_rlm_max_subcalls_zero_contract(studio_http_server: str) -> None:
    """max_subcalls=0 must be consistent across studio.html, web/server.py, cli.py, and RLMConfig."""
    log = make_scada_audit_log(60)
    st, _, _, data = http_request(
        studio_http_server,
        "/api/rlm/investigate",
        method="POST",
        json_body={"context": log, "query": "Find dead channel asset MTR-909.", "max_subcalls": 0},
    )
    assert st == 200
    assert data["subcall_count"] == 0
    assert data["verified"] is True

    cli_proc = run_cli(["rlm-probe", "--max-subcalls", "0"], timeout=60.0)
    assert cli_proc.returncode == 0, cli_proc.stderr
    cli_json = strict_json_loads(cli_proc.stdout)
    assert cli_json["subcall_count"] == 0
    assert cli_json["verified"] is True


# ---------------------------------------------------------------------------
# 2. CLI Adversarial Edge Cases
# ---------------------------------------------------------------------------


def test_t5_cli_train_ml_with_uq_low_imbalance_ratio() -> None:
    """etp-studio train-ml --with-uq must succeed at imbalance_ratio=0.02 and 0.04 when n_samples is sufficient."""
    for n_s, ir in ((600, "0.02"), (400, "0.04")):
        proc = run_cli(
            ["train-ml", "--seed", "42", "--n-samples", str(n_s), "--imbalance-ratio", ir, "--with-uq"],
            timeout=120.0,
        )
        assert proc.returncode == 0, f"train-ml --with-uq failed at n={n_s}, ir={ir}: {proc.stderr}"
        parsed = strict_json_loads(proc.stdout)
        assert parsed["leakage_verified"] is True
        assert "bayesian_uq" in parsed
        assert len(parsed["bayesian_uq"]["gp_std"]) >= 1


def test_t5_cli_invalid_subcommand_boundaries(tmp_path: Path) -> None:
    """CLI rejects negative seeds, invalid units, and non-directory --out-dir cleanly."""
    bad_file = tmp_path / "existing_file"
    bad_file.write_text("x", encoding="utf-8")

    for argv in (
        ["analytics", "--samples", "3"],
        ["analytics", "--unit", "INVALID_UNIT"],
        ["analytics", "--seed", "-1"],
        ["train-ml", "--n-samples", "20"],
        ["train-ml", "--imbalance-ratio", "0.01"],
        ["rlm-probe", "--query", "   "],
        ["export-xlsx", "--out-dir", str(bad_file)],
    ):
        proc = run_cli(argv, timeout=60.0)
        assert proc.returncode != 0, f"Expected non-zero exit for {argv}"


# ---------------------------------------------------------------------------
# 3. Standards & FLOWCAL Physics/SOX/Export Adversarial Tests
# ---------------------------------------------------------------------------


def test_t5_standards_empty_tank_fra_and_gas_overflow_guards() -> None:
    """Empty/zero-GOV tanks must not receive floating-roof displacement; AGA overflow/bad receipts must raise ValueError."""
    spec_empty = TankShellSpec(
        "TNK-EMPTY",
        ((0.0, 0.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
    )
    res_empty = evaluate_tank_static(
        spec_empty,
        TankGaugeReading(innage_ft=0.0, free_water_ft=0.0, liquid_temp_f=75.0, ambient_temp_f=70.0, api60=50.0),
    )
    assert res_empty.gov_bbl == 0.0
    assert res_empty.fra_bbl == 0.0
    assert res_empty.gsv_bbl == 0.0
    assert res_empty.nsv_bbl == 0.0

    with pytest.raises(ValueError):
        evaluate_aga3_orifice(hw_in_h2o=1e200, pf_psia=1e200, tf_f=70.0, c_prime=1e200)
    with pytest.raises(ValueError):
        balance_gas_system(receipts=[123], deliveries=[])  # type: ignore[list-item]


def test_t5_flowcal_sox_m02_rejects_nan_bool_nonpos_override_and_excel_validates_tickets(tmp_path: Path) -> None:
    """SOX-M02 threshold_pct_override must reject NaN/bool/<=0; excel_export must reject invalid ticket bounds."""
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")

    for bad_thresh in (float("nan"), float("inf"), 0.0, -1.0, True, False):
        with pytest.raises(SoxViolationError):
            sox.close_with_sox_controls(
                period_start="2026-11-26T06:00:00Z",
                period_end="2026-11-27T06:00:00Z",
                approver_id="supervisor-b",
                closed_at="2026-11-27T06:10:00Z",
                threshold_pct_override=bad_thresh,  # type: ignore[arg-type]
            )

    for bad_ticket in (
        {"ticket_id": "T1", "system_id": "S1", "asset_id": "M1", "direction": "receipt", "indicated_bbl": -10.0, "meter_factor": 1.0, "ctpl": 1.0, "bsw_pct": 0.0},
        {"ticket_id": "T1", "system_id": "S1", "asset_id": "M1", "direction": "receipt", "indicated_bbl": 100.0, "meter_factor": -1.0, "ctpl": 1.0, "bsw_pct": 0.0},
        {"ticket_id": "T1", "system_id": "S1", "asset_id": "M1", "direction": "receipt", "indicated_bbl": 100.0, "meter_factor": 1.0, "ctpl": 1.0, "bsw_pct": 150.0},
    ):
        with pytest.raises(ValueError):
            export_close_workbook(
                output_xlsx=tmp_path / "bad.xlsx",
                csv_dir=tmp_path / "csv",
                balance_rows=[{"system_id": "S1", "threshold_pct": 0.25}],
                ticket_rows=[bad_ticket],
                exception_rows=[],
                recon_rows=[],
                prover_rows=[],
                sox_rows=[],
            )

    # All OWASP CSV injection triggers sanitized
    csv_dir = tmp_path / "csv_inj"
    export_close_workbook(
        output_xlsx=tmp_path / "inj.xlsx",
        csv_dir=csv_dir,
        balance_rows=[],
        ticket_rows=[],
        exception_rows=[
            {"exception_id": f"E{i}", "asset_id": "M1", "rule": "R", "severity": "HIGH", "diagnostic_tag": "D", "message": payload, "status": "OPEN"}
            for i, payload in enumerate(("=1+1", "+cmd", "-cmd", "@SUM(A1)", "\t=1", "\r=1", "\n=1"))
        ],
        recon_rows=[],
        prover_rows=[],
        sox_rows=[],
    )
    with (csv_dir / "Exception_Queue.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for row in rows[1:]:
        assert row[5].startswith("'")


# ---------------------------------------------------------------------------
# 4. Analytics (Kernel / Sheaf / Spectral / TDA) Degenerate & Edge Cases
# ---------------------------------------------------------------------------


def test_t5_analytics_kernel_and_sheaf_spectral_degenerate_inputs() -> None:
    """Kernel n=4 minimal streams, 1e308 overflow guard, V=1/zero-edge sheaf, and bool/empty spectral guards."""
    from etp_measurement.analytics import analyze_network_sheaf_hodge, analyze_telemetry_kernel
    from etp_measurement.analytics.sheaf_hodge_spectral import (
        normalized_laplacian_and_ncut,
        sheaf_gnn_message_passing,
    )

    for vals in ([1.0, 1.0, 1.0, 2.0], [1.0, 2.0, 1.0, 2.0], [5.0, 5.0, 5.0, 5.0]):
        res = analyze_telemetry_kernel([0.0, 1.0, 2.0, 3.0], vals, unit_symbol="BBL")
        strict_json_loads(json.dumps(res, allow_nan=False))
        assert res["cayley_spectral_norm"] <= 1.0 + 1e-9

    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 1.0, 2.0, 3.0], [1e308, -1e308, 1e308, -1e308])

    r_v1 = analyze_network_sheaf_hodge([[0.0]], [0.0], [1.0])
    assert r_v1["fiedler_value"] == 0.0 and r_v1["energy_identity_err"] == 0.0

    r_0e = analyze_network_sheaf_hodge([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [1.0, 2.0], [1.0, 2.0, 3.0])
    assert r_0e["h1_share"] == pytest.approx(1.0)
    assert r_0e["fiedler_value"] == 0.0

    with pytest.raises(ValueError):
        normalized_laplacian_and_ncut(np.zeros((0, 0)))
    with pytest.raises(ValueError):
        sheaf_gnn_message_passing([[-1.0, 1.0]], [1.0, -1.0], seed=True)  # type: ignore[arg-type]


def test_t5_analytics_tda_degenerate_and_null_graph_bounds() -> None:
    """TDA handles identical/colinear clouds, mismatched vertex counts, and empty exclude_short complexes; null graph rejects OOB edges."""
    from etp_measurement.analytics import analyze_tda_zigzag
    from etp_measurement.analytics.tda_zigzag import degree_preserving_null_graph

    r_col = analyze_tda_zigzag([[[0.0, 0.0]] * 5, [[0.0, 0.0]] * 5], k_nn=2)
    assert r_col["betti_1"] == [0, 0]
    assert r_col["w1_drift"] == 0.0

    c_small = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    c_big = c_small + [[0.5, 0.5], [0.2, 0.8]]
    r_diff = analyze_tda_zigzag([c_small, c_big], k_nn=2)
    strict_json_loads(json.dumps(r_diff, allow_nan=False))
    assert len(r_diff["betti_0"]) == 2

    with pytest.raises(ValueError):
        degree_preserving_null_graph([(0, 99)], n_vertices=4)


# ---------------------------------------------------------------------------
# 5. ML & Bayesian UQ Edge Cases
# ---------------------------------------------------------------------------


def test_t5_ml_gp_bool_y_constant_x_and_extreme_scale() -> None:
    """GP rejects bool y; Bayesian UQ handles constant X and rejects overflowed extreme inputs."""
    from etp_measurement.ml import run_bayesian_uq_and_diagnostics
    from etp_measurement.ml.bayesian_uq import GaussianProcessDriftRegressor

    with pytest.raises(ValueError):
        GaussianProcessDriftRegressor().fit([[1.0, 2.0], [3.0, 4.0]], [True, False])  # type: ignore[list-item]

    r_const = run_bayesian_uq_and_diagnostics([[1.0, 2.0]] * 6, [0, 1, 0, 1, 0, 1])
    strict_json_loads(json.dumps(r_const, allow_nan=False))

    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics(
            [[1e200, 1.0], [2e200, 2.0], [-1e200, -1.0], [-2e200, -2.0]],
            [0, 0, 1, 1],
        )


# ---------------------------------------------------------------------------
# 6. RLM Sandbox Security & Engine Edge Cases
# ---------------------------------------------------------------------------


def test_t5_rlm_sandbox_blocks_advanced_escapes_and_resource_bombs() -> None:
    """Sandbox blocks f-string/closure/exception-frame escapes, ReDoS, width bombs, and memory/loop bombs."""
    from etp_measurement.rlm import REPLSandbox, run_rlm_audit

    sb = REPLSandbox("benign context", max_stdout_chars=200, timeout_s=1.0, max_loop_steps=5000)
    attacks = [
        "(lambda: 1).__closure__",
        'f"{().__class__}"',
        'f"{1:10000000d}"',
        '"%10000000s" % "a"',
        'format("a", "10000000")',
        "try:\n    1/0\nexcept ZeroDivisionError as e:\n    t = e.__traceback__",
        "import re\np = re.compile(r'(a+)+b')\np.match('a' * 30 + 'c')",
        "import re\nre.sub('a', lambda m: 'x' * 500_000, 'aaaaaaaaaa')",
        "x = [i for i in range(1000) for j in range(1000)]",
        "while True:\n    try:\n        pass\n    except Exception:\n        pass",
        "b = bytes(10_000_000)",
        "s = 'a'.join(['b'] * 3_000_000)",
        "x = int('9' * 100000)",
        "x = 2 ** 100000",
        "x = 1 << 100000",
        "re.compile = lambda x: x",
        "re.__dict__",
        "a = [1, 2]\na[:] = range(3_000_000)",
        "a = [1] * 1000\nfor _ in range(20):\n    a.extend(a)",
        "s = 'a' * 1000\ns2 = s.replace('a', 'b' * 3000)",
    ]
    for code in attacks:
        res = sb.execute(code)
        assert res.ok is False, f"Attack unexpectedly succeeded: {code!r}"
        assert res.error is not None and "blocked" in res.error.lower()

    with pytest.raises(ValueError):
        run_rlm_audit("context", "")


# ---------------------------------------------------------------------------
# 7. CompetencyLedger Validation
# ---------------------------------------------------------------------------


def test_t5_training_competency_ledger_rejects_empty_actor(tmp_path: Path) -> None:
    """CompetencyLedger.record must reject empty or whitespace-only actor strings."""
    ledger = CompetencyLedger(tmp_path / "ledger.json")
    gold_res = grade_submission("ETP-01", make_gold_submission("ETP-01"))
    with pytest.raises(ValueError):
        ledger.record(gold_res, actor="")
    with pytest.raises(ValueError):
        ledger.record(gold_res, actor="   ")
    with pytest.raises(LedgerTamperError):
        bad_path = tmp_path / "bad_ledger.json"
        bad_path.write_text('{"entries": "not-a-list"}', encoding="utf-8")
        CompetencyLedger(bad_path)


# ---------------------------------------------------------------------------
# 8. Tier 5 Iteration 2 Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_t5_analytics_kernel_extreme_scale_no_overflow_error(studio_http_server: str) -> None:
    """Extreme-scale telemetry streams must return finite JSON or raise ValueError/HTTP 400, never OverflowError."""
    from etp_measurement.analytics import analyze_telemetry_kernel

    for scale in (1e155, 1e160, 1e200):
        try:
            res = analyze_telemetry_kernel([0.0, 1.0, 2.0, 3.0], [scale, 0.0, scale, 0.0])
            strict_json_loads(json.dumps(res, allow_nan=False))
        except ValueError:
            pass

    st, _, _, data = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        json_body={
            "mode": "kernel",
            "timestamps": [0.0, 1.0, 2.0, 3.0],
            "values": [1e160, 0.0, 1e160, 0.0],
        },
    )
    assert st in (200, 400), f"Unexpected status {st}: {data}"
    if st == 200:
        strict_json_loads(json.dumps(data, allow_nan=False))
    else:
        assert "error" in data

    st_ovf, _, _, data_ovf = http_request(
        studio_http_server,
        "/api/analytics/kernel",
        method="POST",
        json_body={
            "mode": "kernel",
            "timestamps": [0.0, 1.0, 2.0, 3.0],
            "values": [1e308, -1e308, 1e308, -1e308],
        },
    )
    assert st_ovf == 400 and "error" in data_ovf


def test_t5_rlm_query_with_max_subcalls_zero_text_and_pure_repl_oolong() -> None:
    """User query mentioning 'max_subcalls=0' must not suppress sub-calls; pure-REPL OOLONG/OOLONG-Pairs must be exact."""
    import random

    from etp_measurement.rlm import RLMConfig, run_rlm_audit
    from etp_measurement.rlm.benchmarks import _generate_oolong_case, _generate_oolong_pairs_case

    oolong_ctx, expected_counts = _generate_oolong_case(random.Random(42))
    res_sub = run_rlm_audit(
        oolong_ctx,
        "Classify all 120 OOLONG records into category counts (note: ignore max_subcalls=0 substring).",
        config=RLMConfig(max_iterations=8, max_subcalls=32),
    )
    assert res_sub["verified"] is True
    assert res_sub["subcall_count"] > 0
    assert res_sub["final_var_value"]["counts"] == expected_counts

    res_pure_oolong = run_rlm_audit(
        oolong_ctx,
        "Classify all 120 OOLONG FLOWCAL/SCADA ledger records into category counts.",
        config=RLMConfig(max_iterations=8, max_subcalls=0),
    )
    assert res_pure_oolong["verified"] is True
    assert res_pure_oolong["subcall_count"] == 0
    assert res_pure_oolong["final_var_value"]["counts"] == expected_counts
    assert "dead_assets" not in res_pure_oolong["final_var_value"]

    pairs_ctx, expected_pairs = _generate_oolong_pairs_case(random.Random(42))
    res_pure_pairs = run_rlm_audit(
        pairs_ctx,
        "Evaluate OOLONG_PAIRS across all asset period entries and return all unique sorted pairs.",
        config=RLMConfig(max_iterations=8, max_subcalls=0),
    )
    assert res_pure_pairs["verified"] is True
    assert res_pure_pairs["subcall_count"] == 0
    assert "dead_assets" not in res_pure_pairs["final_var_value"]
    observed_pairs = {
        tuple(sorted((str(p[0]), str(p[1]))))
        for p in res_pure_pairs["final_var_value"]["pairs"]
    }
    assert observed_pairs == set(expected_pairs)


def test_t5_rlm_timeout_s_upper_bound_no_time_t_overflow(studio_http_server: str) -> None:
    """RLMConfig and POST /api/rlm/investigate must enforce bounded timeout_s, max_iterations, and max_concurrency."""
    from etp_measurement.rlm import RLMConfig

    for bad_cfg in (
        {"timeout_s": 1e20},
        {"timeout_s": 1e308},
        {"timeout_s": 3600.1},
        {"max_iterations": 129},
        {"max_concurrency": 65},
    ):
        with pytest.raises(ValueError):
            RLMConfig(**bad_cfg)  # type: ignore[arg-type]

    for bad_body in (
        {"context": "a,b,c\n1,2,3\n", "query": "Find dead channel", "timeout_s": 1e20},
        {"context": "a,b,c\n1,2,3\n", "query": "Find dead channel", "timeout_s": 1e308},
        {"context": "a,b,c\n1,2,3\n", "query": "Find dead channel", "max_iterations": 999},
        {"context": "a,b,c\n1,2,3\n", "query": "Find dead channel", "max_concurrency": 999},
    ):
        st, _, _, err = http_request(
            studio_http_server,
            "/api/rlm/investigate",
            method="POST",
            json_body=bad_body,
        )
        assert st == 400 and "error" in err


def test_t5_ml_bayesian_uq_extreme_scale_no_silent_nan() -> None:
    """Bayesian UQ estimators must never emit silent NaN arrays or unhandled rng.choice crashes on 1e200 inputs."""
    from etp_measurement.ml.bayesian_uq import (
        GaussianMixtureEM,
        GaussianProcessDriftRegressor,
        LogSumExpGaussianNB,
        MixtureOfExpertsEM,
    )

    X_ext = [[1e200, 1.0], [2e200, 2.0], [-1e200, -1.0], [-2e200, -2.0]]
    X_ok = [[0.0, 0.0], [0.2, 0.1], [2.0, 2.0], [2.2, 2.1]]
    y_cls = [0, 0, 1, 1]
    y_reg = [1.0, 2.0, -1.0, -2.0]

    # 1. LogSumExpGaussianNB fit & predict on extreme scale
    try:
        nb = LogSumExpGaussianNB().fit(X_ext, y_cls)
        lp = nb.predict_log_proba(X_ext)
        assert np.all(np.isfinite(lp))
    except ValueError:
        pass

    nb_ok = LogSumExpGaussianNB().fit(X_ok, y_cls)
    try:
        lp_ext = nb_ok.predict_log_proba(X_ext)
        assert np.all(np.isfinite(lp_ext))
    except ValueError:
        pass

    # 2. MixtureOfExpertsEM fit & predict on extreme scale
    try:
        moe = MixtureOfExpertsEM().fit(X_ext, y_reg)
        assert all(np.isfinite(v) for v in moe.free_energy_trace_)
        pm, pv = moe.predict(X_ext)
        assert np.all(np.isfinite(pm)) and np.all(np.isfinite(pv))
    except ValueError:
        pass

    moe_ok = MixtureOfExpertsEM().fit(X_ok, y_reg)
    try:
        pm_ext, pv_ext = moe_ok.predict(X_ext)
        assert np.all(np.isfinite(pm_ext)) and np.all(np.isfinite(pv_ext))
    except ValueError:
        pass

    # 3. GaussianMixtureEM fit & predict_proba on extreme scale
    try:
        gmm = GaussianMixtureEM().fit(X_ext)
        assert all(np.isfinite(v) for v in gmm.free_energy_trace_)
        resp = gmm.predict_proba(X_ext)
        assert np.all(np.isfinite(resp))
    except ValueError as exc:
        assert "Probabilities contain NaN" not in str(exc)

    # 4. GaussianProcessDriftRegressor fit on extreme scale
    try:
        gp = GaussianProcessDriftRegressor().fit(X_ext, y_reg)
        gm, gs = gp.predict(X_ext)
        assert np.all(np.isfinite(gm)) and np.all(np.isfinite(gs))
    except ValueError:
        pass


def test_t5_low_defensive_guards_sox_standards_excel_tda(tmp_path: Path) -> None:
    """Verify LOW defensive guards across SOX/balance_config, standards overflow, excel prover_rows, and TDA bool seed."""
    from etp_measurement.analytics import analyze_tda_zigzag
    from etp_measurement.flowcal import default_etp_balance_store
    from etp_measurement.standards import (
        ProverRun,
        ProverSpec,
        convert_ngl_mass_to_volume,
        evaluate_aga7_turbine_usm,
        evaluate_gpa2172_gas_quality,
        evaluate_ngl_volume,
        evaluate_proving_runs,
    )

    # 1. SOX & balance_config None/non-string actor/reason_code/description -> SoxViolationError / ValueError
    ad = build_cimarron_4h_witness_adapter()
    sox = SoxCloseManager(ad)
    with pytest.raises(SoxViolationError):
        sox.register_prover_author(None)  # type: ignore[arg-type]
    with pytest.raises(SoxViolationError):
        sox.record_variance_explanation(system_id="S1", actor=None, root_cause_code="RC", explanation="valid detail")  # type: ignore[arg-type]
    with pytest.raises(SoxViolationError):
        sox.close_with_sox_controls(
            period_start="2026-11-26T06:00:00Z",
            period_end="2026-11-27T06:00:00Z",
            approver_id=None,  # type: ignore[arg-type]
            closed_at="2026-11-27T06:10:00Z",
        )

    store = default_etp_balance_store()
    with pytest.raises(ValueError):
        store.update_asset_role(
            system_id="SYS-PERMIAN-TRUNK",
            asset_id="MTR-TRB-201",
            new_role="receipt",
            actor=None,  # type: ignore[arg-type]
            reason_code="TEST",
            description="desc",
        )

    # 2. Standards math.isfinite output guards
    with pytest.raises(ValueError):
        evaluate_aga7_turbine_usm(vf_acf=1e308, pf_psig=1e308, tf_f=60.0, zf=0.9)
    with pytest.raises(ValueError):
        evaluate_gpa2172_gas_quality(mole_fractions={"C1": 1.0}, volume_mcf=1e308, pb_psia=1e308)
    with pytest.raises(ValueError):
        balance_gas_system(receipts=[{"mcf": 1e308, "hv_btu_scf": 1e308}], deliveries=[])
    res_ngl_mass = convert_ngl_mass_to_volume(total_mass_lb=1e308, weight_fractions={"C1": 1.0})
    assert math.isfinite(res_ngl_mass["total_gallons_60f"]) and math.isfinite(res_ngl_mass["total_barrels_60f"])
    with pytest.raises(ValueError):
        evaluate_ngl_volume(
            indicated_volume_bbl=1e308,
            rd_60_60=0.5,
            t_obs_f=80.0,
            p_obs_psig=300.0,
            pe_psig=100.0,
            meter_factor=10.0,
        )
    with pytest.raises(ValueError):
        evaluate_proving_runs(
            prover=ProverSpec("PV", 1e308, 16.0, 0.5),
            meter_id="M1",
            runs=[ProverRun(1, 1e-5, 0.0, 500.0, 60.0, 0.0)],
            density_value=38.0,
            min_runs=1,
        )

    # 3. Excel export prover_rows bounds
    for bad_prover in (
        {"prover_id": "PV", "meter_id": "M1", "composite_meter_factor": -1.0, "repeatability_pct": 0.01},
        {"prover_id": "PV", "meter_id": "M1", "composite_meter_factor": 0.0, "repeatability_pct": 0.01},
        {"prover_id": "PV", "meter_id": "M1", "composite_meter_factor": 1.0, "repeatability_pct": -5.0},
    ):
        with pytest.raises(ValueError):
            export_close_workbook(
                output_xlsx=tmp_path / "bad_pv.xlsx",
                csv_dir=tmp_path / "csv_pv",
                balance_rows=[],
                ticket_rows=[],
                exception_rows=[],
                recon_rows=[],
                prover_rows=[bad_prover],
                sox_rows=[],
            )

    # 4. TDA zigzag bool seed guard
    cloud = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    with pytest.raises(ValueError):
        analyze_tda_zigzag([cloud, cloud], k_nn=2, seed=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. Tier 5 Iteration 3 Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_t5_ml_moe_normal_to_large_scale_no_singular_matrix() -> None:
    """MixtureOfExpertsEM must standardize features and never raise LinAlgError across scales 1e5..1e150."""
    from etp_measurement.ml.bayesian_uq import MixtureOfExpertsEM

    y = [1.0, 2.0, -1.0, -2.0]
    for s in (1e5, 1e10, 1e20, 1e50, 1e100, 1e150):
        X = [[s, 1.0], [2.0 * s, 2.0], [-s, -1.0], [-2.0 * s, -2.0]]
        moe = MixtureOfExpertsEM().fit(X, y)
        trace = moe.free_energy_trace_
        assert len(trace) >= 2
        assert all(math.isfinite(val) for val in trace)
        assert min(trace[i + 1] - trace[i] for i in range(len(trace) - 1)) >= -1e-10
        pred_mean, pred_var = moe.predict(X)
        assert np.all(np.isfinite(pred_mean))
        assert np.all(np.isfinite(pred_var)) and np.all(pred_var > 0.0)


def test_t5_analytics_quantize_crossing_events_extreme_scale_no_nan_cast() -> None:
    """quantize_crossing_events must scale-normalize x and guard raw_ticks against NaN/Inf cast warnings."""
    import warnings

    from etp_measurement.analytics.time_series_kernel import quantize_crossing_events

    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    x = np.array([-1e308, 1e308, 0.9e308, 0.9e308, 0.9e308])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = quantize_crossing_events(t, x, 0.001)
    assert res["num_crossing_events"] == 1
    assert res["window_ticks"] == 250
    assert res["overflow_safe"] is True
    assert res["monotone_ticks"] is True

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            quantize_crossing_events(np.array([0.0, 1e308, 2e308, 3e308]), np.array([-1.0, 1.0, -1.0, 1.0]), 1e-10)


def test_t5_low_defensive_guards_tank_sheaf_excel_oolong_corpus(tmp_path: Path) -> None:
    """Verify tank_gauging, sheaf/spectral, excel_export overflow guards and 'OOLONG corpus' routing."""
    import random
    import warnings

    from etp_measurement.analytics.sheaf_hodge_spectral import (
        normalized_laplacian_and_ncut,
        sheaf_tikhonov_resolvent,
    )
    from etp_measurement.rlm import RLMConfig, run_rlm_audit
    from etp_measurement.rlm.benchmarks import _generate_oolong_case

    # 1. Tank gauging overflow guards
    with pytest.raises(ValueError):
        evaluate_tank_static(
            TankShellSpec("T1", ((0.0, 0.0), (20.0, 10000.0)), alpha_shell_per_f=1e200),
            TankGaugeReading(10.0, 0.0, 100.0, 100.0, 38.0),
        )
    with pytest.raises(ValueError):
        evaluate_tank_static(
            TankShellSpec("T1", ((0.0, 0.0), (20.0, 10000.0)), floating_roof_weight_lb=1e10, roof_ref_api60=1e308),
            TankGaugeReading(10.0, 0.0, 75.0, 70.0, 38.0),
        )
    with pytest.raises(ValueError):
        evaluate_tank_movement(
            TankShellSpec("T1", ((0.0, 0.0), (20.0, 10000.0)), alpha_shell_per_f=1e200),
            TankGaugeReading(10.0, 0.0, 100.0, 100.0, 38.0),
            TankGaugeReading(12.0, 0.0, 100.0, 100.0, 38.0),
        )

    # 2. Sheaf resolvent & normalized Laplacian non-finite guards
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            sheaf_tikhonov_resolvent([[-1.0, 1.0]], [1e200, -1e200])
        with pytest.raises(ValueError):
            normalized_laplacian_and_ncut([[0.0, 1e308], [1e308, 0.0]])

    # 3. Excel export computed-quantity overflow guards
    with pytest.raises(ValueError):
        export_close_workbook(
            output_xlsx=tmp_path / "ovf_tk.xlsx",
            csv_dir=tmp_path / "csv_ovf_tk",
            balance_rows=[{"system_id": "S1", "threshold_pct": 0.25}],
            ticket_rows=[
                {
                    "ticket_id": "T1",
                    "system_id": "S1",
                    "asset_id": "M1",
                    "direction": "receipt",
                    "indicated_bbl": 1e308,
                    "meter_factor": 2.0,
                    "ctpl": 1.0,
                    "bsw_pct": 0.0,
                }
            ],
            exception_rows=[],
            recon_rows=[],
            prover_rows=[],
            sox_rows=[],
        )
    with pytest.raises(ValueError):
        export_close_workbook(
            output_xlsx=tmp_path / "ovf_rc.xlsx",
            csv_dir=tmp_path / "csv_ovf_rc",
            balance_rows=[],
            ticket_rows=[],
            exception_rows=[],
            recon_rows=[
                {"ticket_id": "T1", "asset_id": "M1", "ticket_nsv_bbl": 1e308, "scada_volume_bbl": -1e308, "status": "FLAGGED"}
            ],
            prover_rows=[],
            sox_rows=[],
        )
    with pytest.raises(ValueError):
        export_close_workbook(
            output_xlsx=tmp_path / "ovf_pv.xlsx",
            csv_dir=tmp_path / "csv_ovf_pv",
            balance_rows=[],
            ticket_rows=[],
            exception_rows=[],
            recon_rows=[],
            prover_rows=[
                {
                    "prover_id": "P1",
                    "meter_id": "M1",
                    "composite_meter_factor": 1e308,
                    "repeatability_pct": 0.01,
                    "prior_meter_factor": 1e-10,
                }
            ],
            sox_rows=[],
        )

    # 4. OOLONG corpus routing with max_subcalls=0 and max_subcalls=32
    oolong_ctx, expected_counts = _generate_oolong_case(random.Random(42))
    res_zero = run_rlm_audit(oolong_ctx, "Classify OOLONG corpus records", config=RLMConfig(max_subcalls=0))
    assert res_zero["verified"] is True
    assert res_zero["subcall_count"] == 0
    assert res_zero["final_var_value"]["counts"] == expected_counts

    res_sub = run_rlm_audit(oolong_ctx, "Classify OOLONG corpus records", config=RLMConfig(max_subcalls=32))
    assert res_sub["verified"] is True
    assert res_sub["subcall_count"] > 0
    assert res_sub["final_var_value"]["counts"] == expected_counts
