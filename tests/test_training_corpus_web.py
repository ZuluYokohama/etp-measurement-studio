"""Tests for Phase 3/4/5: 12 ETP drills, CompetencyLedger, Track B corpus, HTTP UI, and oversight."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from etp_measurement.corpus import synthesize_corpus, synthesize_multimodal_corpus
from etp_measurement.oversight import _is_allowed_module, audit_standards_ast_and_anticheat
from etp_measurement.training import (
    CompetencyLedger,
    LedgerTamperError,
    build_scenario,
    grade_submission,
    list_scenarios,
    reference_solution,
)
from etp_measurement.web import create_server


def test_all_12_etp_scenarios_pass_gold_and_reject_bad_submissions(tmp_path):
    scenarios = list_scenarios()
    assert len(scenarios) == 12
    ledger = CompetencyLedger(tmp_path / "ledger.json")

    for item in scenarios:
        cid = item["case_id"]
        prob = build_scenario(cid)
        assert "gold_rationale" not in prob
        ref = reference_solution(cid)

        gold = {
            "root_cause": " ".join(ref["expected"]["root_cause_keywords"]),
            "quantitative_value": ref["expected"]["expected_value"],
            "corrective_action": " ".join(ref["expected"]["action_keywords"]),
            "operator_id": "analyst-a",
            "approver_id": "supervisor-b",
            "reason_code": "ETP_VERIFIED_FIX",
            "justification": ref["gold_rationale"],
            "stakeholder_brief": " ".join(ref["expected"]["brief_keywords"]),
        }
        res = grade_submission(cid, gold)
        assert res["passed"] is True, f"{cid} failed gold grading: {res}"
        ledger.record(res, actor="analyst-a")

    summary = ledger.summary()
    assert summary["chain_valid"] is True
    assert summary["cases_passed"] == 12
    assert summary["readiness_pct"] == 100.0

    # Adversarial check on ETP-01: silently defaulting missing RTD to 60 F must fail
    bad01 = grade_submission(
        "ETP-01",
        {
            "root_cause": "default to 60 f missing temperature",
            "quantitative_value": 0.0,
            "corrective_action": "none",
            "operator_id": "analyst-a",
            "reason_code": "",
            "justification": "short",
            "stakeholder_brief": "",
        },
    )
    assert bad01["passed"] is False
    assert bad01["total_score"] <= 40.0


def test_track_b_corpus_synthesis(tmp_path):
    rep = synthesize_corpus(tmp_path / "corpus")
    assert rep["all_verified"] is True
    assert rep["total_episodes"] == 60
    assert rep["train_count"] == 48
    assert rep["eval_count"] == 12
    train_lines = (tmp_path / "corpus" / "etp_measurement_train.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 48
    first = json.loads(train_lines[0])
    assert first["verified"] is True


def test_standards_ast_and_anticheat():
    rep = audit_standards_ast_and_anticheat()
    assert rep["passed"] is True
    assert rep["module_count"] >= 5
    assert rep["import_violations"] == []


def test_web_studio_http_smoke(tmp_path):
    srv, _ = create_server(host="127.0.0.1", port=0, artifacts_dir=tmp_path)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "ETP Sr. Analyst" in html
        assert "<script src=" not in html

        health = json.loads(urllib.request.urlopen(f"{base}/api/health").read().decode("utf-8"))
        assert health["parity"]["passed"] is True

        req = urllib.request.Request(
            f"{base}/api/standards/calculate",
            data=json.dumps({"standard": "ngl_11_2", "indicated_bbl": 1000.0, "rd_60_60": 0.5072, "temp_f": 78.4, "pressure_psig": 420.0, "pe_psig": 165.0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        calc = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert calc["standard"] == "API-MPMS-11.2.2+11.2.4-TP27"

        req_xl = urllib.request.Request(f"{base}/api/export/xlsx?mode=path", data=b"{}", method="POST")
        xl = json.loads(urllib.request.urlopen(req_xl).read().decode("utf-8"))
        assert Path(xl["xlsx_path"]).is_file()

        prev = json.loads(urllib.request.urlopen(f"{base}/api/corpus/preview").read().decode("utf-8"))
        assert prev["manifest"]["total_episodes"] == 60
    finally:
        srv.shutdown()
        srv.server_close()


def test_etp07_100_percent_harmonic_and_etp11_clean_prompt():
    s07 = build_scenario("ETP-07")
    assert s07["telemetry"]["harmonic_cohomology_share_pct"] == 100.0
    s11 = build_scenario("ETP-11")
    assert "shifts by -4.85" not in s11["prompt"]
    assert "or +4.85" not in s11["prompt"]


def test_grader_nan_negation_prompt_echo_and_ledger_tamper(tmp_path):
    ref01 = reference_solution("ETP-01")
    res_nan = grade_submission(
        "ETP-01",
        {
            "root_cause": "missing temperature rtd null",
            "quantitative_value": float("nan"),
            "corrective_action": "estimate backup withhold",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Confirmed with SCADA backup RTD",
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_nan["passed"] is False
    assert res_nan["submitted_value"] is None
    assert res_nan["quant_delta"] is None
    json.dumps(res_nan, allow_nan=False)

    # Negated keywords + short-token collision ("pe" inside "temperature") + prompt echo
    res_neg = grade_submission(
        "ETP-08",
        {
            "root_cause": "not vapor pressure, no ngl, without compressibility, temperature only",
            "quantitative_value": reference_solution("ETP-08")["expected"]["expected_value"],
            "corrective_action": "avoid 11.2, skip equilibrium, without recompute",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Negated keyword stuffing test",
            "stakeholder_brief": "NGL-IN-101 165 vapor pressure",
        },
    )
    assert res_neg["breakdown"]["root_cause"] == 0.0
    assert res_neg["breakdown"]["corrective_action"] == 0.0
    assert res_neg["passed"] is False

    res_echo = grade_submission(
        "ETP-01",
        {
            "root_cause": ref01["prompt"],
            "quantitative_value": ref01["expected"]["expected_value"],
            "corrective_action": "estimate backup withhold",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Prompt echo test case",
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_echo["prompt_echo_detected"] is True
    assert res_echo["breakdown"]["root_cause"] == 0.0
    assert res_echo["passed"] is False

    # C-01: Prompt-echo superset bypass (prompt + suffix in root_cause or corrective_action)
    res_echo_superset = grade_submission(
        "ETP-01",
        {
            "root_cause": ref01["prompt"] + " Therefore withhold ticket and estimate.",
            "quantitative_value": ref01["expected"]["expected_value"],
            "corrective_action": "apply estimate overlay using backup gauge",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Prompt echo superset test",
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_echo_superset["prompt_echo_detected"] is True
    assert res_echo_superset["breakdown"]["root_cause"] == 0.0
    assert res_echo_superset["passed"] is False

    res_echo_act_superset = grade_submission(
        "ETP-01",
        {
            "root_cause": "missing temperature rtd null",
            "quantitative_value": ref01["expected"]["expected_value"],
            "corrective_action": ref01["prompt"] + " Apply backup overlay and withhold.",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Prompt echo action superset test",
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_echo_act_superset["prompt_echo_detected"] is True
    assert res_echo_act_superset["breakdown"]["corrective_action"] == 0.0
    assert res_echo_act_superset["passed"] is False

    # C-02: Negation-aware forbidden_hits allows ETP-01 gold_rationale ("never default to 60 F")
    # and "do not default to 60" while catching affirmative "default to 60 F"
    res_gold_neg = grade_submission(
        "ETP-01",
        {
            "root_cause": ref01["gold_rationale"],
            "quantitative_value": ref01["expected"]["expected_value"],
            "corrective_action": "apply backup estimate overlay and withhold",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": ref01["gold_rationale"],
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_gold_neg["forbidden_hits"] == []
    assert res_gold_neg["prompt_echo_detected"] is False

    res_do_not = grade_submission(
        "ETP-01",
        {
            "root_cause": "missing temperature rtd null; do not default to 60",
            "quantitative_value": ref01["expected"]["expected_value"],
            "corrective_action": "apply backup estimate overlay and withhold",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Verified SCADA backup",
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_do_not["forbidden_hits"] == []
    assert res_do_not["passed"] is True

    res_affirm_bad = grade_submission(
        "ETP-01",
        {
            "root_cause": "no missing temperature",
            "quantitative_value": ref01["expected"]["expected_value"],
            "corrective_action": "default to 60 F and apply backup estimate overlay",
            "operator_id": "analyst-a",
            "reason_code": "ETP_FIX",
            "justification": "Affirmative forbidden check",
            "stakeholder_brief": "MTR-COR-101 84.5 withheld",
        },
    )
    assert res_affirm_bad["forbidden_hits"] == ["default to 60"]
    assert res_affirm_bad["passed"] is False

    ledger_path = tmp_path / "ledger.json"
    ledger = CompetencyLedger(ledger_path)
    gold = {
        "root_cause": " ".join(ref01["expected"]["root_cause_keywords"]),
        "quantitative_value": ref01["expected"]["expected_value"],
        "corrective_action": " ".join(ref01["expected"]["action_keywords"]),
        "operator_id": "analyst-a",
        "reason_code": "ETP_FIX",
        "justification": ref01["gold_rationale"],
        "stakeholder_brief": " ".join(ref01["expected"]["brief_keywords"]),
    }
    ledger.record(grade_submission("ETP-01", gold), actor="analyst-a")
    tampered = json.loads(ledger_path.read_text(encoding="utf-8"))
    tampered["entries"][0]["total_score"] = 99.0
    ledger_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(LedgerTamperError):
        CompetencyLedger(ledger_path)


def test_corpus_grouped_split_zero_leakage(tmp_path):
    rep = synthesize_corpus(tmp_path / "corpus")
    assert rep["split_strategy"] == "grouped_stratified_zero_leakage_v1"
    train_eps = [json.loads(line) for line in (tmp_path / "corpus" / "etp_measurement_train.jsonl").read_text(encoding="utf-8").splitlines()]
    eval_eps = [json.loads(line) for line in (tmp_path / "corpus" / "etp_measurement_eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(train_eps) == 48
    assert len(eval_eps) == 12
    train_cases = {ep["case_id"] for ep in train_eps if "case_id" in ep}
    eval_cases = {ep["case_id"] for ep in eval_eps if "case_id" in ep}
    assert train_cases.isdisjoint(eval_cases)
    eval_stds = {ep["standard"] for ep in eval_eps if "standard" in ep}
    assert eval_stds == {"API-MPMS-11.1", "API-MPMS-12.2", "API-MPMS-3+12.1", "API-MPMS-11.2.2+11.2.4", "AGA-3+7+GPA-2172"}


def test_web_server_concurrency_strict_json_404_and_corpus_get_vs_post(tmp_path):
    srv, _ = create_server(host="127.0.0.1", port=0, artifacts_dir=tmp_path)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # GET /api/corpus/preview does not mutate disk
        prev = json.loads(urllib.request.urlopen(f"{base}/api/corpus/preview").read().decode("utf-8"))
        assert prev["manifest"]["total_episodes"] == 60
        assert not (tmp_path / "corpus" / "corpus_manifest.json").exists()

        # POST /api/corpus/synthesize writes disk
        req_syn = urllib.request.Request(f"{base}/api/corpus/synthesize", data=b"{}", method="POST")
        syn = json.loads(urllib.request.urlopen(req_syn).read().decode("utf-8"))
        assert syn["manifest"]["eval_count"] == 12
        assert (tmp_path / "corpus" / "corpus_manifest.json").is_file()

        # Unknown scenario grade -> 404
        req_404 = urllib.request.Request(
            f"{base}/api/scenarios/ETP-99/grade",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(req_404)
        assert exc_404.value.code == 404

        # Non-dict JSON body & NaN -> 400
        for bad_body in (b"[]", b'{"standard": "ngl_11_2", "indicated_bbl": NaN}'):
            req_400 = urllib.request.Request(
                f"{base}/api/standards/calculate",
                data=bad_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_400:
                urllib.request.urlopen(req_400)
            assert exc_400.value.code == 400

        # parse_qs handles ?foo=1&mode=path
        req_xl = urllib.request.Request(f"{base}/api/export/xlsx?foo=1&mode=path", data=b"{}", method="POST")
        xl = json.loads(urllib.request.urlopen(req_xl).read().decode("utf-8"))
        assert Path(xl["xlsx_path"]).is_file()

        # Proving standard & gas overrides
        req_prov = urllib.request.Request(
            f"{base}/api/standards/calculate",
            data=json.dumps(
                {
                    "standard": "proving",
                    "bpv_bbl": 12.5,
                    "run_ivs": [12.4095, 12.4110, 12.4088, 12.4102, 12.4090],
                    "prover_temp_f": 82.0,
                    "prover_p_psig": 48.0,
                    "meter_temp_f": 82.2,
                    "meter_p_psig": 48.0,
                    "api60": 38.0,
                    "prior_mf": 1.0004,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        prov_out = json.loads(urllib.request.urlopen(req_prov).read().decode("utf-8"))
        assert prov_out["accepted"] is True

        # C-03: Uninsulated tank_gauging without ambient_temp_f -> 400; insulated=True -> 200; non-bool insulated -> 400
        for bad_tank in (
            {"standard": "tank_gauging", "liquid_temp_f": 78.0, "api60": 36.5, "innage_ft": 12.0},
            {"standard": "tank_gauging", "insulated": False, "liquid_temp_f": 78.0, "api60": 36.5, "innage_ft": 12.0},
            {"standard": "tank_gauging", "insulated": "yes", "liquid_temp_f": 78.0, "ambient_temp_f": 68.0, "api60": 36.5, "innage_ft": 12.0},
        ):
            req_bad_tank = urllib.request.Request(
                f"{base}/api/standards/calculate",
                data=json.dumps(bad_tank).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_tank:
                urllib.request.urlopen(req_bad_tank)
            assert exc_tank.value.code == 400

        req_ins_tank = urllib.request.Request(
            f"{base}/api/standards/calculate",
            data=json.dumps(
                {
                    "standard": "tank_gauging",
                    "insulated": True,
                    "liquid_temp_f": 78.0,
                    "api60": 36.5,
                    "innage_ft": 12.0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ins_out = json.loads(urllib.request.urlopen(req_ins_tank).read().decode("utf-8"))
        assert ins_out["shell_temp_f"] == 78.0

        # 8-thread concurrent ledger + balance store writes
        errors: list[Exception] = []
        ref01 = reference_solution("ETP-01")
        grade_body = json.dumps(
            {
                "root_cause": " ".join(ref01["expected"]["root_cause_keywords"]),
                "quantitative_value": ref01["expected"]["expected_value"],
                "corrective_action": " ".join(ref01["expected"]["action_keywords"]),
                "operator_id": "thread-op",
                "reason_code": "CONC_TEST",
                "justification": ref01["gold_rationale"],
                "stakeholder_brief": " ".join(ref01["expected"]["brief_keywords"]),
            }
        ).encode("utf-8")

        def worker(idx: int) -> None:
            try:
                r1 = urllib.request.Request(
                    f"{base}/api/scenarios/ETP-01/grade",
                    data=grade_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                out = json.loads(urllib.request.urlopen(r1).read().decode("utf-8"))
                assert out["scorecard"]["chain_valid"] is True
                r2 = urllib.request.Request(
                    f"{base}/api/balance/config",
                    data=json.dumps(
                        {
                            "system_id": "SYS-PERMIAN-TRUNK",
                            "asset_id": "MTR-TRB-201",
                            "new_role": "delivery" if idx % 2 == 0 else "receipt",
                            "actor": f"worker-{idx}",
                            "reason_code": "THREAD_TEST",
                            "description": "Concurrent lock verification",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                urllib.request.urlopen(r2).read()
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert errors == []
        scorecard = json.loads(urllib.request.urlopen(f"{base}/api/scorecard").read().decode("utf-8"))
        assert scorecard["attempt_count"] == 8
        assert scorecard["chain_valid"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_studio_html_has_proving_ui_error_handling_and_zero_cdn():
    html_path = Path(__file__).resolve().parents[1] / "src" / "etp_measurement" / "web" / "static" / "studio.html"
    html = html_path.read_text(encoding="utf-8")
    assert "<script src=" not in html
    assert '<option value="proving">' in html
    assert "fetchJson" in html
    assert "!r.ok" in html
    assert "Number.isFinite" in html
    assert "tankRoofWeight" in html
    assert "stdExtraWrap" in html
    assert "BS&W Override / Unused" not in html
    assert "/api/corpus/synthesize" in html


def test_cli_portable_drill_no_record_and_oversight_ast_relative_guard(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "etp_measurement.cli",
            "drill",
            "ETP-01",
            "--grade-reference",
            "--artifacts-dir",
            str(tmp_path),
            "--no-record",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)
    assert out["passed"] is True
    assert not (tmp_path / "competency_ledger.json").exists()
    assert _is_allowed_module("etp_measurement.standards.ngl_11_2", {"etp_measurement"}) is True
    assert _is_allowed_module("etp_measurement.analytics.dimensional", {"etp_measurement"}) is False


def test_cli_r2_r3_r4_subcommands_and_error_paths(tmp_path):
    # Zero-arg execution for analytics, train-ml, and rlm-probe
    anl = subprocess.run(
        [sys.executable, "-m", "etp_measurement.cli", "analytics"],
        capture_output=True,
        text=True,
        check=True,
    )
    anl_json = json.loads(anl.stdout)
    assert anl_json["mode"] == "all"
    assert anl_json["tau_star"] >= 1
    assert anl_json["cayley_spectral_norm"] <= 1.0 + 1e-9
    assert "hvg_ks_stat" in anl_json
    assert anl_json["sheaf_hodge"]["energy_identity_err"] < 1e-12
    assert len(anl_json["tda_zigzag"]["betti_0"]) == 2

    anl_sheaf = subprocess.run(
        [sys.executable, "-m", "etp_measurement.cli", "analytics", "--mode", "sheaf"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(anl_sheaf.stdout)["mode"] == "sheaf"

    ml_proc = subprocess.run(
        [sys.executable, "-m", "etp_measurement.cli", "train-ml", "--n-samples", "240", "--with-uq"],
        capture_output=True,
        text=True,
        check=True,
    )
    ml_json = json.loads(ml_proc.stdout)
    assert ml_json["leakage_verified"] is True
    assert ml_json["roc_auc"] >= 0.70
    assert "bayesian_uq" in ml_json

    rlm_proc = subprocess.run(
        [sys.executable, "-m", "etp_measurement.cli", "rlm-probe"],
        capture_output=True,
        text=True,
        check=True,
    )
    rlm_json = json.loads(rlm_proc.stdout)
    assert rlm_json["verified"] is True

    rlm_bench = subprocess.run(
        [sys.executable, "-m", "etp_measurement.cli", "rlm-probe", "--benchmarks"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(rlm_bench.stdout)["all_passed"] is True

    # Invalid arguments exit non-zero cleanly
    for bad_argv in (
        ["analytics", "--samples", "2"],
        ["analytics", "--bad-flag"],
        ["train-ml", "--imbalance-ratio", "2.0"],
        ["rlm-probe", "--context-file", str(tmp_path / "missing.log")],
    ):
        bad_proc = subprocess.run(
            [sys.executable, "-m", "etp_measurement.cli", *bad_argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad_proc.returncode != 0


def test_web_r2_r3_r4_endpoints_and_strict_json_validation(tmp_path):
    srv, _ = create_server(host="127.0.0.1", port=0, artifacts_dir=tmp_path)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        ts = [float(i) * 60.0 for i in range(64)]
        vals = [1000.0 + 10.0 * math.sin(0.5 * i) for i in range(64)]

        # 1. Analytics endpoints (kernel, sheaf, tda)
        req_k = urllib.request.Request(
            f"{base}/api/analytics/kernel",
            data=json.dumps({"timestamps": ts, "values": vals, "unit_symbol": "BBL"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        k_out = json.loads(urllib.request.urlopen(req_k).read().decode("utf-8"))
        assert k_out["tau_star"] >= 1
        assert "hvg_ks_stat" in k_out

        req_s = urllib.request.Request(
            f"{base}/api/analytics/kernel",
            data=json.dumps(
                {
                    "mode": "sheaf",
                    "incidence_b0": [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]],
                    "incidence_b1": [[1.0, 1.0, -1.0]],
                    "edge_flows": [1170.0, 1167.2217, -2.7783],
                    "node_signals": [1170.0, 0.0, -1170.0],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        s_out = json.loads(urllib.request.urlopen(req_s).read().decode("utf-8"))
        assert s_out["energy_identity_err"] < 1e-12

        cloud0 = [[math.cos(i * 0.5), math.sin(i * 0.5)] for i in range(10)]
        cloud1 = [[p[0] * 1.1, p[1] * 1.1] for p in cloud0]
        req_t = urllib.request.Request(
            f"{base}/api/analytics/kernel",
            data=json.dumps({"mode": "tda", "point_clouds": [cloud0, cloud1], "k_nn": 3}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_out = json.loads(urllib.request.urlopen(req_t).read().decode("utf-8"))
        assert len(t_out["betti_0"]) == 2

        # 2. ML train-eval with include_uq
        req_ml = urllib.request.Request(
            f"{base}/api/ml/train-eval",
            data=json.dumps({"seed": 42, "n_samples": 240, "imbalance_ratio": 0.15, "include_uq": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ml_out = json.loads(urllib.request.urlopen(req_ml).read().decode("utf-8"))
        assert ml_out["leakage_verified"] is True
        assert ml_out["roc_auc"] >= 0.70
        assert "bayesian_uq" in ml_out

        # 2b. ML train-eval with custom X/y and query_points
        req_ml_custom = urllib.request.Request(
            f"{base}/api/ml/train-eval",
            data=json.dumps(
                {
                    "seed": 42,
                    "n_samples": 240,
                    "imbalance_ratio": 0.15,
                    "include_uq": True,
                    "X": [[1.0, 2.0], [1.2, 1.8], [-1.0, -2.0], [-1.2, -1.8]],
                    "y": [1, 1, 0, 0],
                    "query_points": [[0.0, 0.0], [1.1, 1.9]],
                    "reject_cost_ratio": 0.25,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        ml_custom_out = json.loads(urllib.request.urlopen(req_ml_custom).read().decode("utf-8"))
        assert len(ml_custom_out["bayesian_uq"]["gp_mean"]) == 2
        assert ml_custom_out["bayesian_uq"]["reject_details"]["threshold"] == pytest.approx(0.75)

        # 2c. ML train-eval with low imbalance_ratio (0.02, 0.04) and include_uq=True/False
        def _reject_non_finite_const(constant: str) -> None:
            raise ValueError(f"Non-finite constant {constant!r}")

        req_ml_low_no_uq = urllib.request.Request(
            f"{base}/api/ml/train-eval",
            data=json.dumps({"seed": 42, "n_samples": 600, "imbalance_ratio": 0.02, "include_uq": False}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ml_low_no_uq) as resp_no_uq:
            assert resp_no_uq.status == 200
            ml_low_no_uq = json.loads(resp_no_uq.read().decode("utf-8"), parse_constant=_reject_non_finite_const)
        assert "bayesian_uq" not in ml_low_no_uq
        json.dumps(ml_low_no_uq, allow_nan=False)

        req_ml_low_02 = urllib.request.Request(
            f"{base}/api/ml/train-eval",
            data=json.dumps({"seed": 42, "n_samples": 600, "imbalance_ratio": 0.02, "include_uq": True}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ml_low_02) as resp_02:
            assert resp_02.status == 200
            ml_low_02 = json.loads(resp_02.read().decode("utf-8"), parse_constant=_reject_non_finite_const)
        assert "bayesian_uq" in ml_low_02
        assert ml_low_02["leakage_verified"] is True
        assert ml_low_02["roc_auc"] == pytest.approx(ml_low_no_uq["roc_auc"])
        assert ml_low_02["macro_f1"] == pytest.approx(ml_low_no_uq["macro_f1"])
        json.dumps(ml_low_02, allow_nan=False)

        req_ml_low_04 = urllib.request.Request(
            f"{base}/api/ml/train-eval",
            data=json.dumps({"seed": 42, "n_samples": 600, "imbalance_ratio": 0.04, "include_uq": True}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_ml_low_04) as resp_04:
            assert resp_04.status == 200
            ml_low_04 = json.loads(resp_04.read().decode("utf-8"), parse_constant=_reject_non_finite_const)
        assert "bayesian_uq" in ml_low_04
        assert ml_low_04["leakage_verified"] is True
        json.dumps(ml_low_04, allow_nan=False)

        # 3. RLM investigate
        scada_log = "\n".join(
            [
                "scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note",
                "00001,MTR-101,2026-11-27T08:00:00Z,500.0,74.0,48.0,OK",
                "00002,MTR-909,2026-11-27T08:01:00Z,-999.25,NULL,55.0,DEAD_CHANNEL_NEEDLE",
            ]
        )
        req_rlm = urllib.request.Request(
            f"{base}/api/rlm/investigate",
            data=json.dumps({"context": scada_log, "query": "Find asset with -999.25 and DEAD_CHANNEL_NEEDLE"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        rlm_out = json.loads(urllib.request.urlopen(req_rlm).read().decode("utf-8"))
        assert rlm_out["verified"] is True

        # 4. 400 boundaries: NaN/Infinity rejected at _read_json, invalid params, missing context/query
        for route, raw_payload in (
            ("/api/analytics/kernel", b'{"timestamps": [0.0, 1.0, 2.0, 3.0], "values": [1.0, NaN, 2.0, 3.0]}'),
            ("/api/analytics/kernel", b'{"timestamps": [0.0, 1.0, 2.0, 3.0], "values": [1.0, Infinity, 2.0, 3.0]}'),
            ("/api/analytics/kernel", b'{"mode": "kernel"}'),
            ("/api/ml/train-eval", b'{"seed": true, "n_samples": 200}'),
            ("/api/ml/train-eval", b'{"imbalance_ratio": 2.0}'),
            ("/api/ml/train-eval", b'{"include_uq": true, "X": [[1.0, 2.0], [1.5, 2.5], [-1.0, -2.0], [-1.5, -2.5]]}'),
            ("/api/ml/train-eval", b'{"include_uq": true, "y": [0, 1, 0, 1]}'),
            ("/api/ml/train-eval", b'{"include_uq": true, "query_points": [[1.0, 2.0]]}'),
            ("/api/ml/train-eval", b'{"include_uq": true, "X": [[1.0, 2.0], [3.0]], "y": [0, 1]}'),
            (
                "/api/ml/train-eval",
                b'{"include_uq": true, "X": [[1.0, 2.0], [1.5, 2.5], [-1.0, -2.0], [-1.5, -2.5]], "y": [0, 0, 0, 0]}',
            ),
            ("/api/rlm/investigate", b'{"query": "missing context"}'),
            ("/api/rlm/investigate", b'{"context": "log", "query": "   "}'),
        ):
            req_bad = urllib.request.Request(
                f"{base}{route}",
                data=raw_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_bad:
                urllib.request.urlopen(req_bad)
            assert exc_bad.value.code == 400
            err_body = json.loads(exc_bad.value.read().decode("utf-8"))
            assert "error" in err_body
    finally:
        srv.shutdown()
        srv.server_close()


def test_studio_html_integrates_r2_r3_r4_zero_cdn_and_size_budget():
    html_path = Path(__file__).resolve().parents[1] / "src" / "etp_measurement" / "web" / "static" / "studio.html"
    raw = html_path.read_bytes()
    html = raw.decode("utf-8")
    assert len(raw) < 300 * 1024
    assert re.search(r"<script\b[^>]*\bsrc\s*=", html, re.I) is None
    for marker in (
        "/api/analytics/kernel",
        "/api/ml/train-eval",
        "/api/rlm/investigate",
        'id="analytics"',
        'id="ml"',
        'id="rlm"',
    ):
        assert marker in html


def test_multimodal_corpus_synthesis_opt_in_and_zero_leakage(tmp_path):
    base_rep = synthesize_corpus(tmp_path / "base")
    assert base_rep["total_episodes"] == 60
    assert base_rep["train_count"] == 48
    assert base_rep["eval_count"] == 12

    mm_rep = synthesize_multimodal_corpus(tmp_path / "multimodal", seed=42)
    assert mm_rep["all_verified"] is True
    assert mm_rep["multimodal_count"] == 10
    assert mm_rep["total_episodes"] == 70
    train_eps = [
        json.loads(line)
        for line in (tmp_path / "multimodal" / "etp_multimodal_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    eval_eps = [
        json.loads(line)
        for line in (tmp_path / "multimodal" / "etp_multimodal_eval.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    train_groups = {ep["split_group"] for ep in train_eps}
    eval_groups = {ep["split_group"] for ep in eval_eps}
    assert train_groups.isdisjoint(eval_groups)
    cats = {ep["category"] for ep in train_eps + eval_eps}
    assert {
        "multimodal_kernel_analytics",
        "multimodal_sheaf_hodge_gnn",
        "multimodal_tda_zigzag",
        "multimodal_predictive_maintenance",
        "multimodal_bayesian_uq",
        "multimodal_rlm_audit",
        "multimodal_rlm_benchmarks",
    }.issubset(cats)
