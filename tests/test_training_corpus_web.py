"""Tests for Phase 3/4/5: 12 ETP drills, CompetencyLedger, Track B corpus, HTTP UI, and oversight."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from etp_measurement.corpus import synthesize_corpus
from etp_measurement.oversight import audit_standards_ast_and_anticheat
from etp_measurement.training import CompetencyLedger, build_scenario, grade_submission, list_scenarios, reference_solution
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
