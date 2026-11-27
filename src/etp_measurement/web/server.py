"""Local zero-CDN HTTP server and JSON API for the ETP Measurement Training Studio."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from etp_measurement.corpus.synthesizer import synthesize_corpus
from etp_measurement.flowcal.balance_config import default_etp_balance_store
from etp_measurement.flowcal.excel_export import export_close_workbook
from etp_measurement.standards.gas_aga import (
    evaluate_aga3_orifice,
    evaluate_aga7_turbine_usm,
    evaluate_gpa2172_gas_quality,
)
from etp_measurement.standards.ngl_11_2 import evaluate_ngl_volume
from etp_measurement.standards.oracle_bridge import (
    api11_1,
    verify_holdfast_cimarron_parity,
)
from etp_measurement.standards.proving import ProverRun, ProverSpec, evaluate_proving_runs
from etp_measurement.standards.tank_gauging import TankGaugeReading, TankShellSpec, evaluate_tank_static
from etp_measurement.training.grader import CompetencyLedger, grade_submission
from etp_measurement.training.scenarios import build_scenario, list_scenarios

STATIC_HTML = Path(__file__).resolve().parent / "static" / "studio.html"


class StudioAppState:
    """Thread-safe container holding balance store, competency ledger, and artifact outputs."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self.artifacts_dir = Path(artifacts_dir or (Path(__file__).resolve().parents[3] / "artifacts"))
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.balance_store = default_etp_balance_store()
        self.ledger = CompetencyLedger(self.artifacts_dir / "competency_ledger.json")

    def ensure_corpus_preview(self) -> dict[str, Any]:
        cdir = self.artifacts_dir / "corpus"
        mpath = cdir / "corpus_manifest.json"
        if not mpath.is_file():
            synthesize_corpus(cdir)
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        train_lines = (cdir / "etp_measurement_train.jsonl").read_text(encoding="utf-8").splitlines()[:5]
        return {
            "manifest": manifest,
            "sample_episodes": [json.loads(line) for line in train_lines],
        }

    def generate_default_workbook(self) -> Path:
        xlsx_path = self.artifacts_dir / "etp_measurement_close.xlsx"
        csv_dir = self.artifacts_dir / "csv"
        balance_rows = [
            {"system_id": grp.system_id, "threshold_pct": grp.tolerance_pct}
            for grp in self.balance_store.groups.values()
        ]
        ticket_rows = [
            {"ticket_id": "TK-COR-101", "system_id": "SYS-PERMIAN-TRUNK", "asset_id": "MTR-COR-101", "direction": "receipt", "indicated_bbl": 1850.0, "meter_factor": 0.9994, "ctpl": 0.9862, "bsw_pct": 0.35, "status": "estimated", "reason_code": "RTD_BACKUP_SCADA"},
            {"ticket_id": "TK-PD-102", "system_id": "SYS-PERMIAN-TRUNK", "asset_id": "MTR-PD-102", "direction": "receipt", "indicated_bbl": 620.0, "meter_factor": 1.0072, "ctpl": 0.9885, "bsw_pct": 0.25, "status": "edited", "reason_code": "PROVING_CH12_2"},
            {"ticket_id": "TK-TRB-201", "system_id": "SYS-PERMIAN-TRUNK", "asset_id": "MTR-TRB-201", "direction": "delivery", "indicated_bbl": 2445.0, "meter_factor": 1.0011, "ctpl": 0.9871, "bsw_pct": 0.30, "status": "original", "reason_code": ""},
            {"ticket_id": "TK-NGL-IN", "system_id": "SYS-MONT-BELVIEU-NGL", "asset_id": "NGL-IN-101", "direction": "receipt", "indicated_bbl": 10000.0, "meter_factor": 1.0012, "ctpl": 0.9795, "bsw_pct": 0.0, "status": "original", "reason_code": ""},
            {"ticket_id": "TK-NGL-OUT", "system_id": "SYS-MONT-BELVIEU-NGL", "asset_id": "NGL-OUT-201", "direction": "delivery", "indicated_bbl": 9992.0, "meter_factor": 1.0005, "ctpl": 0.9801, "bsw_pct": 0.0, "status": "original", "reason_code": ""},
            {"ticket_id": "TK-JET-301", "system_id": "SYS-REFINED-LOOP", "asset_id": "MTR-COR-301", "direction": "receipt", "indicated_bbl": 5000.0, "meter_factor": 1.0000, "ctpl": 0.9835, "bsw_pct": 0.0, "status": "original", "reason_code": ""},
            {"ticket_id": "TK-JET-302", "system_id": "SYS-REFINED-LOOP", "asset_id": "MTR-UL-302", "direction": "delivery", "indicated_bbl": 4994.0, "meter_factor": 1.0002, "ctpl": 0.9838, "bsw_pct": 0.0, "status": "original", "reason_code": ""},
        ]
        export_close_workbook(
            output_xlsx=xlsx_path,
            csv_dir=csv_dir,
            balance_rows=balance_rows,
            ticket_rows=ticket_rows,
            exception_rows=[
                {"exception_id": "EX-01", "asset_id": "MTR-COR-101", "rule": "TEMP_NULL_WITHHOLD", "severity": "HIGH", "diagnostic_tag": "NULL!=60F", "message": "RTD temperature missing; EstimateOverlay applied from SCADA backup", "status": "RESOLVED"},
            ],
            recon_rows=[
                {"ticket_id": "TK-COR-101", "asset_id": "MTR-COR-101", "ticket_nsv_bbl": 1817.0, "scada_volume_bbl": 1816.2, "status": "RECONCILED", "quarantine_flags": []},
            ],
            prover_rows=[
                {"prover_id": "PV-WEST-01", "meter_id": "MTR-PD-102", "composite_meter_factor": 1.0072, "repeatability_pct": 0.0177, "prior_meter_factor": 1.0004, "shift_alert": True, "accepted": True},
            ],
            sox_rows=[
                {"close_id": "close-2026-11-27-r1", "merkle_root_sha256": "demo-rfc9162-root", "prior_merkle_root_sha256": "", "approver_id": "supervisor-b", "segregation_of_duties_verified": True, "notes": "SOX-M01..M04 verified"},
            ],
        )
        return xlsx_path


def _calculate_standard(payload: dict[str, Any]) -> dict[str, Any]:
    kind = str(payload.get("standard", "")).strip().lower()
    if kind == "api11_1":
        man = api11_1.AdapterManifest.create(
            manifest_id="ui-api11-1",
            name="Interactive Lab",
            target_base_T=float(payload.get("base_temp_f", 60.0)),
            target_base_T_unit="F",
            target_base_P=0.0,
            target_base_P_unit="psig",
            rounding_mode="unrounded_addendum2",
        )
        ev = api11_1.evaluate_api11_1(
            t_obs=float(payload["temp_f"]),
            t_obs_unit="F",
            p_obs=float(payload.get("pressure_psig", 0.0)),
            p_obs_unit="psig",
            density_value=float(payload["density"]),
            density_mode=str(payload.get("density_mode", "api_60")),
            commodity_group=str(payload.get("commodity_group", "crude_oil")),
            manifest=man,
        )
        iv = float(payload.get("indicated_bbl", 1000.0))
        mf = float(payload.get("meter_factor", 1.0))
        bsw = float(payload.get("bsw_pct", 0.0))
        gsv = iv * mf * ev["CTPL"]
        nsv = gsv * (1.0 - bsw / 100.0)
        return {**ev, "gsv_bbl": round(gsv, 4), "nsv_bbl": round(nsv, 4)}
    if kind == "proving":
        prover = ProverSpec("PV-LAB", float(payload["bpv_bbl"]), float(payload.get("diameter_in", 16.0)), float(payload.get("wall_in", 0.5)))
        runs = [ProverRun(i, float(iv), float(payload["prover_temp_f"]), float(payload["prover_p_psig"]), float(payload["meter_temp_f"]), float(payload["meter_p_psig"])) for i, iv in enumerate(payload["run_ivs"], 1)]
        return evaluate_proving_runs(prover=prover, meter_id="MTR-LAB", runs=runs, density_value=float(payload["api60"]), prior_meter_factor=payload.get("prior_mf")).to_dict()
    if kind == "tank_gauging":
        spec = TankShellSpec("TNK-LAB", ((0.0, 0.0), (20.0, 10000.0), (40.0, 20000.0)), floating_roof_weight_lb=float(payload.get("roof_weight_lb", 0.0)))
        rd = TankGaugeReading(float(payload["innage_ft"]), float(payload.get("free_water_ft", 0.0)), float(payload["liquid_temp_f"]), float(payload.get("ambient_temp_f", payload["liquid_temp_f"])), float(payload["api60"]), float(payload.get("bsw_pct", 0.0)))
        return evaluate_tank_static(spec, rd).to_dict()
    if kind == "ngl_11_2":
        return evaluate_ngl_volume(
            indicated_volume_bbl=float(payload["indicated_bbl"]),
            rd_60_60=float(payload["rd_60_60"]),
            t_obs_f=float(payload["temp_f"]),
            p_obs_psig=float(payload["pressure_psig"]),
            pe_psig=float(payload["pe_psig"]),
            meter_factor=float(payload.get("meter_factor", 1.0)),
        )
    if kind == "gas_aga":
        orif = evaluate_aga3_orifice(hw_in_h2o=float(payload["hw_in_h2o"]), pf_psia=float(payload["pf_psia"]), tf_f=float(payload["temp_f"]), c_prime=float(payload.get("c_prime", 120.0)))
        qual = evaluate_gpa2172_gas_quality(mole_fractions={"C1": 0.92, "C2": 0.05, "C3": 0.01, "N2": 0.01, "CO2": 0.01}, volume_mcf=orif["period_volume_mcf"])
        turb = evaluate_aga7_turbine_usm(vf_acf=float(payload.get("vf_acf", 40000.0)), pf_psig=float(payload["pf_psia"]) - 14.73, tf_f=float(payload["temp_f"]), zf=0.91)
        return {"orifice": orif, "turbine": turb, "quality": qual}
    raise ValueError(f"unsupported standard {kind!r}")


def make_handler(state: StudioAppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/studio.html":
                html = STATIC_HTML.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/health":
                self._send_json({"ok": True, "parity": verify_holdfast_cimarron_parity()})
                return
            if path == "/api/scenarios":
                self._send_json({"scenarios": list_scenarios()})
                return
            if path.startswith("/api/scenarios/"):
                cid = path.split("/")[-1]
                try:
                    self._send_json(build_scenario(cid))
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=404)
                return
            if path == "/api/balance/config":
                self._send_json(state.balance_store.to_dict())
                return
            if path == "/api/scorecard":
                self._send_json(state.ledger.summary())
                return
            if path == "/api/corpus/preview":
                self._send_json(state.ensure_corpus_preview())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path.startswith("/api/scenarios/") and path.endswith("/grade"):
                    cid = path.split("/")[-2]
                    res = grade_submission(cid, body)
                    state.ledger.record(res, actor=str(body.get("operator_id", "candidate")))
                    self._send_json({"grade": res, "scorecard": state.ledger.summary()})
                    return
                if path == "/api/standards/calculate":
                    self._send_json(_calculate_standard(body))
                    return
                if path == "/api/balance/config":
                    rev = state.balance_store.update_asset_role(
                        system_id=body["system_id"],
                        asset_id=body["asset_id"],
                        new_role=body["new_role"],
                        actor=body["actor"],
                        reason_code=body["reason_code"],
                        description=body.get("description", "Web config edit"),
                    )
                    self._send_json({"revision": vars(rev), "store": state.balance_store.to_dict()})
                    return
                if path == "/api/export/xlsx":
                    xlsx = state.generate_default_workbook()
                    if urlparse(self.path).query == "mode=path":
                        self._send_json({"xlsx_path": str(xlsx), "bytes": xlsx.stat().st_size})
                    else:
                        data = xlsx.read_bytes()
                        ctype = mimetypes.guess_type(xlsx.name)[0] or "application/octet-stream"
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Disposition", f'attachment; filename="{xlsx.name}"')
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    return
                self._send_json({"error": "not found"}, status=404)
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 8780, artifacts_dir: Path | None = None) -> tuple[ThreadingHTTPServer, StudioAppState]:
    state = StudioAppState(artifacts_dir=artifacts_dir)
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    return srv, state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ETP Measurement Training Studio Web Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args(argv)
    srv, _ = create_server(host=args.host, port=args.port)
    print(f"ETP Measurement Studio serving on http://{args.host}:{srv.server_address[1]}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
