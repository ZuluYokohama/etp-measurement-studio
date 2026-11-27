"""Local zero-CDN HTTP server and JSON API for the ETP Measurement Training Studio."""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from etp_measurement.corpus.synthesizer import build_corpus_bundle, synthesize_corpus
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
_MAX_JSON_BODY_BYTES = 10_485_760


def _req_finite(val: Any, name: str) -> float:
    """Validate a finite numeric payload field (rejecting None, bool, NaN, and inf)."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fval


class StudioAppState:
    """Thread-safe container holding balance store, competency ledger, and artifact outputs."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self.artifacts_dir = Path(artifacts_dir or (Path(__file__).resolve().parents[3] / "artifacts"))
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.balance_store = default_etp_balance_store()
        self.ledger = CompetencyLedger(self.artifacts_dir / "competency_ledger.json")

    @property
    def lock(self) -> threading.RLock:
        """Return the re-entrant lock protecting shared studio state and artifact writes."""
        return self._lock

    def ensure_corpus_preview(self) -> dict[str, Any]:
        """Return corpus manifest and 5 sample training episodes without mutating disk on GET."""
        with self._lock:
            cdir = self.artifacts_dir / "corpus"
            mpath = cdir / "corpus_manifest.json"
            tpath = cdir / "etp_measurement_train.jsonl"
            if mpath.is_file() and tpath.is_file():
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                train_lines = tpath.read_text(encoding="utf-8").splitlines()[:5]
                return {
                    "manifest": manifest,
                    "sample_episodes": [json.loads(line) for line in train_lines],
                }
            train_eps, _eval_eps, manifest = build_corpus_bundle()
            return {
                "manifest": manifest,
                "sample_episodes": train_eps[:5],
            }

    def synthesize_corpus_to_disk(self) -> dict[str, Any]:
        """Synthesize and persist the Track B train/eval corpus and manifest to `artifacts/corpus/`."""
        with self._lock:
            cdir = self.artifacts_dir / "corpus"
            synthesize_corpus(cdir)
            return self.ensure_corpus_preview()

    def generate_default_workbook(self) -> Path:
        """Generate the 6-sheet Excel close workbook and evaluated CSVs under `artifacts_dir`."""
        with self._lock:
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
            target_base_T=_req_finite(payload.get("base_temp_f", 60.0), "base_temp_f"),
            target_base_T_unit="F",
            target_base_P=0.0,
            target_base_P_unit="psig",
            rounding_mode="unrounded_addendum2",
        )
        ev = api11_1.evaluate_api11_1(
            t_obs=_req_finite(payload["temp_f"], "temp_f"),
            t_obs_unit="F",
            p_obs=_req_finite(payload.get("pressure_psig", 0.0), "pressure_psig"),
            p_obs_unit="psig",
            density_value=_req_finite(payload["density"], "density"),
            density_mode=str(payload.get("density_mode", "api_60")),
            commodity_group=str(payload.get("commodity_group", "crude_oil")),
            manifest=man,
        )
        iv = _req_finite(payload.get("indicated_bbl", 1000.0), "indicated_bbl")
        mf = _req_finite(payload.get("meter_factor", 1.0), "meter_factor")
        bsw = _req_finite(payload.get("bsw_pct", 0.0), "bsw_pct")
        gsv = iv * mf * ev["CTPL"]
        nsv = gsv * (1.0 - bsw / 100.0)
        return {**ev, "gsv_bbl": round(gsv, 4), "nsv_bbl": round(nsv, 4)}
    if kind == "proving":
        prover = ProverSpec(
            "PV-LAB",
            _req_finite(payload["bpv_bbl"], "bpv_bbl"),
            _req_finite(payload.get("diameter_in", 16.0), "diameter_in"),
            _req_finite(payload.get("wall_in", 0.5), "wall_in"),
        )
        raw_ivs = payload["run_ivs"]
        if not isinstance(raw_ivs, list) or not raw_ivs:
            raise ValueError("run_ivs must be a non-empty list")
        p_t = _req_finite(payload["prover_temp_f"], "prover_temp_f")
        p_p = _req_finite(payload["prover_p_psig"], "prover_p_psig")
        m_t = _req_finite(payload["meter_temp_f"], "meter_temp_f")
        m_p = _req_finite(payload["meter_p_psig"], "meter_p_psig")
        runs = [ProverRun(i, _req_finite(iv, f"run_ivs[{i - 1}]"), p_t, p_p, m_t, m_p) for i, iv in enumerate(raw_ivs, 1)]
        prior_raw = payload.get("prior_mf")
        prior_mf = None if prior_raw is None else _req_finite(prior_raw, "prior_mf")
        return evaluate_proving_runs(
            prover=prover,
            meter_id="MTR-LAB",
            runs=runs,
            density_value=_req_finite(payload["api60"], "api60"),
            prior_meter_factor=prior_mf,
        ).to_dict()
    if kind == "tank_gauging":
        insulated_raw = payload.get("insulated", False)
        if not isinstance(insulated_raw, bool):
            raise ValueError("insulated must be a boolean")
        spec = TankShellSpec(
            "TNK-LAB",
            ((0.0, 0.0), (20.0, 10000.0), (40.0, 20000.0)),
            insulated=insulated_raw,
            floating_roof_weight_lb=_req_finite(payload.get("roof_weight_lb", 0.0), "roof_weight_lb"),
        )
        liq_t = _req_finite(payload["liquid_temp_f"], "liquid_temp_f")
        amb_raw = payload.get("ambient_temp_f")
        amb_t = None if amb_raw is None else _req_finite(amb_raw, "ambient_temp_f")
        rd = TankGaugeReading(
            _req_finite(payload["innage_ft"], "innage_ft"),
            _req_finite(payload.get("free_water_ft", 0.0), "free_water_ft"),
            liq_t,
            amb_t,
            _req_finite(payload["api60"], "api60"),
            _req_finite(payload.get("bsw_pct", 0.0), "bsw_pct"),
        )
        return evaluate_tank_static(spec, rd).to_dict()
    if kind == "ngl_11_2":
        return evaluate_ngl_volume(
            indicated_volume_bbl=_req_finite(payload["indicated_bbl"], "indicated_bbl"),
            rd_60_60=_req_finite(payload["rd_60_60"], "rd_60_60"),
            t_obs_f=_req_finite(payload["temp_f"], "temp_f"),
            p_obs_psig=_req_finite(payload["pressure_psig"], "pressure_psig"),
            pe_psig=_req_finite(payload["pe_psig"], "pe_psig"),
            meter_factor=_req_finite(payload.get("meter_factor", 1.0), "meter_factor"),
        )
    if kind == "gas_aga":
        pf_psia = _req_finite(payload["pf_psia"], "pf_psia")
        tf_f = _req_finite(payload["temp_f"], "temp_f")
        orif = evaluate_aga3_orifice(
            hw_in_h2o=_req_finite(payload["hw_in_h2o"], "hw_in_h2o"),
            pf_psia=pf_psia,
            tf_f=tf_f,
            c_prime=_req_finite(payload.get("c_prime", 120.0), "c_prime"),
        )
        mole_fracs = payload.get("mole_fractions") or {"C1": 0.92, "C2": 0.05, "C3": 0.01, "N2": 0.01, "CO2": 0.01}
        qual = evaluate_gpa2172_gas_quality(
            mole_fractions=mole_fracs,
            volume_mcf=orif["period_volume_mcf"],
            water_basis=str(payload.get("water_basis", "dry")),
            pb_psia=_req_finite(payload.get("pb_psia", 14.73), "pb_psia"),
            zb=_req_finite(payload.get("zb", 1.0), "zb"),
        )
        turb = evaluate_aga7_turbine_usm(
            vf_acf=_req_finite(payload.get("vf_acf", 40000.0), "vf_acf"),
            pf_psig=pf_psia - 14.73,
            tf_f=tf_f,
            zf=_req_finite(payload.get("zf", 0.91), "zf"),
        )
        return {"orifice": orif, "turbine": turb, "quality": qual}
    raise ValueError(f"unsupported standard {kind!r}")


def make_handler(state: StudioAppState):
    """Create a thread-safe HTTP request handler bound to `state`."""

    class Handler(BaseHTTPRequestHandler):
        """HTTP request handler serving static studio HTML and strict JSON API endpoints."""

        def log_message(self, format: str, *args: Any) -> None:
            """Suppress default stderr HTTP access logging during automated runs."""
            del format, args

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError(f"invalid Content-Length header: {raw_len!r}") from exc
            if length < 0 or length > _MAX_JSON_BODY_BYTES:
                raise ValueError(f"Content-Length {length} out of allowed bounds [0, {_MAX_JSON_BODY_BYTES}]")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be a JSON object")
            return parsed

        def do_GET(self) -> None:
            """Serve static HTML UI and read-only JSON status, scenario, balance, and corpus routes."""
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
                with state.lock:
                    self._send_json(state.balance_store.to_dict())
                return
            if path == "/api/scorecard":
                with state.lock:
                    self._send_json(state.ledger.summary())
                return
            if path == "/api/corpus/preview":
                self._send_json(state.ensure_corpus_preview())
                return
            self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            """Handle grading, standards calculation, balance edits, corpus synthesis, and Excel export."""
            parsed_url = urlparse(self.path)
            path = parsed_url.path
            try:
                body = self._read_json()
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "scenarios" and parts[3] == "grade":
                    cid = parts[2]
                    known_ids = {s["case_id"] for s in list_scenarios()}
                    if cid not in known_ids:
                        self._send_json({"error": f"unknown scenario {cid!r}"}, status=404)
                        return
                    res = grade_submission(cid, body)
                    with state.lock:
                        state.ledger.record(res, actor=str(body.get("operator_id", "candidate")))
                        scorecard = state.ledger.summary()
                    self._send_json({"grade": res, "scorecard": scorecard})
                    return
                if path == "/api/standards/calculate":
                    self._send_json(_calculate_standard(body))
                    return
                if path == "/api/balance/config":
                    with state.lock:
                        rev = state.balance_store.update_asset_role(
                            system_id=str(body["system_id"]),
                            asset_id=str(body["asset_id"]),
                            new_role=str(body["new_role"]),
                            actor=str(body["actor"]),
                            reason_code=str(body["reason_code"]),
                            description=str(body.get("description", "Web config edit")),
                        )
                        store_dict = state.balance_store.to_dict()
                    self._send_json({"revision": vars(rev), "store": store_dict})
                    return
                if path == "/api/corpus/synthesize":
                    self._send_json(state.synthesize_corpus_to_disk())
                    return
                if path == "/api/export/xlsx":
                    with state.lock:
                        xlsx = state.generate_default_workbook()
                        xlsx_bytes = xlsx.read_bytes()
                    if parse_qs(parsed_url.query).get("mode") == ["path"]:
                        self._send_json({"xlsx_path": str(xlsx), "bytes": len(xlsx_bytes)})
                    else:
                        ctype = mimetypes.guess_type(xlsx.name)[0] or "application/octet-stream"
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Disposition", f'attachment; filename="{xlsx.name}"')
                        self.send_header("Content-Length", str(len(xlsx_bytes)))
                        self.end_headers()
                        self.wfile.write(xlsx_bytes)
                    return
                self._send_json({"error": "not found"}, status=404)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 8780, artifacts_dir: Path | None = None) -> tuple[ThreadingHTTPServer, StudioAppState]:
    """Instantiate a `ThreadingHTTPServer` and `StudioAppState` without starting the serve loop."""
    state = StudioAppState(artifacts_dir=artifacts_dir)
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    return srv, state


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to start and serve the local ETP Measurement Training Studio UI."""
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
