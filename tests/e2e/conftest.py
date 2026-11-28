"""Shared opaque-box E2E test fixtures and helpers for ETP Measurement Studio.

Strictly avoids importing R2-R4 modules (`analytics`, `ml`, `rlm`) at module
top level so `pytest --collect-only tests/e2e` exits 0 while M2-M5 are in flight,
and never uses conditional test skipping so missing contracts fail loudly in M6.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from etp_measurement.training import reference_solution
from etp_measurement.web import create_server

STUDIO_ROOT = Path(__file__).resolve().parents[2]
CLI_BIN = STUDIO_ROOT / ".venv" / "bin" / "etp-studio"
VENV_PYTHON = STUDIO_ROOT / ".venv" / "bin" / "python"
V150_ROOT = Path(os.environ.get("ETP_V150_ROOT", str(Path.home() / "HaDukeNN_LLM-v1.5.0-liquid-measurement-scene")))
V150_FREEZE_SHA256 = "e2021bd18cbc9e7893e9219df0266a1fbe81cf7a3ffe0d0233580ea188c56274"
V150_CANONICAL_ANCHOR = "307711a4d841c2c8fa0bbd954d15b2a585012608528c9f53b9ea08ad717bd7c4"
OVERSIGHT_REPORT_PATH = Path(
    os.environ.get("ETP_OVERSIGHT_REPORT_PATH", str(Path.home() / "liquid-oversight-v150" / "oversight_report.json"))
)
MISSION_LAB_ROOT = Path(os.environ.get("ETP_MISSION_LAB_ROOT", str(Path.home() / "mission-lab")))
MISSION_LAB_CHECK = MISSION_LAB_ROOT / "tools" / "check_repository.py"
HOST_VENV_PYTHON = Path(os.environ.get("ETP_HOST_VENV_PYTHON", str(Path.home() / ".venv" / "bin" / "python")))


def _reject_non_finite_constant(const: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {const!r}")


def assert_all_finite(obj: Any, path: str = "root") -> None:
    """Recursively verify that all numeric values inside JSON-like objects are finite."""
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for key, val in obj.items():
            assert_all_finite(val, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, val in enumerate(obj):
            assert_all_finite(val, f"{path}[{idx}]")


def strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while strictly rejecting NaN, Infinity, and -Infinity tokens."""
    parsed = json.loads(raw_text, parse_constant=_reject_non_finite_constant)
    assert_all_finite(parsed)
    return parsed


def http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    json_body: Any = None,
    raw_body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes, Any]:
    """Send an HTTP request and enforce strict finite JSON parsing on JSON responses."""
    req_headers = dict(headers or {})
    data = raw_body
    if data is None and json_body is not None:
        data = json.dumps(json_body, allow_nan=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=req_headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(resp.status)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            payload_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
        payload_bytes = exc.read()

    parsed_json: Any = None
    ctype = resp_headers.get("content-type", "")
    if "application/json" in ctype and payload_bytes:
        parsed_json = strict_json_loads(payload_bytes.decode("utf-8"))
    return status, resp_headers, payload_bytes, parsed_json


def run_cli(args: list[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    """Execute the `etp-studio` CLI binary in a clean subprocess rooted at `STUDIO_ROOT`."""
    return subprocess.run(
        [str(CLI_BIN), *args],
        cwd=STUDIO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def make_telemetry_series(
    n: int = 256,
    *,
    freq: float = 0.08,
    drift: float = 0.0,
    quadratic: float = 0.0,
    noise_amp: float = 0.04,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """Generate deterministic monotonic timestamps and synthetic telemetry signals."""
    rng = random.Random(seed)
    timestamps = [float(i) * 60.0 for i in range(n)]
    values = [
        1000.0
        + 12.0 * math.sin(2.0 * math.pi * freq * i)
        + drift * i
        + quadratic * (i * i)
        + rng.uniform(-noise_amp, noise_amp)
        for i in range(n)
    ]
    return timestamps, values


def make_triangle_network() -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    """Return a 3-node, 3-edge oriented triangle network satisfying B1 @ B0 == 0."""
    b0 = [
        [-1.0, 1.0, 0.0],
        [0.0, -1.0, 1.0],
        [-1.0, 0.0, 1.0],
    ]
    b1 = [[1.0, 1.0, -1.0]]
    curl_flows = [38.0, 38.0, -38.0]
    node_signals = [100.0, 99.5, 99.0]
    return b0, b1, curl_flows, node_signals


def make_scada_audit_log(
    n_lines: int = 1200,
    *,
    dead_asset: str = "MTR-909",
    stuck_asset: str = "PT-404",
) -> str:
    """Build a multi-day synthetic SCADA + SOX audit log with embedded anomalies."""
    lines = ["scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note"]
    needle_idx = n_lines // 2
    stuck_start = max(10, n_lines // 3)
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"{i:05d},{dead_asset},2026-11-27T12:00:00Z,-999.25,NULL,55.0,DEAD_CHANNEL_NEEDLE"
            )
        elif stuck_start <= i < stuck_start + 5:
            lines.append(
                f"{i:05d},{stuck_asset},2026-11-27T08:{i % 60:02d}:00Z,510.2,{75.0 + (i % 4) * 0.3:.1f},42.0,STUCK_PRESSURE_SCAN"
            )
        else:
            aid = f"MTR-{(i % 5) + 101}"
            vol = 500.0 + (i % 17) * 1.5
            temp = 74.0 + (i % 9) * 0.4
            press = 48.0 + (i % 7) * 0.8
            lines.append(
                f"{i:05d},{aid},2026-11-27T{(i // 60) % 24:02d}:{i % 60:02d}:00Z,{vol:.2f},{temp:.2f},{press:.2f},OK"
            )
    return "\n".join(lines) + "\n"


def make_gold_submission(case_id: str) -> dict[str, Any]:
    """Construct a compliant Sr. Analyst submission from `reference_solution(case_id)`."""
    ref = reference_solution(case_id)
    exp = ref["expected"]
    return {
        "root_cause": " ".join(exp["root_cause_keywords"]),
        "quantitative_value": exp["expected_value"],
        "corrective_action": " ".join(exp["action_keywords"]),
        "operator_id": "analyst-a",
        "approver_id": "supervisor-b",
        "reason_code": "ETP_VERIFIED_FIX",
        "justification": ref["gold_rationale"],
        "stakeholder_brief": " ".join(exp["brief_keywords"]),
    }


@pytest.fixture
def tmp_artifacts_dir(tmp_path: Path) -> Path:
    """Provide an isolated per-test artifacts directory under pytest `tmp_path`."""
    art = tmp_path / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    return art


@pytest.fixture
def studio_http_server(tmp_artifacts_dir: Path):
    """Start an ephemeral ThreadingHTTPServer bound to 127.0.0.1:0 with clean teardown."""
    srv, _ = create_server(host="127.0.0.1", port=0, artifacts_dir=tmp_artifacts_dir)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)
