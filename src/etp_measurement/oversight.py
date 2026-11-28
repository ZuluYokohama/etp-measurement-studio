"""AST, mission-lab sealed DAG, and jovin-harness oversight runner for etp-measurement-studio."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from etp_measurement.standards.oracle_bridge import ensure_v150_on_path

STUDIO_ROOT = Path(__file__).resolve().parents[2]
MISSION_LAB_ROOT = Path(os.environ.get("ETP_MISSION_LAB_ROOT", str(Path.home() / "mission-lab")))
JOVIN_HARNESS_BIN = Path(
    os.environ.get("ETP_JOVIN_HARNESS_BIN", str(Path.home() / "jovin-harness" / ".venv" / "bin" / "jovin-harness"))
)
HOST_VENV_PYTHON = Path(os.environ.get("ETP_HOST_VENV_PYTHON", str(Path.home() / ".venv" / "bin" / "python")))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_allowed_module(module_name: str, allowed_roots: set[str]) -> bool:
    root = module_name.split(".")[0]
    if root not in allowed_roots:
        return False
    if root == "etp_measurement":
        return module_name == "etp_measurement" or module_name.startswith("etp_measurement.standards")
    return True


def audit_standards_ast_and_anticheat() -> dict[str, Any]:
    """Verify pure Python stdlib AST rules and `sheaf_verify.anticheat` across `standards/*.py`."""
    ensure_v150_on_path()
    from sheaf_verify.anticheat import audit_kernel_source

    std_dir = STUDIO_ROOT / "src" / "etp_measurement" / "standards"
    allowed = set(sys.stdlib_module_names) | {"etp_measurement", "sheaf_verify", "hadukenn_core"}
    violations: list[dict[str, Any]] = []
    anticheat_results: dict[str, Any] = {}
    digests: dict[str, str] = {}

    for py_file in sorted(std_dir.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        digests[py_file.name] = _sha256_bytes(src.encode("utf-8"))
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if not _is_allowed_module(alias.name, allowed):
                        violations.append({"file": py_file.name, "line": node.lineno, "import": alias.name})
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    violations.append(
                        {"file": py_file.name, "line": node.lineno, "import": f"{'.' * node.level}{node.module or ''}"}
                    )
                elif node.module and not _is_allowed_module(node.module, allowed):
                    violations.append({"file": py_file.name, "line": node.lineno, "import": node.module})

        rep = audit_kernel_source(src, require_triton_or_custom=False, forbid_nn_fallback=True)
        anticheat_results[py_file.name] = {"ok": rep.ok, "violations": list(rep.violations)}

    ok = len(violations) == 0 and all(v["ok"] for v in anticheat_results.values())
    return {
        "passed": ok,
        "module_count": len(digests),
        "import_violations": violations,
        "anticheat": anticheat_results,
        "source_sha256": digests,
    }


def run_mission_lab_studio_audit(artifact_paths: list[Path]) -> dict[str, Any]:
    """Execute HMAC-SHA256 sealed `mission_lab_v0_1` DAG audit over up to 8 studio artifacts."""
    if not 1 <= len(artifact_paths) <= 8:
        raise ValueError("mission_lab_v0_1 requires 1..8 input files")
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    evidence_base = MISSION_LAB_ROOT / "research" / "mission_lab_v0_1" / "evidence"
    stage_dir = evidence_base / f"etp_studio_{ts}"
    suffix = 1
    while stage_dir.exists():
        suffix += 1
        stage_dir = evidence_base / f"etp_studio_{ts}_{suffix}"
    inputs_dir = stage_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=False)

    staged_inputs = []
    for idx, src in enumerate(artifact_paths, 1):
        src = Path(src)
        dest = inputs_dir / f"{idx:02d}_{src.name}"
        shutil.copy2(src, dest)
        raw = dest.read_bytes()
        staged_inputs.append(
            {
                "id": f"art_{idx:02d}",
                "path": f"inputs/{dest.name}",
                "sha256": _sha256_bytes(raw),
                "size_bytes": len(raw),
            }
        )

    mission_spec = {
        "schema_version": 1,
        "mission_id": "etp-studio-oversight",
        "requirements": [
            {
                "id": "studio-artifact-integrity",
                "text": "Audit ETP Measurement Studio standards, corpus manifest, and Excel artifacts.",
                "acceptance_criteria": [
                    "Exact SHA-256 and byte count across primary and sequential reference readers",
                    "HMAC-SHA256 sealed execution manifest and offline replay agreement",
                ],
                "evidence_refs": [],
            }
        ],
        "inputs": staged_inputs,
        "unresolved": [],
    }
    resources_spec = {
        "schema_version": 1,
        "workers": 2,
        "read_buffer_bytes": 4 * 1024 * 1024,
        "timeout_seconds": 60,
        "estimate_origin": "injected_fixture",
    }

    mission_file = stage_dir / "mission.json"
    resources_file = stage_dir / "resources.json"
    seal_key_file = stage_dir / "local_dev_seal.key"
    mission_file.write_text(json.dumps(mission_spec, indent=2) + "\n", encoding="utf-8")
    resources_file.write_text(json.dumps(resources_spec, indent=2) + "\n", encoding="utf-8")
    seal_key_file.write_text(os.urandom(32).hex() + "\n", encoding="utf-8")
    seal_key_file.chmod(0o600)

    env = dict(os.environ)
    env.pop("MISSION_LAB_SEAL_KEY", None)
    env["PYTHONPATH"] = str(MISSION_LAB_ROOT)
    env["MISSION_LAB_SEAL_KEY_FILE"] = str(seal_key_file)

    def _ml(*args: str) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [str(HOST_VENV_PYTHON), "-B", "-m", "research.mission_lab_v0_1", *args],
                cwd=MISSION_LAB_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"mission_lab {' '.join(args)} timed out after 120s") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"mission_lab {' '.join(args)} failed: {proc.stderr.strip()}")
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"mission_lab {' '.join(args)} returned invalid JSON: {proc.stdout[:200]!r}") from exc

    val_out = _ml("validate", "--mission", str(mission_file))
    plan_out = _ml("plan", "--mission", str(mission_file), "--resources", str(resources_file), "--out", str(stage_dir / "plan"))
    run_out = _ml("run", "--plan", str(Path(plan_out["output"]) / "plan.json"), "--out", str(stage_dir / "run"))
    replay_out = _ml("replay", "--run", str(run_out["output"]))
    accepted = bool(run_out.get("accepted"))
    replay_verified = (
        bool(replay_out.get("accepted"))
        and bool(replay_out.get("integrity_verified"))
        and replay_out.get("signature_status") == "verified"
    )
    return {
        "passed": accepted and replay_verified,
        "stage_dir": str(stage_dir),
        "mission_identity": val_out.get("mission_identity"),
        "accepted": accepted,
        "replay_verified": replay_verified,
        "signature_status": replay_out.get("signature_status"),
        "seal_key_id": replay_out.get("seal_key_id"),
    }


def check_jovin_harness_status() -> dict[str, Any]:
    """Query `jovin-harness doctor` cleanly without bypassing container isolation."""
    if not JOVIN_HARNESS_BIN.is_file():
        return {"ready": False, "status": "missing_binary"}
    try:
        proc = subprocess.run(
            [str(JOVIN_HARNESS_BIN), "doctor"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ready": False,
            "status": "doctor_timeout",
            "doctor_returncode": None,
            "doctor": {"error": "timeout"},
        }
    raw_out = proc.stdout.strip()
    if raw_out:
        try:
            report = json.loads(raw_out)
        except json.JSONDecodeError:
            report = {"raw_stdout": raw_out, "raw_error": proc.stderr.strip()}
    else:
        report = {"raw_error": proc.stderr.strip()}
    ready = bool(report.get("ready"))
    return {
        "ready": ready,
        "status": "ready" if ready else "staged_awaiting_docker_group",
        "doctor_returncode": proc.returncode,
        "doctor": report,
    }


def run_studio_oversight(extra_artifacts: list[Path] | None = None) -> dict[str, Any]:
    """Run AST audit, sealed mission-lab audit, and jovin-harness readiness check."""
    ast_rep = audit_standards_ast_and_anticheat()
    std_dir = STUDIO_ROOT / "src" / "etp_measurement" / "standards"
    all_targets: list[Path] = sorted(p for p in std_dir.glob("*.py") if p.is_file())
    seen = {p.resolve() for p in all_targets}
    for p in (extra_artifacts or []):
        candidate = Path(p)
        if candidate.is_file() and candidate.resolve() not in seen:
            seen.add(candidate.resolve())
            all_targets.append(candidate)

    chunks = [all_targets[i : i + 8] for i in range(0, len(all_targets), 8)]
    batch_reps = [run_mission_lab_studio_audit(chunk) for chunk in chunks]
    first = batch_reps[0]
    ml_rep = {
        **first,
        "passed": all(bool(r["passed"]) for r in batch_reps),
        "accepted": all(bool(r["accepted"]) for r in batch_reps),
        "replay_verified": all(bool(r["replay_verified"]) for r in batch_reps),
        "audited_file_count": len(all_targets),
        "batches": batch_reps,
    }
    jh_rep = check_jovin_harness_status()
    return {
        "schema": "etp-measurement.oversight.v1",
        "passed": bool(ast_rep["passed"]) and bool(ml_rep["passed"]),
        "ast": ast_rep,
        "mission_lab": ml_rep,
        "jovin_harness": jh_rep,
    }
