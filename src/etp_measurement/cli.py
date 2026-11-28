"""Unified CLI entry point (`etp-studio`) for Energy Transfer Sr. Analyst (20150) Workbench."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

from etp_measurement.corpus.synthesizer import synthesize_corpus
from etp_measurement.oversight import run_studio_oversight
from etp_measurement.standards.oracle_bridge import verify_holdfast_cimarron_parity
from etp_measurement.training.grader import CompetencyLedger, grade_submission
from etp_measurement.training.scenarios import build_scenario, list_scenarios, reference_solution
from etp_measurement.web.server import StudioAppState
from etp_measurement.web.server import main as serve_main

DEFAULT_ARTIFACTS = Path(
    os.environ.get("ETP_STUDIO_ARTIFACTS_DIR") or (Path(__file__).resolve().parents[2] / "artifacts")
)


def _build_default_scada_log(n_lines: int = 240, seed: int = 42) -> str:
    """Build a deterministic synthetic SCADA + SOX audit log for offline RLM probing."""
    rng = random.Random(seed)
    lines = ["scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note"]
    needle_idx = n_lines // 2
    stuck_start = max(10, n_lines // 3)
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"{i:05d},MTR-909,2026-11-27T12:00:00Z,-999.25,NULL,55.0,DEAD_CHANNEL_NEEDLE"
            )
        elif stuck_start <= i < stuck_start + 5:
            lines.append(
                f"{i:05d},PT-404,2026-11-27T08:{i % 60:02d}:00Z,510.2,{75.0 + (i % 4) * 0.3:.1f},42.0,STUCK_PRESSURE_SCAN"
            )
        else:
            aid = f"MTR-{(i % 5) + 101}"
            vol = 500.0 + (i % 17) * 1.5 + rng.uniform(-0.2, 0.2)
            temp = 74.0 + (i % 9) * 0.4
            press = 48.0 + (i % 7) * 0.8
            lines.append(
                f"{i:05d},{aid},2026-11-27T{(i // 60) % 24:02d}:{i % 60:02d}:00Z,{vol:.2f},{temp:.2f},{press:.2f},OK"
            )
    return "\n".join(lines) + "\n"


def _run_analytics_cmd(mode: str, unit: str, samples: int, seed: int) -> dict[str, Any]:
    """Execute R2 kernel, sheaf-Hodge-GNN, and zigzag TDA analytics on deterministic inputs."""
    if samples < 4:
        raise ValueError(f"--samples must be >= 4 (got {samples})")

    from etp_measurement.analytics import (
        analyze_network_sheaf_hodge,
        analyze_tda_zigzag,
        analyze_telemetry_kernel,
    )

    rng = random.Random(seed)
    timestamps = [float(i) * 60.0 for i in range(samples)]
    values = [
        1000.0 + 12.0 * math.sin(2.0 * math.pi * 0.08 * i) + 0.02 * i + rng.uniform(-0.04, 0.04)
        for i in range(samples)
    ]

    b0 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    b1 = [[1.0, 1.0, -1.0]]
    edge_flows = [1170.0, 1167.2217, -2.7783]
    node_signals = [1170.0, 0.0, -1170.0]

    n_pts = max(8, min(24, samples))
    cloud_0 = [[values[i % len(values)], values[(i + 1) % len(values)]] for i in range(n_pts)]
    cloud_1 = [
        [2.0 * math.cos(2.0 * math.pi * i / n_pts), 2.0 * math.sin(2.0 * math.pi * i / n_pts)]
        for i in range(n_pts)
    ]

    if mode == "kernel":
        kres = analyze_telemetry_kernel(timestamps, values, unit_symbol=unit)
        return {**kres, "mode": "kernel", "kernel": kres}
    if mode == "sheaf":
        sres = analyze_network_sheaf_hodge(b0, edge_flows, node_signals, incidence_b1=b1)
        return {**sres, "mode": "sheaf", "sheaf_hodge": sres}
    if mode == "tda":
        tres = analyze_tda_zigzag([cloud_0, cloud_1], k_nn=3, seed=seed)
        return {**tres, "mode": "tda", "tda_zigzag": tres}

    kres = analyze_telemetry_kernel(timestamps, values, unit_symbol=unit)
    sres = analyze_network_sheaf_hodge(b0, edge_flows, node_signals, incidence_b1=b1)
    tres = analyze_tda_zigzag([cloud_0, cloud_1], k_nn=3, seed=seed)
    return {
        **kres,
        "mode": "all",
        "kernel": kres,
        "sheaf_hodge": sres,
        "tda_zigzag": tres,
    }


def _run_train_ml_cmd(seed: int, n_samples: int, imbalance_ratio: float, with_uq: bool) -> dict[str, Any]:
    """Execute R3 predictive maintenance / L&G training and optional Bayesian UQ diagnostics."""
    from etp_measurement.ml import (
        generate_etp_maintenance_dataset,
        run_bayesian_uq_and_diagnostics,
        train_and_evaluate_maintenance,
    )

    res = train_and_evaluate_maintenance(seed=seed, n_samples=n_samples, imbalance_ratio=imbalance_ratio)
    if with_uq:
        import numpy as np

        ds = generate_etp_maintenance_dataset(seed=seed, n_samples=min(max(n_samples, 40), 120), imbalance_ratio=imbalance_ratio)
        X_mat = np.array(ds["X"], dtype=float, copy=True)
        col_medians = np.nanmedian(X_mat, axis=0)
        nan_rows, nan_cols = np.where(np.isnan(X_mat))
        X_mat[nan_rows, nan_cols] = col_medians[nan_cols]
        y_vec = [int(v) for v in ds["y_maint"].tolist()]
        split_pt = max(24, int(0.8 * len(y_vec)))
        res["bayesian_uq"] = run_bayesian_uq_and_diagnostics(
            X_mat[:split_pt].tolist(),
            y_vec[:split_pt],
            query_points=X_mat[split_pt:].tolist(),
            seed=seed,
        )
    return res


def _run_rlm_probe_cmd(
    *,
    context_file: Path | None,
    query: str,
    benchmarks: bool,
    seed: int,
    max_iterations: int,
    max_subcalls: int,
) -> dict[str, Any]:
    """Execute R4 RLM long-context external-REPL probing or audit benchmark suite."""
    if max_iterations < 1:
        raise ValueError(f"--max-iterations must be >= 1 (got {max_iterations})")
    if max_subcalls < 0:
        raise ValueError(f"--max-subcalls must be >= 0 (got {max_subcalls})")

    from etp_measurement.rlm import RLMConfig, run_rlm_audit, run_rlm_benchmarks

    if benchmarks:
        return run_rlm_benchmarks(seed=seed)

    if not query.strip():
        raise ValueError("--query must be a non-empty string")
    if context_file is not None:
        context = context_file.read_text(encoding="utf-8")
    else:
        context = _build_default_scada_log(n_lines=240, seed=seed)

    cfg = RLMConfig(max_iterations=max_iterations, max_subcalls=max_subcalls)
    return run_rlm_audit(context=context, query=query, config=cfg)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested `etp-studio` subcommand, returning an exit code."""
    parser = argparse.ArgumentParser(prog="etp-studio", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("parity", help="verify API 11.1 & Holdfast Cimarron 4-H cross-oracle parity")
    sub.add_parser("scenarios", help="list all 12 ETP measurement fault scenarios")

    drill = sub.add_parser("drill", help="inspect or auto-grade an ETP drill with reference payload")
    drill.add_argument("case_id")
    drill.add_argument("--grade-reference", action="store_true")
    drill.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    drill.add_argument("--no-record", action="store_true", help="skip appending drill result to competency_ledger.json")

    exp = sub.add_parser("export-xlsx", help="generate 6-sheet Excel close workbook & evaluated CSVs")
    exp.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS)

    syn = sub.add_parser("synthesize-corpus", help="generate verified Track B JSONL training/eval corpus")
    syn.add_argument("--out-dir", type=Path, default=DEFAULT_ARTIFACTS / "corpus")

    ovs = sub.add_parser("oversight", help="run AST purity, mission-lab sealed DAG, and jovin-harness oversight")
    ovs.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS)
    ovs.add_argument("--out", type=Path, default=DEFAULT_ARTIFACTS / "oversight_report.json")

    anl = sub.add_parser("analytics", help="run R2 kernel, sheaf-Hodge-GNN, and zigzag TDA diagnostics")
    anl.add_argument("--mode", choices=("all", "kernel", "sheaf", "tda"), default="all")
    anl.add_argument("--unit", default="BBL", help="physical unit symbol (e.g. BBL, MCF, PSIA, KG_M3)")
    anl.add_argument("--samples", type=int, default=128)
    anl.add_argument("--seed", type=int, default=42)

    ml_cmd = sub.add_parser("train-ml", help="train and evaluate R3 imbalance-aware predictive maintenance & L&G models")
    ml_cmd.add_argument("--seed", type=int, default=42)
    ml_cmd.add_argument("--n-samples", type=int, default=400)
    ml_cmd.add_argument("--imbalance-ratio", type=float, default=0.12)
    ml_cmd.add_argument("--with-uq", action="store_true", help="include Bayesian UQ, GP drift, and margin diagnostics")

    rlm_cmd = sub.add_parser("rlm-probe", help="run R4 external-REPL RLM audit probe or benchmark suite")
    rlm_cmd.add_argument("--context-file", type=Path, default=None, help="optional path to SCADA/SOX/JSONL context file")
    rlm_cmd.add_argument(
        "--query",
        default="Locate the dead channel asset with -999.25 and DEAD_CHANNEL_NEEDLE, and identify stuck pressure (42.0) anomalies.",
    )
    rlm_cmd.add_argument("--benchmarks", action="store_true", help="run S-NIAH, OOLONG, and OOLONG-Pairs benchmarks")
    rlm_cmd.add_argument("--seed", type=int, default=42)
    rlm_cmd.add_argument("--max-iterations", type=int, default=8)
    rlm_cmd.add_argument("--max-subcalls", type=int, default=32)

    srv = sub.add_parser("serve", help="start local Web Training Studio UI")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8780)

    args = parser.parse_args(argv)
    if args.cmd == "parity":
        res = verify_holdfast_cimarron_parity()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["passed"] else 1
    if args.cmd == "scenarios":
        print(json.dumps(list_scenarios(), indent=2, allow_nan=False))
        return 0
    if args.cmd == "drill":
        try:
            if not args.grade_reference:
                print(json.dumps(build_scenario(args.case_id), indent=2, allow_nan=False))
                return 0
            ref = reference_solution(args.case_id)
            submission = {
                "root_cause": " ".join(ref["expected"]["root_cause_keywords"]),
                "quantitative_value": ref["expected"]["expected_value"],
                "corrective_action": " ".join(ref["expected"]["action_keywords"]),
                "operator_id": "senior-analyst-ref",
                "approver_id": "measurement-supervisor",
                "reason_code": "ETP_VERIFIED_FIX",
                "justification": ref["gold_rationale"],
                "stakeholder_brief": " ".join(ref["expected"]["brief_keywords"]),
            }
            res = grade_submission(args.case_id, submission)
            if not args.no_record:
                CompetencyLedger(args.artifacts_dir / "competency_ledger.json").record(res, actor="senior-analyst-ref")
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0 if res["passed"] else 1
        except (KeyError, ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.cmd == "export-xlsx":
        state = StudioAppState(artifacts_dir=args.out_dir)
        xlsx = state.generate_default_workbook()
        print(json.dumps({"xlsx_path": str(xlsx), "bytes": xlsx.stat().st_size}, indent=2, allow_nan=False))
        return 0
    if args.cmd == "synthesize-corpus":
        rep = synthesize_corpus(args.out_dir)
        print(json.dumps(rep, indent=2, allow_nan=False))
        return 0 if rep["all_verified"] else 1
    if args.cmd == "oversight":
        extra = [
            p
            for p in (
                args.artifacts_dir / "corpus" / "corpus_manifest.json",
                args.artifacts_dir / "etp_measurement_close.xlsx",
                args.artifacts_dir / "competency_ledger.json",
            )
            if p.is_file()
        ]
        rep = run_studio_oversight(extra_artifacts=extra)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2, allow_nan=False))
        return 0 if rep["passed"] else 1
    if args.cmd == "analytics":
        try:
            res = _run_analytics_cmd(args.mode, args.unit, args.samples, args.seed)
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0
        except (ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.cmd == "train-ml":
        try:
            res = _run_train_ml_cmd(args.seed, args.n_samples, args.imbalance_ratio, args.with_uq)
            print(json.dumps(res, indent=2, allow_nan=False))
            return 0
        except (ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    if args.cmd == "rlm-probe":
        try:
            res = _run_rlm_probe_cmd(
                context_file=args.context_file,
                query=args.query,
                benchmarks=args.benchmarks,
                seed=args.seed,
                max_iterations=args.max_iterations,
                max_subcalls=args.max_subcalls,
            )
            print(json.dumps(res, indent=2, allow_nan=False))
            ok = bool(res.get("all_passed")) if args.benchmarks else bool(res.get("verified"))
            return 0 if ok else 1
        except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    return serve_main(["--host", args.host, "--port", str(args.port)])


if __name__ == "__main__":
    raise SystemExit(main())
