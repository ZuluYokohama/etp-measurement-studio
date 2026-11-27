"""Unified CLI entry point (`etp-studio`) for Energy Transfer Sr. Analyst (20150) Workbench."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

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

    srv = sub.add_parser("serve", help="start local Web Training Studio UI")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8780)

    args = parser.parse_args(argv)
    if args.cmd == "parity":
        res = verify_holdfast_cimarron_parity()
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.cmd == "scenarios":
        print(json.dumps(list_scenarios(), indent=2))
        return 0
    if args.cmd == "drill":
        if not args.grade_reference:
            print(json.dumps(build_scenario(args.case_id), indent=2))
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
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1
    if args.cmd == "export-xlsx":
        state = StudioAppState(artifacts_dir=args.out_dir)
        xlsx = state.generate_default_workbook()
        print(json.dumps({"xlsx_path": str(xlsx), "bytes": xlsx.stat().st_size}, indent=2))
        return 0
    if args.cmd == "synthesize-corpus":
        rep = synthesize_corpus(args.out_dir)
        print(json.dumps(rep, indent=2))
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
        args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1
    return serve_main(["--host", args.host, "--port", str(args.port)])


if __name__ == "__main__":
    raise SystemExit(main())
