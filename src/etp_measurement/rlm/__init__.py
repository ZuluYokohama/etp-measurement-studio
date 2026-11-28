"""Recursive Language Model (RLM) sandbox, execution engine, and measurement benchmarks."""

from __future__ import annotations

from etp_measurement.rlm.benchmarks import run_rlm_benchmarks
from etp_measurement.rlm.engine import (
    DeterministicAuditBackend,
    HttpSubModelBackend,
    RLMConfig,
    SubModelBackend,
    extract_repl_blocks,
    parse_final_directive,
    run_rlm_audit,
)
from etp_measurement.rlm.sandbox import (
    ALLOWED_AST_NODES,
    FORBIDDEN_ATTRS,
    FORBIDDEN_MODULES,
    FORBIDDEN_NAMES,
    SAFE_BUILTINS,
    SAFE_MODULES,
    ExecutionResult,
    REPLSandbox,
    SandboxSecurityError,
    build_context_metadata,
    format_metadata_header,
    validate_ast_safety,
)

__all__ = [
    "ALLOWED_AST_NODES",
    "DeterministicAuditBackend",
    "ExecutionResult",
    "FORBIDDEN_ATTRS",
    "FORBIDDEN_MODULES",
    "FORBIDDEN_NAMES",
    "HttpSubModelBackend",
    "REPLSandbox",
    "RLMConfig",
    "SAFE_BUILTINS",
    "SAFE_MODULES",
    "SandboxSecurityError",
    "SubModelBackend",
    "build_context_metadata",
    "extract_repl_blocks",
    "format_metadata_header",
    "parse_final_directive",
    "run_rlm_audit",
    "run_rlm_benchmarks",
    "validate_ast_safety",
]
