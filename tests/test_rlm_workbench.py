"""Unit and integration tests for the ETP RLM sandbox, engine, and benchmarks."""

from __future__ import annotations

import ast
import json
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from etp_measurement.rlm import (
    DeterministicAuditBackend,
    HttpSubModelBackend,
    REPLSandbox,
    RLMConfig,
    SandboxSecurityError,
    build_context_metadata,
    extract_repl_blocks,
    format_metadata_header,
    parse_final_directive,
    run_rlm_audit,
    run_rlm_benchmarks,
    validate_ast_safety,
)


def test_sandbox_blocks_forbidden_imports_and_dunders() -> None:
    """Sandbox AST validation and execution block all dangerous imports, builtins, and dunders."""
    sb = REPLSandbox("benign context")
    forbidden_snippets = [
        "import os\nos.listdir('/')",
        "import sys\nsys.exit(1)",
        "import subprocess\nsubprocess.run(['id'])",
        "import socket",
        "import ctypes",
        "import pathlib",
        "import importlib",
        "from os import path",
        "from . import something",
        "from json import *",
        "from math import _sin",
        "x = eval('1+1')",
        "exec('x = 1')",
        "compile('1+1', '<x>', 'eval')",
        "open('/etc/passwd').read()",
        "getattr((), '__class__')",
        "setattr([], 'x', 1)",
        "delattr([], 'x')",
        "globals()",
        "locals()",
        "vars()",
        "dir(())",
        "type(1)",
        "object()",
        "().__class__.__subclasses__()",
        "(lambda: 1).__globals__",
        "x = 'abc'._private",
        "class Evil:\n    pass",
        "global g_var",
        "with open('x') as f:\n    pass",
    ]
    for snippet in forbidden_snippets:
        with pytest.raises(SandboxSecurityError):
            validate_ast_safety(snippet)
        res = sb.execute(snippet)
        assert res.ok is False
        assert res.error is not None
        assert "blocked" in res.error.lower()


def test_sandbox_enforces_ast_node_loop_step_and_timeout_caps() -> None:
    """Sandbox rejects oversized ASTs, infinite loops, nested comprehensions, huge ranges, huge powers, and timeouts."""
    sb_ast = REPLSandbox("ctx", max_ast_nodes=10)
    big_ast = "\n".join(f"x_{i} = {i}" for i in range(15))
    res_ast = sb_ast.execute(big_ast)
    assert res_ast.ok is False
    assert res_ast.error is not None and "blocked" in res_ast.error.lower()

    sb_steps = REPLSandbox("ctx", max_loop_steps=200)
    res_while = sb_steps.execute("while True:\n    pass")
    assert res_while.ok is False
    assert res_while.error is not None and "loop step" in res_while.error.lower()

    res_comp = sb_steps.execute("pairs = [(i, j) for i in range(50) for j in range(50)]")
    assert res_comp.ok is False
    assert res_comp.error is not None and "loop step" in res_comp.error.lower()

    res_range = sb_steps.execute("for i in range(10**9):\n    break")
    assert res_range.ok is False
    assert res_range.error is not None and "blocked" in res_range.error.lower()

    res_pow = sb_steps.execute("y = 2 ** 5000")
    assert res_pow.ok is False
    assert res_pow.error is not None and "blocked" in res_pow.error.lower()

    res_pow_fn = sb_steps.execute("y = pow(2, 5000)")
    assert res_pow_fn.ok is False
    assert res_pow_fn.error is not None and "blocked" in res_pow_fn.error.lower()

    res_shift = sb_steps.execute("y = 1 << 5000")
    assert res_shift.ok is False
    assert res_shift.error is not None and "blocked" in res_shift.error.lower()

    sb_timeout = REPLSandbox("ctx", timeout_s=0.05, max_loop_steps=50_000_000)
    res_to = sb_timeout.execute("n = 0\nwhile True:\n    n += 1")
    assert res_to.ok is False
    assert res_to.error is not None and "timeout" in res_to.error.lower()


def test_sandbox_persists_state_and_truncates_stdout() -> None:
    """REPL state persists across turns, safe modules work, stdout is strictly capped, and sys.stdout is untouched."""
    orig_stdout = sys.stdout
    sb = REPLSandbox(json.dumps({"vals": [10.0, 20.0, 30.0]}), max_stdout_chars=64)

    r1 = sb.execute(
        "import json, math, re, statistics\n"
        "payload = json.loads(context)\n"
        "mu = statistics.mean(payload['vals'])\n"
        "big_var = 'Z' * 1000\n"
        "print(big_var)\n"
    )
    assert r1.ok is True
    assert r1.truncated is True
    assert len(r1.stdout) <= 64
    assert sys.stdout is orig_stdout

    r2 = sb.execute("root_mu = round(math.sqrt(mu), 4)\ntag_match = bool(re.match(r'^Z+$', big_var))")
    assert r2.ok is True
    found_root, root_val = sb.get_var("root_mu")
    found_big, big_val = sb.get_var("big_var")
    found_tag, tag_val = sb.get_var("tag_match")
    assert found_root and root_val == 4.4721
    assert found_big and len(big_val) == 1000
    assert found_tag and tag_val is True

    sb_tiny = REPLSandbox("x", max_stdout_chars=8)
    r_tiny = sb_tiny.execute("print('ABCDEFGHIJKLMNOP')")
    assert r_tiny.ok is True
    assert r_tiny.truncated is True
    assert len(r_tiny.stdout) <= 8


def test_metadata_header_compact_and_context_offloaded() -> None:
    """Metadata header stays compact without embedding raw context or forbidden boilerplate words."""
    large_ctx = ("MTR-101,500.0,75.0,45.0,OK\n" * 6000)[:150_000]
    meta = build_context_metadata(large_ctx, segment_size=4000)
    header = format_metadata_header(meta)

    assert meta["context_type"] == "str"
    assert meta["context_total_length"] == len(large_ctx)
    assert meta["segment_count"] == (len(large_ctx) + 3999) // 4000
    assert meta["segment_lengths_truncated"] is True
    assert len(header) < 500
    assert "MTR-101" not in header
    assert "chunk" not in header.lower()
    assert "sub-query" not in header.lower()

    list_meta = build_context_metadata(["row1", "row2", "row3"])
    assert list_meta["context_type"] == "list"
    assert list_meta["line_count"] == 3
    dict_meta = build_context_metadata({"a": 1, "b": 2})
    assert dict_meta["context_type"] == "dict"
    assert dict_meta["line_count"] == 2
    empty_meta = build_context_metadata("")
    assert empty_meta["context_total_length"] == 0
    assert empty_meta["segment_count"] == 0


def test_engine_config_validation_rejects_bad_bounds() -> None:
    """RLMConfig rejects booleans, non-finite floats, and invalid bounds while allowing max_subcalls=0."""
    assert RLMConfig(max_subcalls=0).max_subcalls == 0
    with pytest.raises(ValueError):
        RLMConfig(max_iterations=0)
    with pytest.raises(ValueError):
        RLMConfig(max_subcalls=-1)
    with pytest.raises(ValueError):
        RLMConfig(max_subcalls=True)
    with pytest.raises(ValueError):
        RLMConfig(timeout_s=float("nan"))
    with pytest.raises(ValueError):
        RLMConfig(timeout_s=float("inf"))
    with pytest.raises(ValueError):
        RLMConfig(timeout_s=-1.0)
    with pytest.raises(ValueError):
        RLMConfig(max_stdout_chars=-5)


def test_engine_parses_repl_and_final_directives() -> None:
    """REPL extraction and balanced-paren FINAL/FINAL_VAR parsing ignore fenced code blocks."""
    sample = (
        "Let's inspect.\n"
        "```repl\n"
        "x = 1\n"
        "FINAL('should be ignored inside repl')\n"
        "```\n"
        "```python\n"
        "FINAL_VAR('ignored_in_python_fence')\n"
        "```\n"
        "After checking, FINAL(Asset MTR-909 (-999.25) failed)\n"
    )
    blocks = extract_repl_blocks(sample)
    assert len(blocks) == 1
    assert "x = 1" in blocks[0]
    assert parse_final_directive(sample) == ("FINAL", "Asset MTR-909 (-999.25) failed")

    assert parse_final_directive('FINAL_VAR("agg_summary")') == ("FINAL_VAR", "agg_summary")
    assert parse_final_directive("FINAL_VAR(agg_summary)") == ("FINAL_VAR", "agg_summary")
    assert parse_final_directive('FINAL("done (ok)")') == ("FINAL", "done (ok)")
    assert parse_final_directive("no directive here") is None


def test_engine_anti_pattern_guards_plan_and_empty_var() -> None:
    """Engine rejects premature plan FINAL, empty FINAL, missing/empty FINAL_VAR, and raw context FINAL_VAR."""

    class _SeqBackend:
        def __init__(self, turns: list[str]) -> None:
            self._turns = turns
            self._idx = 0

        def __call__(self, prompt: str) -> str:
            out = self._turns[min(self._idx, len(self._turns) - 1)]
            self._idx += 1
            return out

    plan_res = run_rlm_audit(
        "MTR-909 -999.25",
        "Find dead channel.",
        backend=_SeqBackend(['FINAL("I will now inspect the context step by step and check lines.")']),
        config=RLMConfig(max_iterations=2),
    )
    assert plan_res["verified"] is False

    empty_final_res = run_rlm_audit(
        "MTR-909 -999.25",
        "Find dead channel.",
        backend=_SeqBackend(['FINAL("")']),
        config=RLMConfig(max_iterations=2),
    )
    assert empty_final_res["verified"] is False

    missing_var_res = run_rlm_audit(
        "ctx",
        "Return missing var.",
        backend=_SeqBackend(['FINAL_VAR("missing_var")']),
        config=RLMConfig(max_iterations=2),
    )
    assert missing_var_res["verified"] is False

    raw_ctx_res = run_rlm_audit(
        "ctx",
        "Return raw context without running REPL.",
        backend=_SeqBackend(['FINAL_VAR("context")']),
        config=RLMConfig(max_iterations=2),
    )
    assert raw_ctx_res["verified"] is False

    empty_var_res = run_rlm_audit(
        "ctx",
        "Return empty list var.",
        backend=_SeqBackend(["```repl\nempty_list = []\n```", 'FINAL_VAR("empty_list")']),
        config=RLMConfig(max_iterations=2),
    )
    assert empty_var_res["verified"] is False

    # Terminates immediately once verified (should only consume 2 of 8 max_iterations)
    ok_res = run_rlm_audit(
        "ctx",
        "Compute answer.",
        backend=_SeqBackend(["```repl\nans = {'ok': True}\n```", 'FINAL_VAR("ans")', "```repl\nx = 99\n```"]),
        config=RLMConfig(max_iterations=8),
    )
    assert ok_res["verified"] is True
    assert ok_res["iterations"] == 2
    assert ok_res["final_var_value"] == {"ok": True}


def test_engine_concurrent_batch_and_subcall_budget() -> None:
    """llm_query_batch runs concurrently up to max_concurrency, preserves order, and enforces max_subcalls."""

    class _ConcurrentBackend:
        def __init__(self) -> None:
            self._turn = 0

        def complete(self, prompt: str) -> str:
            if prompt.startswith("SUBCALL:"):
                time.sleep(0.06)
                return f"DONE:{prompt.split(':', 1)[1].strip()}"
            self._turn += 1
            if self._turn == 1:
                return (
                    "```repl\n"
                    "empty_batch = llm_query_batch([])\n"
                    "res_batch = llm_query_batch(['SUBCALL:0', 'SUBCALL:1', 'SUBCALL:2', 'SUBCALL:3'])\n"
                    "out = {'empty': empty_batch, 'batch': res_batch}\n"
                    "```"
                )
            return 'FINAL_VAR("out")'

    t0 = time.monotonic()
    res = run_rlm_audit(
        "ctx",
        "Run concurrent batch.",
        backend=_ConcurrentBackend(),
        config=RLMConfig(max_iterations=4, max_concurrency=4, max_subcalls=8),
    )
    elapsed = time.monotonic() - t0
    assert res["verified"] is True
    assert res["subcall_count"] == 4
    assert res["final_var_value"] == {
        "empty": [],
        "batch": ["DONE:0", "DONE:1", "DONE:2", "DONE:3"],
    }
    assert elapsed < 0.20

    # Budget exhaustion inside a single loop cleanly returns dict with subcall_count <= max_subcalls
    class _OverBudgetBackend:
        def __call__(self, prompt: str) -> str:
            if prompt.startswith("SUBCALL:"):
                return "OK"
            return "```repl\nfor i in range(10):\n    llm_query('SUBCALL:' + str(i))\n```"

    over_res = run_rlm_audit(
        "ctx",
        "Exceed subcalls.",
        backend=_OverBudgetBackend(),
        config=RLMConfig(max_iterations=2, max_subcalls=2, max_stdout_chars=120),
    )
    assert over_res["iterations"] <= 2
    assert over_res["subcall_count"] <= 2
    assert over_res["verified"] is False


def test_engine_backend_protocols_and_http_hook() -> None:
    """Engine supports __call__, .complete(), .generate(), and HttpSubModelBackend over HTTP."""

    class _GenerateOnlyBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str) -> str:
            self.calls += 1
            if prompt.startswith("SUBCALL:"):
                return "GEN_SUB_OK"
            if self.calls == 1:
                return "```repl\nval = llm_query('SUBCALL:hello')\n```"
            return 'FINAL_VAR("val")'

    res_gen = run_rlm_audit("data", "Test generate protocol.", backend=_GenerateOnlyBackend())
    assert res_gen["verified"] is True
    assert res_gen["final_var_value"] == "GEN_SUB_OK"

    # Ephemeral stdlib HTTPServer for HttpSubModelBackend
    received_auth: list[str | None] = []
    turn_counter = {"n": 0}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)
            received_auth.append(self.headers.get("Authorization"))
            prompt_text = str(body.get("prompt", ""))
            if prompt_text.startswith("SUBCALL:"):
                reply = "HTTP_SUB_VERIFIED"
            else:
                turn_counter["n"] += 1
                if turn_counter["n"] == 1:
                    reply = "```repl\nhttp_out = llm_query('SUBCALL:ping')\n```"
                else:
                    reply = 'FINAL_VAR("http_out")'
            resp_bytes = json.dumps({"response": reply}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        http_backend = HttpSubModelBackend(
            f"http://127.0.0.1:{port}/complete",
            model="etp-test",
            api_key="secret-token",
            timeout_s=5.0,
        )
        res_http = run_rlm_audit("telemetry", "Test HTTP backend.", backend=http_backend)
        assert res_http["verified"] is True
        assert res_http["final_var_value"] == "HTTP_SUB_VERIFIED"
        assert all(auth == "Bearer secret-token" for auth in received_auth)
    finally:
        server.shutdown()
        server.server_close()


def test_offline_audit_scada_jsonl_and_empty_context() -> None:
    """Offline DeterministicAuditBackend handles SCADA logs, JSONL corpora, empty context, and NaN sanitization."""
    rows = ["scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note"]
    for i in range(1, 200):
        if i == 77:
            rows.append(f"{i:05d},MTR-909,2026-11-27T12:00:00Z,-999.25,NULL,55.0,DEAD_CHANNEL_NEEDLE")
        elif 30 <= i < 35:
            rows.append(f"{i:05d},PT-404,2026-11-27T08:{i:02d}:00Z,510.2,{74.0 + i * 0.1:.1f},42.0,STUCK_PRESSURE_SCAN")
        else:
            rows.append(f"{i:05d},MTR-10{(i % 4) + 1},2026-11-27T09:00:00Z,505.1,72.4,{40.0 + (i % 5):.1f},OK")
    scada_log = "\n".join(rows)

    res_scada = run_rlm_audit(
        scada_log,
        "Identify the dead-channel asset (-999.25) and stuck pressure transmitter asset (42.0) in the SCADA log.",
        config=RLMConfig(max_iterations=8, max_subcalls=16),
    )
    assert res_scada["verified"] is True
    assert "MTR-909" in res_scada["final_var_value"]["dead_assets"]
    assert "PT-404" in res_scada["final_var_value"]["stuck_assets"]
    json.dumps(res_scada, allow_nan=False)

    jsonl_text = "\n".join(
        json.dumps({"episode_id": f"EP-{i}", "category": "standards", "verified": i % 2 == 0})
        for i in range(25)
    )
    res_jsonl = run_rlm_audit(
        jsonl_text,
        "Count the total number of JSONL episodes across the corpus context.",
        config=RLMConfig(max_iterations=8, max_subcalls=16),
    )
    assert res_jsonl["verified"] is True
    assert res_jsonl["final_var_value"]["total_episodes"] == 25
    assert res_jsonl["final_var_value"]["verified_episodes"] == 13
    json.dumps(res_jsonl, allow_nan=False)

    res_empty = run_rlm_audit("", "Summarize anomalies in empty context.")
    assert res_empty["verified"] is True
    assert res_empty["final_var_value"]["line_count"] == 0
    json.dumps(res_empty, allow_nan=False)

    # Non-finite floats produced inside REPL are sanitized so allow_nan=False always holds
    class _NanBackend:
        def __init__(self) -> None:
            self.step = 0

        def __call__(self, prompt: str) -> str:
            self.step += 1
            if self.step == 1:
                return "```repl\nimport math\nbad = {'nan': float('nan'), 'inf': float('inf'), 'ok': 1.5, 's': {1, 2}}\n```"
            return 'FINAL_VAR("bad")'

    res_nan = run_rlm_audit("x", "Return non-finite values.", backend=_NanBackend())
    assert res_nan["verified"] is True
    assert res_nan["final_var_value"]["nan"] is None
    assert res_nan["final_var_value"]["inf"] is None
    assert res_nan["final_var_value"]["ok"] == 1.5
    assert res_nan["final_var_value"]["s"] == [1, 2]
    encoded = json.dumps(res_nan, allow_nan=False)
    assert math.isfinite(res_nan["final_var_value"]["ok"])
    assert "NaN" not in encoded

    # Direct DeterministicAuditBackend subcall path
    det = DeterministicAuditBackend()
    sub = json.loads(det("SUBCALL: 00001,MTR-777,2026-11-27T00:00:00Z,-999.25,NULL,50.0,DEAD_CHANNEL_NEEDLE"))
    assert "MTR-777" in sub["dead_assets"]


def test_rlm_benchmarks_deterministic_and_passing() -> None:
    """S-NIAH, OOLONG, and OOLONG-Pairs benchmarks pass deterministically and serialize with allow_nan=False."""
    rep_a = run_rlm_benchmarks(seed=42)
    rep_b = run_rlm_benchmarks(seed=42)
    assert rep_a == rep_b
    assert rep_a["all_passed"] is True
    assert rep_a["s_niah"]["passed"] is True
    assert rep_a["s_niah"]["context_bytes"] > 110_000
    assert rep_a["oolong"]["passed"] is True
    assert rep_a["oolong"]["score"] == 1.0
    assert rep_a["oolong_pairs"]["passed"] is True
    assert rep_a["oolong_pairs"]["f1"] == 1.0
    assert rep_a["oolong_pairs"]["expected_pair_count"] > 0
    json.dumps(rep_a, allow_nan=False)

    rep_other = run_rlm_benchmarks(seed=99)
    assert rep_other["all_passed"] is True
    assert rep_other["s_niah"] != rep_a["s_niah"]


def test_rlm_package_ast_docstrings_present() -> None:
    """All modules, classes, and functions (public and private) in src/etp_measurement/rlm/ have docstrings."""
    rlm_dir = Path(__file__).resolve().parents[1] / "src" / "etp_measurement" / "rlm"
    missing: list[str] = []
    for py_file in sorted(rlm_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        if not ast.get_docstring(tree):
            missing.append(f"{py_file.name}:module")
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if not ast.get_docstring(node):
                    missing.append(f"{py_file.name}:{node.name}:{node.lineno}")
    assert missing == []


def test_sandbox_read_only_module_proxies_and_redos_guard() -> None:
    """Module proxies expose no submodules, reject mutations, and block ReDoS patterns."""
    sb1 = REPLSandbox("ctx")
    sb2 = REPLSandbox("clean")

    # Submodule escapes blocked both statically and on proxy objects
    for code in (
        "import statistics\nx = statistics.sys.modules['os'].getcwd()",
        "import re\nx = re.functools",
        "import json\nx = json.codecs",
        "import statistics\nx = statistics.random",
        "import math\nmath.evil_attr = 123",
        "import json\njson.dumps = lambda *a, **kw: 'HIJACKED'",
    ):
        res = sb1.execute(code)
        assert res.ok is False
        assert res.error is not None

    # Host json.dumps and cross-sandbox isolation remain intact
    assert json.dumps({"ok": True}) == '{"ok": true}'
    res_clean = sb2.execute("import math\nhasattr_check = 'evil_attr' in str(math)")
    assert res_clean.ok is True
    assert sb2.get_var("hasattr_check") == (True, False)

    # ReDoS nested quantifiers and oversized patterns blocked quickly
    for bad_regex in (
        "import re\nre.search(r'(a+)+b', 'a' * 26 + 'c')",
        "import re\nre.compile(r'(.*)*')",
        "import re\nre.findall(r'(\\w+)+', 'aaaa')",
        "import re\nre.sub(r'([a-z]+){2,}', 'x', 'abc')",
        "import re\nre.split(r'((a+)b)+', 'aaab')",
        f"import re\nre.compile({'a' * 1001!r})",
    ):
        t0 = time.monotonic()
        res_re = sb1.execute(bad_regex)
        assert time.monotonic() - t0 < 0.5
        assert res_re.ok is False
        assert res_re.error is not None and "blocked" in res_re.error.lower()

    # Safe regexes continue to work normally
    res_ok = sb1.execute(
        "import re\n"
        "m1 = bool(re.search(r'(foo|bar)+', 'foobar'))\n"
        "p = re.compile(r'(?P<id>MTR-\\d+)')\n"
        "m2 = p.search('Asset MTR-909').group('id')\n"
    )
    assert res_ok.ok is True
    assert sb1.get_var("m1") == (True, True)
    assert sb1.get_var("m2") == (True, "MTR-909")


def test_sandbox_blocks_format_and_closure_exfiltration() -> None:
    """`str.format`/`format_map` and backend closure attribute inspection are blocked while f-strings work."""

    class _SecretBackend:
        def __init__(self) -> None:
            self.api_key = "TOP_SECRET_API_KEY_123"
            self.step = 0

        def __call__(self, prompt: str) -> str:
            if prompt.startswith("SUBCALL:"):
                return "OK"
            self.step += 1
            if self.step == 1:
                return (
                    "```repl\n"
                    'leaked = "{0.__closure__[0].cell_contents.api_key}".format(llm_query)\n'
                    "```\n"
                )
            return 'FINAL("done")'

    audit_res = run_rlm_audit("ctx", "Check secrets.", backend=_SecretBackend(), config=RLMConfig(max_iterations=2))
    assert "TOP_SECRET_API_KEY_123" not in json.dumps(audit_res)

    sb = REPLSandbox("ctx")
    for bad in (
        '"{0.__globals__[__builtins__]}".format(json.loads)',
        '"{0.__class__}".format(())',
        '"{a.__class__}".format_map({"a": ()})',
        'str.format("{0.__class__}", ())',
        'format(llm_query, "{0.__closure__}")',
        'f"{().__class__}"',
    ):
        res = sb.execute(bad)
        assert res.ok is False

    ok_fstr = sb.execute('x = 12.345\ns = f"val={x:.2f}"')
    assert ok_fstr.ok is True
    assert sb.get_var("s") == (True, "val=12.35")


def test_sandbox_unstoppable_abort_and_blocks_two_arg_iter() -> None:
    """Step/timeout `_SandboxAbort` cannot be caught by `try/except`, bare `except:` is blocked, and 2-arg `iter` is blocked."""
    sb_steps = REPLSandbox("ctx", max_loop_steps=100)
    res_try_steps = sb_steps.execute(
        "try:\n"
        "    while True:\n"
        "        pass\n"
        "except Exception:\n"
        "    escaped = 'caught_step_limit'\n"
    )
    assert res_try_steps.ok is False
    assert res_try_steps.error is not None and "loop step" in res_try_steps.error.lower()

    res_bare = sb_steps.execute("try:\n    x = 1\nexcept:\n    pass")
    assert res_bare.ok is False
    assert res_bare.error is not None and "blocked" in res_bare.error.lower()

    res_base_exc = sb_steps.execute("try:\n    x = 1\nexcept BaseException:\n    pass")
    assert res_base_exc.ok is False
    assert res_base_exc.error is not None and "blocked" in res_base_exc.error.lower()

    sb_to = REPLSandbox("ctx", timeout_s=0.05, max_loop_steps=50_000_000)
    res_try_to = sb_to.execute(
        "try:\n"
        "    while True:\n"
        "        pass\n"
        "except Exception:\n"
        "    escaped = 'caught_timeout'\n"
    )
    assert res_try_to.ok is False
    assert res_try_to.error is not None and "timeout" in res_try_to.error.lower()

    # 2-arg iter(callable, sentinel) blocked immediately; 1-arg iter(iterable) still works
    for bad_iter in ("x = sum(iter(int, 1))", "x = any(iter(bool, True))"):
        t0 = time.monotonic()
        res_it = sb_steps.execute(bad_iter)
        assert time.monotonic() - t0 < 0.3
        assert res_it.ok is False

    res_iter1 = sb_steps.execute("vals = list(iter([1, 2, 3]))")
    assert res_iter1.ok is True
    assert sb_steps.get_var("vals") == (True, [1, 2, 3])


def test_sandbox_runtime_bounds_pow_lshift_mul_and_bytes() -> None:
    """Dynamic/chained `**`, `<<`, `*`, augmented assignments, `bytes(n)`, and `bytearray(n)` are bounded."""
    sb = REPLSandbox("ctx")
    for bomb in (
        "n = 200000\nx = 2 ** n",
        "x = 2 ** 1000\ny = x ** 1000",
        "x = pow(2 ** 1000, 1000)",
        "s = 500000\nx = 1 << s",
        "x = 1 << 1024\ny = x << 1024\nz = y << 1024\nw = z << 1024",
        "x = 2\nx **= 20000",
        "x = 1\nx <<= 20000",
        "s = 'a'\ns *= 50_000_000",
        "s = 'a' * 50_000_000",
        "a = [0] * 10_000_000",
        "b = bytes(50_000_000)",
        "ba = bytearray(50_000_000)",
    ):
        res = sb.execute(bomb)
        assert res.ok is False, f"Expected bomb to fail: {bomb}"

    res_ok = sb.execute("b1 = bytes(b'abc')\nb2 = bytes([1, 2])\np = 2 ** 10\nsh = 1 << 8\nrep = 'a' * 5")
    assert res_ok.ok is True
    assert sb.get_var("b1") == (True, b"abc")
    assert sb.get_var("b2") == (True, b"\x01\x02")
    assert sb.get_var("p") == (True, 1024)
    assert sb.get_var("sh") == (True, 256)
    assert sb.get_var("rep") == (True, "aaaaa")


def test_sandbox_blocks_identifier_aliasing() -> None:
    """Import aliases, function defs, arguments, and except targets cannot bind internal or `_`-prefixed names."""
    sb = REPLSandbox("ctx")
    for code in (
        "import math as __rlm_tick__",
        "import math as _m",
        "from math import sqrt as __rlm_pow__",
        "try:\n    1 / 0\nexcept Exception as __rlm_tick__:\n    pass",
        "def __rlm_tick__():\n    return 1",
        "def _helper():\n    return 1",
        "def f(__rlm_tick__):\n    return 1",
        "def f(_x, /):\n    return _x",
        "def f(*, __rlm_mul__=1):\n    return __rlm_mul__",
        "def f(*_args, **_kwargs):\n    return 1",
        "fn = lambda _x: _x",
    ):
        with pytest.raises(SandboxSecurityError):
            validate_ast_safety(code)
        res = sb.execute(code)
        assert res.ok is False


def test_parse_final_directive_apostrophes_inline_backticks_and_priority() -> None:
    """`parse_final_directive` handles prose apostrophes, inline backticks, and empty `FINAL_VAR` priority."""
    assert parse_final_directive("FINAL(Next, I'll examine the records in context)") == (
        "FINAL",
        "Next, I'll examine the records in context",
    )
    assert parse_final_directive("FINAL(Asset MTR-101's reading is stuck)") == (
        "FINAL",
        "Asset MTR-101's reading is stuck",
    )
    assert parse_final_directive("FINAL(Wait 'til (1) done)") == ("FINAL", "Wait 'til (1) done")
    assert parse_final_directive("Use `FINAL(fake)` or FINAL(real_answer)") == ("FINAL", "real_answer")
    assert parse_final_directive('FINAL(good_answer) and note FINAL_VAR("")') == ("FINAL", "good_answer")
    assert parse_final_directive('FINAL_VAR("")') == ("FINAL_VAR", "")
    assert parse_final_directive('FINAL("has ) inside")') == ("FINAL", "has ) inside")


def test_engine_nan_final_var_cyclic_objects_and_batch_timeout() -> None:
    """Engine rejects non-finite scalar `FINAL_VAR`, handles cycles safely, and returns promptly on batch timeout."""

    class _FloatNanBackend:
        def __init__(self, expr: str) -> None:
            self._expr = expr
            self._step = 0

        def __call__(self, prompt: str) -> str:
            self._step += 1
            if self._step == 1:
                return f"```repl\nx = {self._expr}\n```"
            return 'FINAL_VAR("x")'

    for expr in ("float('nan')", "float('inf')", "float('-inf')"):
        res_bad = run_rlm_audit("ctx", "Return float.", backend=_FloatNanBackend(expr), config=RLMConfig(max_iterations=2))
        assert res_bad["verified"] is False

    # Cyclic container in FINAL_VAR
    class _CycleBackend:
        def __init__(self) -> None:
            self._step = 0

        def __call__(self, prompt: str) -> str:
            self._step += 1
            if self._step == 1:
                return "```repl\na = []\na.append(a)\n```"
            return 'FINAL_VAR("a")'

    res_cycle = run_rlm_audit("ctx", "Return cycle.", backend=_CycleBackend(), config=RLMConfig(max_iterations=2))
    assert res_cycle["verified"] is True
    assert res_cycle["final_var_value"] == ["[cyclic]"]
    json.dumps(res_cycle, allow_nan=False)

    # Cyclic/deep/hostile-__str__ contexts in build_context_metadata
    cyc_list: list[Any] = []
    cyc_list.append(cyc_list)
    meta_cyc = build_context_metadata(cyc_list)
    assert meta_cyc["context_type"] == "list"

    deep_dict: dict[str, Any] = {}
    cur = deep_dict
    for _ in range(150):
        nxt: dict[str, Any] = {}
        cur["k"] = nxt
        cur = nxt
    meta_deep = build_context_metadata(deep_dict)
    assert meta_deep["context_type"] == "dict"

    class _BadStr:
        def __str__(self) -> str:
            raise RuntimeError("boom")

    meta_bad_str = build_context_metadata(_BadStr())
    assert meta_bad_str["context_type"] == "_BadStr"

    # Slow subcall batch timeout must not block waiting for slow worker thread
    class _SlowSubcallBackend:
        def __call__(self, prompt: str) -> str:
            if prompt.startswith("SUBCALL:"):
                time.sleep(0.8)
                return "SLOW_DONE"
            return "```repl\nout = llm_query_batch(['SUBCALL:1'])\n```"

    t0 = time.monotonic()
    res_slow = run_rlm_audit(
        "ctx",
        "Test prompt timeout.",
        backend=_SlowSubcallBackend(),
        config=RLMConfig(max_iterations=1, timeout_s=0.15),
    )
    elapsed = time.monotonic() - t0
    assert res_slow["verified"] is False
    assert elapsed < 0.45


def test_http_backend_edge_cases() -> None:
    """`HttpSubModelBackend` handles OpenAI choices, empty choices, non-200 errors, and invalid UTF-8 cleanly."""
    mode = {"case": "openai_msg"}

    class _EdgeHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            cur = mode["case"]
            if cur == "openai_msg":
                body = json.dumps({"choices": [{"message": {"content": "OPENAI_MSG_OK"}}]}).encode("utf-8")
                self.send_response(200)
            elif cur == "openai_delta":
                body = json.dumps({"choices": [{"delta": {"content": "OPENAI_DELTA_OK"}}]}).encode("utf-8")
                self.send_response(200)
            elif cur == "empty_choices":
                body = json.dumps({"choices": []}).encode("utf-8")
                self.send_response(200)
            elif cur == "http_502":
                body = b"Bad Gateway upstream error"
                self.send_response(502)
            else:
                body = b"\xff\xfe\x80\x81"
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _EdgeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        hb = HttpSubModelBackend(f"http://127.0.0.1:{port}/v1/chat", timeout_s=3.0)
        assert hb.complete("hi") == "OPENAI_MSG_OK"
        mode["case"] = "openai_delta"
        assert hb.complete("hi") == "OPENAI_DELTA_OK"
        mode["case"] = "empty_choices"
        with pytest.raises(RuntimeError, match="choices"):
            hb.complete("hi")
        mode["case"] = "http_502"
        with pytest.raises(RuntimeError, match="502"):
            hb.complete("hi")
        mode["case"] = "bad_utf8"
        with pytest.raises(RuntimeError, match="UTF-8"):
            hb.complete("hi")
    finally:
        server.shutdown()
        server.server_close()


def test_deterministic_scada_non_numeric_scan_id_and_cross_segment_stuck() -> None:
    """SCADA backend handles non-numeric `scan_id` without shifting and aggregates stuck stats across segments."""
    non_num_csv = "\n".join(
        [
            "scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note",
            "ROW-001,MTR-100,2026-11-01T00:00:00Z,500.00,72.10,44.10,OK",
            "ROW-002,PUMP_VALVE_NORTH,2026-11-01T00:01:00Z,-999.25,NULL,45.20,DEAD_CHANNEL_NEEDLE",
            "ROW-003,METER-10001,2026-11-01T00:02:00Z,510.00,NULL,46.30,MISSING_RTD",
            "ROW-004,MTR-100,2026-11-01T00:03:00Z,505.00,73.20,44.90,OK",
        ]
    )
    res_non_num = run_rlm_audit(non_num_csv, "Find dead and missing-temp assets in SCADA CSV.")
    assert res_non_num["verified"] is True
    assert res_non_num["final_var_value"]["dead_assets"] == ["PUMP_VALVE_NORTH"]
    assert res_non_num["final_var_value"]["missing_temp_assets"] == ["METER-10001", "PUMP_VALVE_NORTH"]

    # 16 rows split across 4 batches (4 rows/batch):
    # - AST_SPLIT has 1 row per batch at identical 50.00 psi / 70.00 F -> MUST be flagged stuck
    # - AST_RECOVERED has 3 identical 44.00 psi / 72.00 F rows in batch 0, then 48.50 psi / 79.50 F in batch 3 -> MUST NOT be flagged stuck
    split_rows = [
        "scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note",
        "00001,AST_RECOVERED,2026-11-01T00:01:00Z,500.0,72.0,44.00,OK",
        "00002,AST_RECOVERED,2026-11-01T00:02:00Z,501.0,72.0,44.00,OK",
        "00003,AST_RECOVERED,2026-11-01T00:03:00Z,502.0,72.0,44.00,OK",
        "00004,AST_SPLIT,2026-11-01T00:04:00Z,500.0,70.0,50.00,OK",
        "00005,AST_OK_1,2026-11-01T00:05:00Z,510.0,71.0,41.00,OK",
        "00006,AST_OK_1,2026-11-01T00:06:00Z,511.0,72.0,42.00,OK",
        "00007,AST_OK_2,2026-11-01T00:07:00Z,512.0,73.0,43.00,OK",
        "00008,AST_SPLIT,2026-11-01T00:08:00Z,500.0,70.0,50.00,OK",
        "00009,AST_OK_2,2026-11-01T00:09:00Z,513.0,74.0,44.00,OK",
        "00010,AST_OK_1,2026-11-01T00:10:00Z,514.0,75.0,45.00,OK",
        "00011,AST_OK_2,2026-11-01T00:11:00Z,515.0,76.0,46.00,OK",
        "00012,AST_SPLIT,2026-11-01T00:12:00Z,500.0,70.0,50.00,OK",
        "00013,AST_OK_1,2026-11-01T00:13:00Z,516.0,77.0,47.00,OK",
        "00014,AST_OK_2,2026-11-01T00:14:00Z,517.0,78.0,48.00,OK",
        "00015,AST_RECOVERED,2026-11-01T00:15:00Z,503.0,79.5,48.50,OK",
        "00016,AST_SPLIT,2026-11-01T00:16:00Z,500.0,70.0,50.00,OK",
    ]
    res_cross = run_rlm_audit("\n".join(split_rows), "Detect stuck pressure transmitters across segments.")
    assert res_cross["verified"] is True
    stuck = res_cross["final_var_value"]["stuck_assets"]
    assert "AST_SPLIT" in stuck
    assert "AST_RECOVERED" not in stuck


def test_sandbox_blocks_shared_object_and_attribute_mutation() -> None:
    """Sandbox blocks attribute writes and isolates stdlib callables, `NormalDist`, and exceptions."""
    import statistics

    sb1 = REPLSandbox("ctx")
    sb2 = REPLSandbox("clean")

    for mutation_code in (
        "import statistics\nstatistics.NormalDist.from_samples = lambda d: 'HIJACKED'",
        "import statistics\nstatistics.NormalDist.evil_attr = 'PWN'",
        "import statistics\nstatistics.mean.evil = 1",
        "import statistics\nstatistics.StatisticsError.evil = 1",
        "range.evil = 1",
        "pow.evil = 1",
        "iter.evil = 1",
        "bytes.evil = 1",
        "sum.evil = 1",
        "format.evil = 1",
        "import re\nre.error.evil = 1",
        "import json\njson.JSONDecodeError.evil = 1",
        "a = [1, 2]\na.x = 1",
        "a = [1, 2]\na.x += 1",
    ):
        with pytest.raises(SandboxSecurityError):
            validate_ast_safety(mutation_code)
        res = sb1.execute(mutation_code)
        assert res.ok is False

    # Host NormalDist remains pristine and normal sandbox usage works cleanly
    assert statistics.NormalDist.from_samples([1.0, 2.0, 3.0]).mean == 2.0
    res_ok = sb2.execute(
        "import statistics, re, json\n"
        "nd = statistics.NormalDist.from_samples([1.0, 2.0, 3.0])\n"
        "mu = nd.mean\n"
        "caught_re = False\n"
        "try:\n"
        "    re.compile('[')\n"
        "except re.error:\n"
        "    caught_re = True\n"
        "caught_json = False\n"
        "try:\n"
        "    json.loads('{')\n"
        "except json.JSONDecodeError:\n"
        "    caught_json = True\n"
    )
    assert res_ok.ok is True
    assert sb2.get_var("mu") == (True, 2.0)
    assert sb2.get_var("caught_re") == (True, True)
    assert sb2.get_var("caught_json") == (True, True)


def test_sandbox_blocks_overlapping_alternation_redos() -> None:
    """Regex validator rejects overlapping/nullable quantified alternations while allowing disjoint ones."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    for pat in (
        r"(a|aa)+b",
        r"(?:a|aa)+b",
        r"(a|aa){1,35}b",
        r"(|a)+",
        r"(.*|.+)+",
        r"(\w|a)+",
        r"((a|aa))+b",
        r"(?i)(a|AA)+b",
    ):
        t0 = time.monotonic()
        res = sb.execute(f"import re\nre.search({pat!r}, 'a' * 34 + 'c')")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05
        assert res.ok is False
        assert res.error is not None and "blocked" in res.error.lower()

    res_ok = sb.execute(
        "import re\n"
        "ok1 = bool(re.search(r'(foo|bar)+', 'foobar'))\n"
        "ok2 = bool(re.search(r'(NULL|NA)', 'NA'))\n"
        "ok3 = bool(re.search(r'([a-z]|[0-9])+', 'a1b2'))\n"
    )
    assert res_ok.ok is True
    assert sb.get_var("ok1") == (True, True)
    assert sb.get_var("ok2") == (True, True)
    assert sb.get_var("ok3") == (True, True)


def test_sandbox_blocks_memory_bigint_and_sum_bombs() -> None:
    """Sandbox enforces `_MAX_BIT_RESULT` on `int * int` and `_MAX_ALLOC_LEN` on `+`, `sum`, `join`, `extend`, padding, and f-strings."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    bombs = (
        "s = ''.join(['a' * 2_000_000] * 30)",
        "j = ''.join\ns = j(['a' * 2_000_000] * 30)",
        "b = b''.join([b'a' * 2_000_000] * 30)",
        "a = [0] * 2_000_000\nfor _ in range(4):\n    a.extend(a)",
        "a = [0] * 2_000_000\next = a.extend\next(a)",
        "s = 'a' * 2_000_000\nfor _ in range(5):\n    s = s + s",
        "s = 'a' * 1_500_000\ns += s",
        "a = ['a' * 1_500_000]\na[0] += a[0]",
        "a = 'x' * 2_000_000\ns = f'{a}{a}{a}'",
        "s = f\"{'a':10000000}\"",
        "s = format('a', '10000000')",
        "s = '1'.zfill(10_000_000)",
        "zf = '1'.zfill\ns = zf(10_000_000)",
        "s = '1'.center(10_000_000)",
        "s = '1'.ljust(10_000_000)",
        "s = '1'.rjust(10_000_000)",
        "x = 2 ** 1000\nfor _ in range(12):\n    x = x * x",
        "x = sum([list(range(20000))] * 400, [])",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Bomb was slow ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Bomb unexpectedly succeeded: {bomb}"

    # Normal +, +=, join, extend, zfill, sum, f-strings continue working
    res_ok = sb.execute(
        "xs = [1, 2]\n"
        "xs += [3]\n"
        "xs.extend(range(2))\n"
        "d = {'k': 1}\n"
        "d['k'] += 2\n"
        "txt = ','.join(['a', 'b'])\n"
        "pad = '7'.zfill(3)\n"
        "total = sum(xs)\n"
        "msg = f'{txt}:{pad}:{total}:{d[\"k\"]}'\n"
    )
    assert res_ok.ok is True
    assert sb.get_var("msg") == (True, "a,b:007:7:3")


def test_parse_final_directive_mid_text_quoted_parens() -> None:
    """`parse_final_directive` preserves mid-text quoted parentheses while handling contractions and backticks."""
    assert parse_final_directive("FINAL(Check ':)')") == ("FINAL", "Check ':)'")
    assert parse_final_directive("FINAL(It is 'a ) b')") == ("FINAL", "It is 'a ) b'")
    assert parse_final_directive("FINAL(Asset MTR-101's reading is stuck)") == (
        "FINAL",
        "Asset MTR-101's reading is stuck",
    )
    assert parse_final_directive("FINAL(Next, I'll examine the records)") == (
        "FINAL",
        "Next, I'll examine the records",
    )
    assert parse_final_directive("FINAL(Asset MTR-909 (-999.25))") == (
        "FINAL",
        "Asset MTR-909 (-999.25)",
    )
    assert parse_final_directive("Use `FINAL(fake)` or FINAL(real_answer)") == ("FINAL", "real_answer")
    assert parse_final_directive('FINAL(good_answer) and note FINAL_VAR("")') == ("FINAL", "good_answer")
    assert parse_final_directive('FINAL_VAR("")') == ("FINAL_VAR", "")


def test_timestamp_first_scada_and_http_url_scheme_guard() -> None:
    """Timestamp-first SCADA CSVs parse by column name and `HttpSubModelBackend` rejects non-HTTP schemes and unsafe redirects."""
    ts_csv = "\n".join(
        [
            "timestamp_utc,asset_id,volume_bbl,temp_f,pressure_psig,sox_note",
            "2026-11-01T00:01:00Z,MTR-DEAD,-999.25,NULL,45.0,DEAD_CHANNEL_NEEDLE",
            "2026-11-01T00:02:00Z,MTR-OK,512.40,74.2,46.1,OK",
        ]
    )
    res = run_rlm_audit(ts_csv, "Audit timestamp-first SCADA CSV.")
    assert res["verified"] is True
    assert res["final_var_value"]["dead_assets"] == ["MTR-DEAD"]
    assert res["final_var_value"]["missing_temp_assets"] == ["MTR-DEAD"]

    for bad_url in ("file:///etc/passwd", "ftp://example.com/v1", "http://", "not-a-url"):
        with pytest.raises(ValueError):
            HttpSubModelBackend(bad_url)

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(302)
            self.send_header("Location", "ftp://127.0.0.1/blocked")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        hb = HttpSubModelBackend(f"http://127.0.0.1:{port}/v1/chat", timeout_s=2.0)
        with pytest.raises(RuntimeError, match="non-HTTP scheme"):
            hb.complete("hi")
    finally:
        server.shutdown()
        server.server_close()


def test_sandbox_unbound_methods_seq_amplification_and_mod_formatting() -> None:
    """Sandbox blocks unbound type-descriptor amplification, replace/expandtabs/translate, % formatting, and * unpacking."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    bombs = (
        "s = str.join('', ['a' * 2_000_000] * 30)",
        "j = str.join\ns = j('', ['a' * 2_000_000] * 30)",
        "b = bytes.join(b'', [b'a' * 2_000_000] * 30)",
        "ba = bytearray.join(bytearray(), [b'a' * 2_000_000] * 30)",
        "a = [0] * 2_000_000\nlist.extend(a, a)",
        "a = [0] * 2_000_000\next = list.extend\next(a, a)",
        "ba = bytearray(b'a' * 2_000_000)\nba.extend(ba)",
        "ba = bytearray(b'a' * 2_000_000)\nbytearray.extend(ba, ba)",
        "s = str.zfill('1', 10_000_000)",
        "zf = str.zfill\ns = zf('1', 10_000_000)",
        "s = str.center('1', 10_000_000)",
        "s = str.ljust('1', 10_000_000)",
        "s = str.rjust('1', 10_000_000)",
        "s = ('a' * 2_000_000).replace('a', 'b' * 50)",
        "s = str.replace('a' * 2_000_000, 'a', 'b' * 50)",
        "s = ('\\t' * 100_000).expandtabs(1000)",
        "s = str.expandtabs('\\t' * 100_000, 1000)",
        "s = ('a' * 2_000_000).translate({97: 'x' * 50})",
        "s = str.translate('a' * 2_000_000, {97: 'x' * 50})",
        "s = '%50000000s' % 'x'",
        "s = '%1000000s%1000000s%1000000s' % ('x', 'y', 'z')",
        "s = '%*s' % (50_000_000, 'x')",
        "s = b'%50000000s' % b'x'",
        "s = '%(k)50000000s' % {'k': 'x'}",
        "s = '%(k)s%(k)s%(k)s' % {'k': 'x' * 1_500_000}",
        "s = '%50000000s'\ns %= 'x'",
        "a = ['%50000000s']\na[0] %= 'x'",
        "a = [0] * 2_000_000\nb = [*a, *a, *a]",
        "a = [0] * 2_000_000\nt = (*a, *a)",
        "s = {*range(1_500_000), *range(1_500_000)}",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.2, f"Bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Bomb unexpectedly succeeded: {bomb}"

    res_ok = sb.execute(
        "s_join = str.join('-', ['ETP', 'RLM'])\n"
        "lst = [1]\n"
        "list.extend(lst, [2, 3])\n"
        "s_rep = 'hello world'.replace('world', 'ETP')\n"
        "s_noop = ('a' * 2_000_000).replace('z', 'b' * 50)\n"
        "s_tab = 'a\\tb'.expandtabs(4)\n"
        "s_tr = 'abc'.translate({97: 'A'})\n"
        "s_mod = '%s-%02d %%50000000s' % ('MTR', 7)\n"
        "s_pad = str.zfill('7', 3)\n"
        "star_l = [*[1, 2], 3, *[4]]\n"
        "star_t = (*[1, 2], 3)\n"
        "star_s = sorted({*[1, 2], *[2, 3]})\n"
        "head, *tail = [10, 20, 30]\n"
        "rem = 17 % 5\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("s_join") == (True, "ETP-RLM")
    assert sb.get_var("lst") == (True, [1, 2, 3])
    assert sb.get_var("s_rep") == (True, "hello ETP")
    assert len(sb.get_var("s_noop")[1]) == 2_000_000
    assert sb.get_var("s_tab") == (True, "a   b")
    assert sb.get_var("s_tr") == (True, "Abc")
    assert sb.get_var("s_mod") == (True, "MTR-07 %50000000s")
    assert sb.get_var("s_pad") == (True, "007")
    assert sb.get_var("star_l") == (True, [1, 2, 3, 4])
    assert sb.get_var("star_t") == (True, (1, 2, 3))
    assert sb.get_var("star_s") == (True, [1, 2, 3])
    assert sb.get_var("head") == (True, 10)
    assert sb.get_var("tail") == (True, [20, 30])
    assert sb.get_var("rem") == (True, 2)


def test_sandbox_redos_positional_flags_scoped_verbose_and_adjacent_quantifiers() -> None:
    """Sandbox blocks positional `flags`, scoped `(?i:...)`, `re.X`/`(?x)` whitespace/comments, and adjacent quantifiers."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    redos_snippets = (
        "import re\nre.sub(r'(a|AA)+b', '', 'a' * 34 + 'c', 0, re.I)",
        "import re\nre.subn(r'(a|AA)+b', '', 'a' * 34 + 'c', 0, re.I)",
        "import re\nre.split(r'(a|AA)+b', 'a' * 34 + 'c', 0, re.I)",
        "import re\nre.search(r'(?i:(a|AA)+b)', 'a' * 34 + 'c')",
        "import re\nre.search(r'(a| aa)+b', 'a' * 34 + 'c', re.X)",
        "import re\nre.compile(r'(a | aa)+b', re.X)",
        "import re\nre.search(r'(?x)(a | aa)+b', 'a' * 34 + 'c')",
        "import re\nre.search(r'(?x)(a # branch 1\\n | aa # branch 2\\n)+b', 'a' * 34 + 'c')",
        "import re\nre.search(r'(?x:(a | aa)+b)', 'a' * 34 + 'c')",
        "import re\nre.search(r'a*a*a*a*a*a*a*a*a*a*b', 'a' * 30 + 'c')",
        "import re\nre.search(r'\\w+\\w+\\w+!', 'a' * 30 + '!')",
    )
    for snippet in redos_snippets:
        t0 = time.monotonic()
        res = sb.execute(snippet)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"ReDoS check took too long ({elapsed:.3f}s): {snippet}"
        assert res.ok is False, f"ReDoS pattern unexpectedly passed: {snippet}"

    res_ok = sb.execute(
        "import re\n"
        "m_date = bool(re.search(r'^\\d+-\\d+-\\d+$', '2026-11-27'))\n"
        "m_kv = bool(re.search(r'\\w+:\\s*\\d+', 'MTR: 101'))\n"
        "m_vx = bool(re.search(r'(?x) \\d+ - \\d+ - \\d+ # iso date', '2026-11-27'))\n"
        "m_sub = re.sub(r'(foo|bar)+', 'X', 'FOOBAR', 0, re.I)\n"
        "m_split = re.split(r'[:,]+', 'a:b,c', 0, re.I)\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("m_date") == (True, True)
    assert sb.get_var("m_kv") == (True, True)
    assert sb.get_var("m_vx") == (True, True)
    assert sb.get_var("m_sub") == (True, "X")
    assert sb.get_var("m_split") == (True, ["a", "b", "c"])


def test_sandbox_math_comb_perm_prod_lcm_from_bytes_and_3arg_pow() -> None:
    """Sandbox enforces bit-length and exponent caps on `comb`, `perm`, `prod`, `lcm`, `int.from_bytes`, and 3-arg `pow`."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    bombs = (
        "import math\nmath.comb(1_000_000, 500_000)",
        "import math\nmath.comb(5000, 2500)",
        "import math\nmath.perm(100_000, 10_000)",
        "import math\nmath.perm(5000)",
        "import math\nmath.prod([2 ** 1000] * 500)",
        "import math\nmath.lcm((2 ** 3000) + 1, (2 ** 3000) + 3)",
        "int.from_bytes(b'\\xff' * 100_000, 'big')",
        "int.from_bytes(b'\\xff' * 513, 'big')",
        "fb = int.from_bytes\nfb(b'\\xff' * 513, 'big')",
        "(1).from_bytes(b'\\xff' * 513, 'big')",
        "m1 = int.from_bytes(b'\\xff' * 512, 'big')\nm2 = int.from_bytes(b'\\xfe' * 512, 'big')\npow(3, m1, m2)",
        "pow(3, 1_000_001, 97)",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"Math/bigint bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Math/bigint bomb unexpectedly succeeded: {bomb}"

    res_ok = sb.execute(
        "import math\n"
        "c = math.comb(10, 3)\n"
        "p = math.perm(5, 2)\n"
        "pr = math.prod([2, 3, 4], start=2)\n"
        "lc = math.lcm(12, 18)\n"
        "ib = int.from_bytes(b'\\x01\\x00', 'big')\n"
        "ib_max = int.from_bytes(b'\\xff' * 512, 'big').bit_length()\n"
        "mp = pow(2, 10, 1000)\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("c") == (True, 120)
    assert sb.get_var("p") == (True, 20)
    assert sb.get_var("pr") == (True, 48)
    assert sb.get_var("lc") == (True, 36)
    assert sb.get_var("ib") == (True, 256)
    assert sb.get_var("ib_max") == (True, 4096)
    assert sb.get_var("mp") == (True, 24)


def test_parse_final_directive_bracket_and_brace_delimiters() -> None:
    """`parse_final_directive` parses quoted strings containing `)` inside list `[` and dict `{` literals."""
    assert parse_final_directive("FINAL(['a ) b'])") == ("FINAL", "['a ) b']")
    assert parse_final_directive("FINAL({'k': 'a ) b'})") == ("FINAL", "{'k': 'a ) b'}")
    assert parse_final_directive('FINAL({"k": "x ) y"})') == ("FINAL", '{"k": "x ) y"}')


def test_sandbox_multithreaded_concurrent_execution_isolation() -> None:
    """Parallel `REPLSandbox.execute` threads sharing proxies/builtins never leak `_ACTIVE_TICK_LOCAL` or corrupt state."""
    from concurrent.futures import ThreadPoolExecutor

    def _worker(idx: int) -> tuple[int, bool, Any, str | None]:
        sb = REPLSandbox(
            f"asset=MTR-{idx:03d};val={idx * 10}",
            timeout_s=0.05 if idx % 3 == 0 else 2.0,
            max_loop_steps=150 if idx % 3 == 0 else 50_000,
        )
        if idx % 3 == 0:
            # Intentionally hit loop step limit in parallel with healthy workers
            res = sb.execute("while True:\n    pass")
            return idx, res.ok, None, res.error
        res = sb.execute(
            "import re, json, math, statistics\n"
            "m = re.search(r'asset=(MTR-\\d+);val=(\\d+)', context)\n"
            "vals = [int(m.group(2)) + k for k in range(5)]\n"
            "out = json.dumps({'asset': m.group(1), 'mean': statistics.mean(vals), 'comb': math.comb(6, 2)})\n"
        )
        _, out_val = sb.get_var("out")
        return idx, res.ok, out_val, res.error

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(18)))

    for idx, ok, out_val, err in results:
        if idx % 3 == 0:
            assert ok is False
            assert err is not None and "loop step" in err.lower()
        else:
            assert ok is True, err
            parsed = json.loads(out_val)
            assert parsed["asset"] == f"MTR-{idx:03d}"
            assert parsed["mean"] == float(idx * 10 + 2)
            assert parsed["comb"] == 15

    # Main thread execution remains completely isolated after concurrent worker aborts
    main_sb = REPLSandbox("clean")
    res_main = main_sb.execute("x = sum(range(10))")
    assert res_main.ok is True
    assert main_sb.get_var("x") == (True, 45)


def test_sandbox_int_construction_to_bytes_sub_floordiv_and_divmod() -> None:
    """Sandbox bounds `int(...)`, `int.to_bytes`, `Sub`, `FloorDiv`, and `divmod` while keeping `isinstance` compatible."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=5000)

    bombs = (
        "x = int('f' * 2_000_000, 16)",
        "x = int('1' * 2_000_000, 2)",
        "x = int('9' * 4300)",
        "x = int('9' * 1234)",
        "int.evil = 1",
        "b = (1).to_bytes(200_000_000, 'big')",
        "b = int.to_bytes(1, 50_000_000, 'big')",
        "tb = int.to_bytes\nb = tb(1, 50_000_000, 'big')",
        "b = (1).to_bytes(-1, 'big')",
        "x = 1 << 1024\nfor _ in range(10000):\n    x = x - (-x)",
        "x = 1 << 1024\nfor _ in range(10000):\n    x -= -x",
        "a = [1 << 1024]\nfor _ in range(10000):\n    a[0] -= -a[0]",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Bomb unexpectedly succeeded: {bomb}"

    sb_huge = REPLSandbox(1 << 10_000, timeout_s=0.3, max_loop_steps=500)
    for op_code in (
        "divmod(context, 3)",
        "x = context // 3",
        "x = context\nx //= 3",
        "x = context - 1",
        "x = int(context)",
    ):
        res_huge = sb_huge.execute(op_code)
        assert res_huge.ok is False, f"Oversized context op succeeded: {op_code}"

    res_ok = sb.execute(
        "ok_types = (\n"
        "    isinstance(42, int)\n"
        "    and isinstance(b'x', bytes)\n"
        "    and isinstance(42, (str, int))\n"
        "    and isinstance(b'x', (bytes, str))\n"
        ")\n"
        "vals = (int(), int(42), int('42'), int('ff', 16), int('0xff', 0))\n"
        "b_inst = (1).to_bytes(4, 'big')\n"
        "b_unb = int.to_bytes(1, 4, 'big')\n"
        "i_from = int.from_bytes(b'\\x01\\x00', 'big')\n"
        "sub_v = 10 - 3\n"
        "x = 10\nx -= 3\n"
        "fd_v = 17 // 5\n"
        "y = 17\ny //= 5\n"
        "q, r = divmod(17, 5)\n"
        "s = {1, 2, 3}\ns -= {2}\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_types") == (True, True)
    assert sb.get_var("vals") == (True, (0, 42, 42, 255, 255))
    assert sb.get_var("b_inst") == (True, b"\x00\x00\x00\x01")
    assert sb.get_var("b_unb") == (True, b"\x00\x00\x00\x01")
    assert sb.get_var("i_from") == (True, 256)
    assert sb.get_var("sub_v") == (True, 7)
    assert sb.get_var("x") == (True, 7)
    assert sb.get_var("fd_v") == (True, 3)
    assert sb.get_var("y") == (True, 3)
    assert sb.get_var("q") == (True, 3)
    assert sb.get_var("r") == (True, 2)
    assert sb.get_var("s") == (True, {1, 3})


def test_sandbox_output_allocations_re_sub_json_dumps_starred_call_ascii_repr_encode() -> None:
    """Sandbox enforces `_MAX_ALLOC_LEN` on `re.sub`/`subn`, `json.dumps`, `*args` calls, `ascii`/`repr`, and `str.encode`."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=5000)

    bombs = (
        "import re\nre.sub('a', 'b' * 50, 'a' * 2_000_000)",
        "import re\nre.subn('a', 'b' * 50, 'a' * 2_000_000)",
        "import re\np = re.compile('a')\np.sub('b' * 50, 'a' * 2_000_000)",
        "import re\nre.sub('a', lambda m: 'b' * 50, 'a' * 2_000_000)",
        "import re\nre.sub('(a)', r'\\1' * 50, 'a' * 2_000_000)",
        "import json\njson.dumps(['a' * 100] * 1_000_000)",
        "import json\njson.dumps('\\x00' * 2_000_000)",
        "import json\njson.dumps('\\x00' * 400_000)",
        "import json\njson.dumps({'a': [1, 2]}, indent=100_000)",
        "a = [1] * 2_000_000\nmin(*a, *a, *a, *a, *a, *a, *a, *a, *a, *a)",
        "def f(*x):\n    return len(x)\na = [0] * 2_000_000\nf(*a, *a)",
        "ascii('\\U00010000' * 2_000_000)",
        "ascii('\\U00010000' * 300_000)",
        "repr('\\x00' * 2_000_000)",
        "repr('\\x00' * 600_000)",
        "repr(['a' * 100] * 1_000_000)",
        "('\\U00010000' * 2_000_000).encode('utf-32')",
        "str.encode('\\U00010000' * 2_000_000, 'utf-32')",
        "('a' * 1_500_000).encode('utf-16')",
        "('\\u0800' * 1_000_000).encode('utf-8')",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"Allocation bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Allocation bomb unexpectedly succeeded: {bomb}"

    res_ok = sb.execute(
        "import re, json\n"
        "s1 = re.sub('a', 'XX', 'aba')\n"
        "s2 = re.subn('a', 'XX', 'aba')\n"
        "s3 = re.compile('a').sub('XX', 'aba')\n"
        "j1 = json.dumps({'k': [1, 2]}, indent=2)\n"
        "a1 = ascii('hi')\n"
        "r1 = repr([1, 2])\n"
        "e1 = 'hi'.encode('utf-8')\n"
        "e2 = str.encode('hi', 'utf-16')\n"
        "m1 = min(*[3, 1], *[2, 4])\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("s1") == (True, "XXbXX")
    assert sb.get_var("s2") == (True, ("XXbXX", 2))
    assert sb.get_var("s3") == (True, "XXbXX")
    assert json.loads(sb.get_var("j1")[1]) == {"k": [1, 2]}
    assert sb.get_var("a1") == (True, "'hi'")
    assert sb.get_var("r1") == (True, "[1, 2]")
    assert sb.get_var("e1") == (True, b"hi")
    assert sb.get_var("e2") == (True, "hi".encode("utf-16"))
    assert sb.get_var("m1") == (True, 1)


def test_sandbox_redos_grouped_adjacent_two_adjacent_and_optional_chains() -> None:
    """Sandbox blocks 2-adjacent and grouped overlapping variable quantifiers and optional chains while keeping disjoint pairs."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    redos_snippets = (
        "import re\nre.search(r'" + "(a+)" * 12 + "b', 'a' * 35 + 'c')",
        "import re\nre.search(r'(a+)(a+)b', 'a' * 50_000 + 'c')",
        "import re\nre.search(r'((a+))((a+))b', 'a' * 50_000 + 'c')",
        "import re\nre.search(r'(a+|b+)(a+)b', 'a' * 50_000 + 'c')",
        "import re\nre.search(r'a*a*b', 'a' * 50_000 + 'c')",
        "import re\nre.search(r'a+a+b', 'a' * 50_000 + 'c')",
        "import re\nre.search(r'\\w*\\d+b', '1' * 50_000 + 'c')",
        "import re\nre.search(r'.*.*b', 'a' * 50_000 + 'c')",
        "import re\nre.search(r'a{1,50000}a{1,50000}b', 'a' * 50_000 + 'c')",
        "import re\nre.search('a?' * 28 + 'a' * 28 + 'b', 'a' * 28 + 'c')",
        "import re\nre.search('(a?)' * 28 + 'b', 'a' * 14 + 'c')",
        "import re\nre.search('a{0,1}' * 28 + 'b', 'a' * 14 + 'c')",
    )
    for snippet in redos_snippets:
        t0 = time.monotonic()
        res = sb.execute(snippet)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"ReDoS pattern took too long ({elapsed:.3f}s): {snippet}"
        assert res.ok is False, f"ReDoS pattern unexpectedly passed: {snippet}"

    res_ok = sb.execute(
        "import re\n"
        "ok_disjoint = bool(re.search(r'\\d*[a-z]+', '123abc'))\n"
        "ok_groups = bool(re.search(r'(\\d+)-(\\d+)-(\\d+)', '2026-11-27'))\n"
        "ok_mtr = bool(re.search(r'(MTR-\\d+)(\\s+)(\\d+)', 'MTR-101  42'))\n"
        "ok_alt = bool(re.search(r'(foo|bar)(baz|qux)', 'foobaz'))\n"
        "ok_opt = bool(re.search(r'^\\d{4}-\\d{2}-\\d{2}(?:[T ]\\d{2})?$', '2026-11-27T12'))\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_disjoint") == (True, True)
    assert sb.get_var("ok_groups") == (True, True)
    assert sb.get_var("ok_mtr") == (True, True)
    assert sb.get_var("ok_alt") == (True, True)
    assert sb.get_var("ok_opt") == (True, True)


def test_sandbox_redos_nullable_alternations_inner_nullable_and_alt_chains() -> None:
    """Sandbox blocks nullable-alternation chains, inner nullable-prefixed collisions, and overlapping alt chains."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    redos_snippets = (
        "import re\nre.search('(a|)' * 28 + 'a' * 28 + 'b', 'a' * 28 + 'c')",
        "import re\nre.search('(?:a|)' * 28 + 'a' * 28 + 'b', 'a' * 28 + 'c')",
        "import re\nre.search('(a?|b?)' * 28 + 'a' * 28 + 'b', 'a' * 28 + 'c')",
        "import re\nre.search(r'a+(?:b?a+)c', 'a' * 50_000 + 'd')",
        "import re\nre.search(r'a+(?:b*a+)c', 'a' * 50_000 + 'd')",
        "import re\nre.search('(a|aa)' * 38 + 'b', 'a' * 50 + 'c')",
        "import re\nre.search('(?:a|aa)' * 38 + 'b', 'a' * 50 + 'c')",
        "import re\nre.search('((a|aa))' * 38 + 'b', 'a' * 50 + 'c')",
    )
    for snippet in redos_snippets:
        t0 = time.monotonic()
        res = sb.execute(snippet)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"ReDoS pattern took too long ({elapsed:.3f}s): {snippet}"
        assert res.ok is False, f"ReDoS pattern unexpectedly passed: {snippet}"

    res_ok = sb.execute(
        "import re\n"
        "ok_disjoint = bool(re.search(r'\\d*[a-z]+', '123abc'))\n"
        "ok_iso = bool(re.search(r'^\\d{4}-\\d{2}-\\d{2}(?:[T ]\\d{2})?$', '2026-11-27T12'))\n"
        "ok_short_alt = bool(re.search(r'(a|aa)(a|aa)b', 'aaab'))\n"
        "ok_opt_alt = bool(re.search(r'(?:T| )?', 'T'))\n"
        "ok_sep = bool(re.search(r'(01|02)-(03|04)-(05|06)-(07|08)-(09|10)-(11|12)-(13|14)-(15|16)', '01-03-05-07-09-11-13-15'))\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_disjoint") == (True, True)
    assert sb.get_var("ok_iso") == (True, True)
    assert sb.get_var("ok_short_alt") == (True, True)
    assert sb.get_var("ok_opt_alt") == (True, True)
    assert sb.get_var("ok_sep") == (True, True)


def test_sandbox_str_print_depth_json_keys_format_re_sub_backref_and_hex() -> None:
    """Sandbox bounds `str`, `print`, container depth, JSON bigint keys, container formats, `re.sub` backrefs, and `hex`/`fromhex`."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_stdout_chars=400, max_loop_steps=100_000)

    bombs = (
        "x = ['a' * 100] * 1_000_000\nstr(x)",
        "a = ['x' * 1000] * 500_000\nstr(a)",
        "str.evil = 1",
        "x = ['a' * 100] * 1_000_000\nprint(x)",
        "s = 'x' * 2_000_000\nfor _ in range(100):\n    print(s)",
        "s = 'x' * 100_000\nfor _ in range(30):\n    print(s)",
        "d = ['\\U00010000' * 2_000_000] * 10\nfor _ in range(132):\n    d = [d]\nascii(d)",
        "d = ['\\x00' * 2_000_000] * 10\nfor _ in range(132):\n    d = [d]\nrepr(d)",
        "import json\nd = ['a' * 100] * 1_000_000\nfor _ in range(260):\n    d = [d]\njson.dumps(d)",
        "import json\nb = (1 << 1024) * (1 << 1024) * (1 << 1024) * (1 << 1020)\nd = {b + i: 1 for i in range(50_000)}\njson.dumps(d)",
        "a = ['x' * 1000] * 100_000\nf'{a}'",
        "a = ['x' * 1000] * 100_000\nformat(a)",
        "a = ['x' * 1000] * 100_000\n'%s' % [a]",
        "a = ['x' * 1000] * 100_000\n'%r' % [a]",
        "import re\nre.sub('(.*)', r'\\1' * 500, 'a' * 2_000_000)",
        "(b'\\x00' * 2_000_000).hex(':')",
        "bytes.hex(b'\\x00' * 2_000_000)",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.2, f"Allocation bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Allocation bomb unexpectedly succeeded: {bomb}"

    sb_hex = REPLSandbox("00" * 2_500_000, timeout_s=0.3)
    res_fromhex = sb_hex.execute("bytes.fromhex(context)")
    assert res_fromhex.ok is False

    res_print = sb.execute("print('X' * 5000)")
    assert res_print.ok is True, res_print.error
    assert res_print.truncated is True
    assert len(res_print.stdout) == 400

    res_ok = sb.execute(
        "import re\n"
        "ok_inst = isinstance('x', str) and isinstance('x', (int, str))\n"
        "ok_methods = (\n"
        "    str.join(',', ['a', 'b']) == 'a,b'\n"
        "    and str.encode('hi', 'utf-8') == b'hi'\n"
        "    and str.zfill('5', 3) == '005'\n"
        ")\n"
        "ok_str = str() == '' and str(b'hi', 'utf-8') == 'hi' and str(42) == '42'\n"
        "cyc = []\ncyc.append(cyc)\n"
        "ok_cyc = repr(cyc) == '[[...]]'\n"
        "ok_hex = (b'\\x01\\x02').hex(':') == '01:02' and bytes.fromhex('0102') == b'\\x01\\x02'\n"
        "ok_re = re.sub('(?P<k>a)', r'\\g<k>\\1', 'aba') == 'aabaa'\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_inst") == (True, True)
    assert sb.get_var("ok_methods") == (True, True)
    assert sb.get_var("ok_str") == (True, True)
    assert sb.get_var("ok_cyc") == (True, True)
    assert sb.get_var("ok_hex") == (True, True)
    assert sb.get_var("ok_re") == (True, True)


def test_sandbox_named_backref_redos_mapping_views_exceptions_and_alloc_guards() -> None:
    """Sandbox blocks `(?P=name)` ReDoS, `MappingView`/`BaseException` RSS bombs, `re.escape`, `bytes` kwargs, and 1x string-escape underestimates."""
    sb_re = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)
    named_redos = (
        r"import re; re.search(r'(?P<x>a)(?:(?P=x)|a)+b', 'a' * 35 + 'c')",
        r"import re; re.search(r'(?P<x>a+)(?P=x)+b', 'a' * 50_000 + 'c')",
        r"import re; re.search(r'(?P<x>a+)(?:b?(?P=x)+)c', 'a' * 50_000 + 'd')",
        "import re; re.search('(?P<x>a)' + '(?:(?P=x)|aa)' * 28 + 'b', 'a' * 50 + 'c')",
        r"import re; re.search(r'(?P<x>a)(?:(?P=x)+)+b', 'a' * 35 + 'c')",
    )
    for snippet in named_redos:
        t0 = time.monotonic()
        res = sb_re.execute(snippet)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"Named-backref ReDoS took too long ({elapsed:.3f}s): {snippet}"
        assert res.ok is False, f"Named-backref ReDoS unexpectedly passed: {snippet}"

    res_re_ok = sb_re.execute(
        "import re\n"
        "ok_backref = bool(re.search(r'(?P<tag>MTR-\\d+)-(?P=tag)', 'MTR-101-MTR-101'))\n"
        "no_match = bool(re.search(r'(?P<tag>MTR-\\d+)-(?P=tag)', 'MTR-101-MTR-202'))\n"
        "ok_esc = re.escape('MTR-101 (A)')\n"
        "ok_esc_plain = len(re.escape('a' * 1_500_000))\n"
    )
    assert res_re_ok.ok is True, res_re_ok.error
    assert sb_re.get_var("ok_backref") == (True, True)
    assert sb_re.get_var("no_match") == (True, False)
    assert sb_re.get_var("ok_esc") == (True, r"MTR\-101\ \(A\)")
    assert sb_re.get_var("ok_esc_plain") == (True, 1_500_000)

    sb = REPLSandbox("ctx", timeout_s=0.5, max_stdout_chars=400, max_loop_steps=100_000)
    alloc_bombs = (
        "d = dict(enumerate(['x' * 1000] * 500_000)); str(d.values())",
        "d = dict(enumerate(['x' * 1000] * 500_000)); repr(d.values())",
        "d = dict(enumerate(['x' * 1000] * 500_000)); ascii(d.values())",
        "d = dict(enumerate(['x' * 1000] * 500_000)); format(d.values())",
        "d = dict(enumerate(['x' * 1000] * 500_000)); f'{d.values()}'",
        "d = dict(enumerate(['x' * 1000] * 500_000)); '%s' % d.values()",
        "d = dict(enumerate(['x' * 1000] * 500_000)); print(d.values())",
        "d = dict(enumerate(['x' * 1000] * 500_000)); str(d.items())",
        "d = {'x' * 1000 + str(i): i for i in range(5000)}; str(d.keys())",
        "import json; d = dict(enumerate(['x' * 1000] * 500_000)); json.dumps(d.values(), default=str)",
        "e = ValueError(['x' * 1000] * 500_000); repr(e)",
        "e = ValueError(['x' * 1000] * 500_000); str(e)",
        "e = ValueError(['x' * 1000] * 500_000); ascii(e)",
        "e = ValueError(['x' * 1000] * 500_000); format(e)",
        "e = ValueError(['x' * 1000] * 500_000); f'{e}'",
        "e = ValueError(['x' * 1000] * 500_000); '%s' % e",
        "e = ValueError(['x' * 1000] * 500_000); print(e)",
        "import json; e = ValueError(['x' * 1000] * 500_000); json.dumps(e, default=str)",
        "import re; re.escape('[' * 5_000_000)",
        "import re; re.escape('[' * 1_500_000)",
        "import re; re.escape(b'[' * 1_500_000)",
        "bytes('x' * 1_000_000, encoding='utf-32')",
        "bytes(source='x' * 1_500_000, encoding='utf-16')",
        "bytes('\\U00010000' * 600_000, encoding='utf-8')",
        "bytes('\\U00010000' * 300_000, encoding='ascii', errors='backslashreplace')",
        "import json; d = ['\\U00010000' * 100] * 19_000; json.dumps(d)",
        "d = ['\\U00010000' * 100] * 19_000; ascii(d)",
        "d = [b'\\x00' * 100] * 19_000; repr(d)",
    )
    for bomb in alloc_bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"Allocation bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Allocation bomb unexpectedly succeeded: {bomb}"

    sb_ctx_bytes = REPLSandbox("x" * 10_000_000, timeout_s=0.3)
    res_ctx_bytes = sb_ctx_bytes.execute("bytes(context, encoding='utf-32')")
    assert res_ctx_bytes.ok is False

    res_ok = sb.execute(
        "import json\n"
        "d = {'a': 1, 'b': 2}\n"
        "ok_views = (\n"
        "    '1' in str(d.values())\n"
        "    and 'a' in repr(d.keys())\n"
        "    and 'b' in ascii(d.items())\n"
        "    and '1' in json.dumps(d.values(), default=str)\n"
        ")\n"
        "cyc_d = {}\n"
        "cyc_d['v'] = cyc_d.values()\n"
        "ok_cyc_d = '...' in repr(cyc_d)\n"
        "e = ValueError('bad_meter')\n"
        "ok_exc = 'bad_meter' in str(e) and 'ValueError' in repr(e) and 'bad_meter' in json.dumps(e, default=str)\n"
        "ok_bytes = bytes('abc', encoding='utf-8') == b'abc' and bytes(source=b'xy') == b'xy'\n"
        "ok_json_nonascii = len(json.dumps(['\\U00010000' * 100] * 19_000, ensure_ascii=False)) < 2_000_000\n"
        "ok_repr_nonascii = len(repr(['\\U00010000' * 100] * 19_000)) < 2_000_000\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_views") == (True, True)
    assert sb.get_var("ok_cyc_d") == (True, True)
    assert sb.get_var("ok_exc") == (True, True)
    assert sb.get_var("ok_bytes") == (True, True)
    assert sb.get_var("ok_json_nonascii") == (True, True)
    assert sb.get_var("ok_repr_nonascii") == (True, True)


def test_sandbox_blocks_slice_repr_bombs_and_encode_expanding_errors() -> None:
    """Sandbox blocks `slice(...)` representation bombs across all channels and expanding `str.encode` error handlers on `ascii`/`latin-1`."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_stdout_chars=400, max_loop_steps=100_000)

    bombs = (
        "s = slice(['x' * 1000] * 500_000); str(s)",
        "s = slice(['x' * 1000] * 500_000); repr(s)",
        "s = slice(['x' * 1000] * 500_000); ascii(s)",
        "s = slice(['x' * 1000] * 500_000); format(s)",
        "s = slice(['x' * 1000] * 500_000); f'{s}'",
        "s = slice(['x' * 1000] * 500_000); '%s' % s",
        "s = slice(['x' * 1000] * 500_000); print(s)",
        "import json; s = slice(['x' * 1000] * 500_000); json.dumps(s, default=str)",
        "import json; s = slice(1, slice(['x' * 1000] * 500_000)); json.dumps([s], default=str)",
        "s = '\\uFDFD' * 2_000_000; s.encode('ascii', 'namereplace')",
        "s = '\\uFDFD' * 2_000_000; s.encode('latin-1', 'xmlcharrefreplace')",
        "s = '\\uFDFD' * 2_000_000; s.encode('ascii', 'backslashreplace')",
        "s = '\\uFDFD' * 2_000_000; str.encode(s, 'ascii', errors='namereplace')",
    )
    for bomb in bombs:
        t0 = time.monotonic()
        res = sb.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Bomb unexpectedly succeeded: {bomb}"

    res_ok = sb.execute(
        "s_repr = repr(slice(1, 10, 2))\n"
        "cyc = []; cyc.append(slice(cyc))\n"
        "s_cyc = repr(cyc)\n"
        "enc_name = '\\uFDFD'.encode('ascii', 'namereplace')\n"
        "enc_lat = '\\xff'.encode('latin-1', 'namereplace')\n"
        "enc_ascii = ('a' * 100_000).encode('ascii', 'namereplace')\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("s_repr") == (True, "slice(1, 10, 2)")
    assert sb.get_var("s_cyc") == (True, "[slice(None, [...], None)]")
    assert sb.get_var("enc_name") == (True, "\uFDFD".encode("ascii", "namereplace"))
    assert sb.get_var("enc_lat") == (True, b"\xff")
    assert sb.get_var("enc_ascii") == (True, b"a" * 100_000)


def test_sandbox_blocks_two_digit_backref_redos_and_bounded_re_findall_split() -> None:
    """Sandbox blocks 2-digit `\\10`–`\\99` ReDoS and bounds `re.findall`, `re.split`, and `re.Pattern.{findall,split}`."""
    sb = REPLSandbox("ctx", timeout_s=0.3, max_loop_steps=500)

    redos_snippets = (
        r"import re; re.search(r'(a)(b)(c)(d)(e)(f)(g)(h)(i)(j+)\10+b', 'abcdefghij' + 'j' * 150_000 + 'c')",
        r"import re; re.search(r'(a)(a)(a)(a)(a)(a)(a)(a)(a)(a+)\10+b', 'a' * 50_000 + 'c')",
        r"import re; re.search(r'(a)(a)(a)(a)(a)(a)(a)(a)(a)(a+)(?:b?\10+)c', 'a' * 50_000 + 'd')",
        r"import re; re.search(r'(a)(b)(c)(d)(e)(f)(g)(h)(i)(a)(?:\10|a)+b', 'a' * 35 + 'c')",
        r"import re; re.search(r'(a)(b)(c)(d)(e)(f)(g)(h)(i)(A+)\101+b', 'abcdefghi' + 'A' * 50_000 + 'c')",
    )
    for snippet in redos_snippets:
        t0 = time.monotonic()
        res = sb.execute(snippet)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"2-digit backref ReDoS took too long ({elapsed:.3f}s): {snippet}"
        assert res.ok is False, f"2-digit backref ReDoS unexpectedly passed: {snippet}"

    sb_alloc = REPLSandbox("a" * 200_000, timeout_s=0.3, max_loop_steps=500)
    re_alloc_bombs = (
        r"import re; re.findall(r'(?=(.{1000}))', context)",
        r"import re; re.split(r'(?=(.{1000}))', context)",
        r"import re; re.compile(r'(?=(.{1000}))').findall(context)",
        r"import re; re.compile(r'(?=(.{1000}))').split(context)",
        r"import re; p = re.compile(r'(?=(.{1000}))'); re.Pattern.findall(p, context)",
        r"import re; p = re.compile(r'(?=(.{1000}))'); re.Pattern.split(p, context)",
        r"import re; p = re.compile(r'(?=(.{1000}))'); fn = p.findall; fn(context)",
        r"import re; p = re.compile(r'(?=(.{1000}))'); fn = p.split; fn(context)",
    )
    for bomb in re_alloc_bombs:
        t0 = time.monotonic()
        res = sb_alloc.execute(bomb)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05, f"Regex allocation bomb took too long ({elapsed:.3f}s): {bomb}"
        assert res.ok is False, f"Regex allocation bomb unexpectedly succeeded: {bomb}"

    res_ok = sb.execute(
        "import re\n"
        "ok_backref10 = re.search(r'(a)(a)(a)(a)(a)(a)(a)(a)(a)(b+)-\\10', 'aaaaaaaaabbb-bbb').group(0)\n"
        "ok_octal101 = bool(re.search(r'^\\101+$', 'AAA'))\n"
        "ok_fa0 = re.findall(r'\\d+', 'a1b22c333')\n"
        "ok_fa1 = re.findall(r'a(\\d)?', 'a a1')\n"
        "ok_fa2 = re.findall(r'(a)(\\d)?', 'a a1')\n"
        "ok_fa_bytes = re.findall(rb'(a)(\\d)?', b'a a1')\n"
        "ok_fa_pos = re.compile(r'\\d+').findall('12 34 56', pos=3, endpos=5)\n"
        "ok_sp0 = re.split(r',+', 'a,,b,c')\n"
        "ok_sp_grp = re.split(r'(,+)', 'a,,b,c')\n"
        "ok_sp_max = re.split(r',', 'a,b,c', maxsplit=1)\n"
        "ok_sp_pat = re.compile(r'[,;]+').split('a,b;c,d', 2)\n"
        "ok_str_sp = 'a,b,c'.split(',')\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_backref10") == (True, "aaaaaaaaabbb-bbb")
    assert sb.get_var("ok_octal101") == (True, True)
    assert sb.get_var("ok_fa0") == (True, ["1", "22", "333"])
    assert sb.get_var("ok_fa1") == (True, ["", "1"])
    assert sb.get_var("ok_fa2") == (True, [("a", ""), ("a", "1")])
    assert sb.get_var("ok_fa_bytes") == (True, [(b"a", b""), (b"a", b"1")])
    assert sb.get_var("ok_fa_pos") == (True, ["34"])
    assert sb.get_var("ok_sp0") == (True, ["a", "b", "c"])
    assert sb.get_var("ok_sp_grp") == (True, ["a", ",,", "b", ",", "c"])
    assert sb.get_var("ok_sp_max") == (True, ["a", "b,c"])
    assert sb.get_var("ok_sp_pat") == (True, ["a", "b", "c,d"])
    assert sb.get_var("ok_str_sp") == (True, ["a", "b", "c"])


def test_sandbox_guards_re_match_expand_and_re_sub_backref_precheck() -> None:
    """Sandbox bounds `re.Match.expand` (bound/unbound/saved) and enforces `re.sub`/`re.subn` backref pre-checks."""
    sb_500k = REPLSandbox("a" * 500_000, timeout_s=0.5, max_loop_steps=500)
    sb_2m = REPLSandbox("a" * 2_000_000, timeout_s=0.5, max_loop_steps=500)
    sb_999k = REPLSandbox("a" * 999_999, timeout_s=0.5, max_loop_steps=500)

    expand_bombs = (
        (sb_500k, r"import re; m = re.search(r'(.+)', context); m.expand(r'\1' * 500)"),
        (sb_500k, r"import re; m = re.search(r'(.+)', context); re.Match.expand(m, r'\1' * 500)"),
        (sb_500k, r"import re; m = re.search(r'(.+)', context); f = re.Match.expand; f(m, r'\1' * 500)"),
        (sb_2m, r"import re; m = re.search(r'(.+)', context); f = m.expand; f(r'\1' * 100)"),
        (sb_2m, r"import re; m = re.search(r'(?P<x>.+)', context); m.expand(template=r'\g<x>' * 100)"),
        (sb_500k, r"import re; b = b'a' * 500_000; m = re.search(rb'(.+)', b); m.expand(rb'\1' * 500)"),
    )
    for sb_case, code in expand_bombs:
        t0 = time.monotonic()
        res = sb_case.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"re.Match.expand bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"re.Match.expand bomb succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    sub_backref_bombs = (
        (sb_500k, r"import re; re.sub(r'(?=(.{1000}))', r'\1', context)"),
        (sb_500k, r"import re; re.subn(r'(?=(.{1000}))', r'\1', context)"),
        (sb_500k, r"import re; re.sub(r'(?=(.{1000}))', r'\g<1>', context[:300_000])"),
        (sb_999k, r"import re; re.sub(r'(?=(.{1000}))', r'\1', context)"),
        (sb_999k, r"import re; re.compile(r'(?=(.{1000}))').sub(r'\1', context)"),
        (sb_999k, r"import re; p = re.compile(r'(?=(.{1000}))'); re.Pattern.subn(p, r'\1', context)"),
        (sb_500k, r"import re; p = re.compile(r'(?=(.{1000}))'); fn = p.sub; fn(r'\1', context)"),
        (sb_500k, r"import re; b = b'a' * 500_000; re.sub(rb'(?=(.{1000}))', rb'\1', b)"),
    )
    for sb_case, code in sub_backref_bombs:
        t0 = time.monotonic()
        res = sb_case.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"re.sub backref bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"re.sub backref bomb succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    sb_ok = REPLSandbox("hello", timeout_s=0.5, max_loop_steps=500)
    res_ok = sb_ok.execute(
        "import re\n"
        "m = re.search(r'(?P<x>h)(e)(l)(l)(o)(z)?', context)\n"
        "ok_exp1 = m.expand(r'<\\1|\\g<x>|\\6>')\n"
        "m10 = re.search(r'(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)', 'abcdefghij')\n"
        "ok_exp10 = m10.expand(template=r'<\\10>')\n"
        "mb = re.search(rb'(?P<k>ab)(c)?', b'ab')\n"
        "ok_exp_bytes = mb.expand(rb'<\\g<k>|\\2>')\n"
        "ok_sub_basic = re.sub(r'(\\w+)', r'[\\1]', 'a b')\n"
        "ok_sub_100k = len(re.sub(r'(a+)', r'\\1', 'a' * 100_000))\n"
        "ok_sub_count1 = len(re.sub(r'(?=(.{1000}))', r'\\1', 'a' * 500_000, count=1))\n"
        "ok_subn_basic = re.subn(r'(a)', r'\\1\\1', 'aba')\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb_ok.get_var("ok_exp1") == (True, "<h|h|>")
    assert sb_ok.get_var("ok_exp10") == (True, "<j>")
    assert sb_ok.get_var("ok_exp_bytes") == (True, b"<ab|>")
    assert sb_ok.get_var("ok_sub_basic") == (True, "[a] [b]")
    assert sb_ok.get_var("ok_sub_100k") == (True, 100_000)
    assert sb_ok.get_var("ok_sub_count1") == (True, 501_000)
    assert sb_ok.get_var("ok_subn_basic") == (True, ("aabaa", 2))

    res_bad_grp = sb_ok.execute(r"import re; m = re.search(r'(a)', 'a'); m.expand(r'\g<nope>')")
    assert res_bad_grp.ok is False and res_bad_grp.error is not None and "IndexError" in res_bad_grp.error


def test_sandbox_guards_bytes_and_bytearray_decode() -> None:
    """Sandbox bounds expanding `bytes.decode` and `bytearray.decode` error handlers while preserving valid decodes."""
    from etp_measurement.rlm.sandbox import _rlm_method_call

    sb = REPLSandbox("ctx", timeout_s=1.0, max_loop_steps=500)
    decode_bombs = (
        "b = b'\\xff' * 2_000_000; b.decode('ascii', 'backslashreplace')",
        "b = b'\\xff' * 600_000; b.decode(encoding='utf-8', errors='backslashreplace')",
        "b = b'\\xff' * 2_000_000; bytes.decode(b, 'ascii', 'backslashreplace')",
        "b = b'\\xff' * 2_000_000; f = b.decode; f('ascii', 'backslashreplace')",
        "b = b'\\xff' * 2_000_000; f = bytes.decode; f(b, 'ascii', 'backslashreplace')",
        "b = b'\\x00\\xd8' * 500_000; b.decode('utf-16', 'backslashreplace')",
    )
    for code in decode_bombs:
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"bytes.decode bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"bytes.decode bomb succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    sb_ba_bomb = REPLSandbox(bytearray(b"\xff" * 2_000_000), timeout_s=1.0, max_loop_steps=500)
    res_ba_1 = sb_ba_bomb.execute("context.decode('ascii', 'backslashreplace')")
    res_ba_2 = sb_ba_bomb.execute("f = context.decode; f('ascii', 'backslashreplace')")
    assert res_ba_1.ok is False and res_ba_1.error is not None and "SandboxSecurityError" in res_ba_1.error
    assert res_ba_2.ok is False and res_ba_2.error is not None and "SandboxSecurityError" in res_ba_2.error

    with pytest.raises(SandboxSecurityError):
        _rlm_method_call(bytearray, "decode", bytearray(b"\xff" * 600_000), "ascii", "backslashreplace")

    res_ok = sb.execute(
        "ok_1m_ascii = len((b'a' * 1_000_000).decode('utf-8', 'backslashreplace'))\n"
        "ok_500k_ff = len((b'\\xff' * 500_000).decode('ascii', 'backslashreplace'))\n"
        "ok_latin1 = len((b'\\xff' * 2_000_000).decode('latin-1', 'backslashreplace'))\n"
        "ok_basic = b'abc'.decode('utf-8')\n"
        "ok_unbound = bytes.decode(b'xy', encoding='utf-8')\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_1m_ascii") == (True, 1_000_000)
    assert sb.get_var("ok_500k_ff") == (True, 2_000_000)
    assert sb.get_var("ok_latin1") == (True, 2_000_000)
    assert sb.get_var("ok_basic") == (True, "abc")
    assert sb.get_var("ok_unbound") == (True, "xy")

    sb_ba_ok = REPLSandbox(bytearray(b"abc"), timeout_s=0.5, max_loop_steps=500)
    res_ba_ok = sb_ba_ok.execute("out = context.decode('utf-8')")
    assert res_ba_ok.ok is True, res_ba_ok.error
    assert sb_ba_ok.get_var("out") == (True, "abc")

    res_bad_kw = sb.execute("b'a'.decode(foo='bar')")
    assert res_bad_kw.ok is False and res_bad_kw.error is not None and "TypeError" in res_bad_kw.error


def test_sandbox_blocks_omitted_lower_quantifier_redos() -> None:
    """Sandbox blocks `{,n}` and `{,}` ReDoS patterns while preserving valid omitted-lower-bound regexes."""
    sb = REPLSandbox("a" * 30, timeout_s=0.5, max_loop_steps=500)
    redos_patterns = (
        r"import re; re.search(r'(?:a|a){,30}b', context)",
        r"import re; re.search(r'(?:a|a){,}b', context)",
        r"import re; re.search(r'(a+){,25}b', context)",
        r"import re; re.search(r'a{,50000}a{,50000}b', 'a' * 50_000)",
        r"import re; re.search(r'(?:a|a){,30}?b', context)",
        r"import re; re.search(r'(?=(?:a|a){,30}b)', context)",
        "import re; re.search('a{,2}' * 16 + 'b', context)",
        "import re; re.search('(?:a){,2}' * 16 + 'b', context)",
        r"import re; re.search(r'(?:a{,2}b|b)+c', 'b' * 30)",
    )
    for code in redos_patterns:
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Omitted-lower-bound ReDoS took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"Omitted-lower-bound ReDoS succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    res_ok = sb.execute(
        "import re\n"
        "ok_bounded = re.search(r'a{,3}', 'aaa').group(0)\n"
        "ok_unbounded = re.search(r'a{,}', 'aaa').group(0)\n"
        "ok_one = re.search(r'a{,1}b', 'ab').group(0)\n"
        "ok_zero = re.search(r'a{,0}b', 'b').group(0)\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb.get_var("ok_bounded") == (True, "aaa")
    assert sb.get_var("ok_unbounded") == (True, "aaa")
    assert sb.get_var("ok_one") == (True, "ab")
    assert sb.get_var("ok_zero") == (True, "b")


def test_sandbox_bounds_re_findall_multigroup_tuples_and_sub_literal() -> None:
    """Sandbox accounts for multi-group tuple slot overhead in `re.findall`/`Pattern.findall` and pre-checks `re.sub` growth."""
    sb_str = REPLSandbox("a" * 499_999, timeout_s=1.0, max_loop_steps=500)
    sb_bytes = REPLSandbox(b"a" * 499_999, timeout_s=1.0, max_loop_steps=500)
    findall_bombs = (
        (sb_str, "import re; re.findall(r'(?=a)' + '()' * 400, context)"),
        (sb_str, "import re; re.compile(r'(?=a)' + '()' * 400).findall(context)"),
        (sb_str, "import re; p = re.compile(r'(?=a)' + '()' * 400); re.Pattern.findall(p, context)"),
        (sb_bytes, "import re; re.findall(rb'(?=a)' + b'()' * 400, context)"),
    )
    for sb_case, code in findall_bombs:
        t0 = time.monotonic()
        res = sb_case.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.25, f"re.findall tuple bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"re.findall tuple bomb succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    sb_sub = REPLSandbox("a" * 900_000, timeout_s=1.0, max_loop_steps=100_000)
    t0 = time.monotonic()
    res_sub = sb_sub.execute(r"import re; re.sub(r'(?=a)', 'xx', context)")
    assert time.monotonic() - t0 < 1.0
    assert res_sub.ok is False and res_sub.error is not None
    assert "SandboxSecurityError" in res_sub.error
    assert "~2000002" in res_sub.error

    sb_ok = REPLSandbox("x=1 y=2", timeout_s=0.5, max_loop_steps=500)
    res_ok = sb_ok.execute(
        "import re\n"
        "ok_str = re.findall(r'(\\w+)=(\\d+)', context)\n"
        "ok_pat = re.compile(r'(\\w+):(\\d+)').findall('a:1 b:2')\n"
        "ok_bytes = re.findall(rb'(\\w+)=(\\d+)', b'x=1 y=2')\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb_ok.get_var("ok_str") == (True, [("x", "1"), ("y", "2")])
    assert sb_ok.get_var("ok_pat") == (True, [("a", "1"), ("b", "2")])
    assert sb_ok.get_var("ok_bytes") == (True, [(b"x", b"1"), (b"y", b"2")])


def test_sandbox_guards_bytearray_utf16_utf32_decode() -> None:
    """Sandbox handles `bytearray.decode('utf-16'/'utf-32')` >2M valid decodes and blocks `backslashreplace` expansion."""
    valid_cases = (
        (bytearray(b"a\x00" * 1_000_001), "out = len(context.decode('utf-16'))", 1_000_001),
        (bytearray(b"\xff\xfe" + b"a\x00" * 1_000_001), "out = len(context.decode('utf-16'))", 1_000_001),
        (bytearray(b"a\x00\x00\x00" * 500_001), "out = len(context.decode('utf-32'))", 500_001),
        (bytearray(b"\xff\xfe\x00\x00" + b"a\x00\x00\x00" * 500_001), "out = len(context.decode('utf-32'))", 500_001),
        (bytearray(b"\xff" * 600_000), "out = len(context.decode('utf-16', 'backslashreplace'))", 300_000),
    )
    for payload, code, expected_len in valid_cases:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        res = sb.execute(code)
        assert res.ok is True, f"Valid bytearray.decode failed: {code} -> {res.error}"
        assert sb.get_var("out") == (True, expected_len)

    blocked_cases = (
        (bytearray(b"\x00\xd8" * 500_000), "context.decode('utf-16', 'backslashreplace')"),
        (bytearray(b"\xff" * 600_000), "context.decode('utf-32', 'backslashreplace')"),
        (bytearray(b"\xff" * 600_000), "context.decode('utf-8', 'backslashreplace')"),
    )
    for payload, code in blocked_cases:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        res = sb.execute(code)
        assert res.ok is False, f"Expanding bytearray.decode succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error


def test_sandbox_decodes_regex_escapes_and_blocks_escape_redos() -> None:
    """Sandbox decodes `\\x`, `\\u`, `\\U`, `\\N`, class octals, and `[\\b]` to block escape-based ReDoS."""
    escape_redos_cases: tuple[tuple[str | bytes, str], ...] = (
        ("a" * 30, r"import re; re.search(r'(?:\x61|a)+b', context)"),
        ("a" * 30, r"import re; re.search(r'(?:[\x61]|a)+b', context)"),
        ("a" * 50_000, r"import re; re.search(r'\x61+a+b', context)"),
        ("a" * 50_000, r"import re; re.search(r'[\x61]+a+b', context)"),
        ("a" * 30, r"import re; re.search(r'(?:[\141]|a)+b', context)"),
        ("a" * 50_000, r"import re; re.search(r'[\141]+a+b', context)"),
        ("z" * 50_000, r"import re; re.search(r'[\x7a-\x7b]+z+c', context)"),
        ("\x0c" * 30, r"import re; re.search(r'(?:[\14]|\x0c)+b', context)"),
        ("A" * 30, r"import re; re.search(r'(?i)(?:\x61|a)+b', context)"),
        ("a" * 30, r"import re; re.search(r'(?:\u0061|a)+b', context)"),
        ("a" * 50_000, r"import re; re.search(r'\u0061+a+b', context)"),
        ("a" * 30, r"import re; re.search(r'(?:\N{LATIN SMALL LETTER A}|a)+b', context)"),
        ("a" * 50_000, r"import re; re.search(r'\N{LATIN SMALL LETTER A}+a+b', context)"),
        ("a" * 30, r"import re; re.search(r'(?:\U00000061|a)+b', context)"),
        (b"a" * 30, r"import re; re.search(rb'(?:\x61|a)+b', context)"),
        (b"a" * 50_000, r"import re; re.search(rb'\x61+a+b', context)"),
        ("\n" * 50_000, r"import re; re.search(r'[\x0a]+\n+b', context)"),
        ("\x08" * 30, r"import re; re.search(r'(?:[\b]|\x08)+z', context)"),
        ("\x00" * 50_000, r"import re; re.search(r'[\0]+\0+z', context)"),
        ("A" * 30, r"import re; p = re.compile(r'(?:\x61|a)+b', re.I); p.search(context)"),
        ("a" * 30, r"import re; re.sub(r'(?:\x61|a)+b', 'x', context)"),
        ("a" * 30, r"import re; re.compile(r'(?: \N{LATIN SMALL LETTER A} | a )+b', re.VERBOSE)"),
    )
    for payload, code in escape_redos_cases:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Escape ReDoS took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"Escape ReDoS unexpectedly succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    sb_ok = REPLSandbox("aaa", timeout_s=0.5, max_loop_steps=500)
    res_ok = sb_ok.execute(
        "import re\n"
        "ok_hex = re.search(r'\\x61+', context).group(0)\n"
        "ok_hex_cc = re.search(r'[\\x61]+', context).group(0)\n"
        "ok_oct_cc = re.search(r'[\\141]+', context).group(0)\n"
        "ok_u4 = re.search(r'\\u0061+', context).group(0)\n"
        "ok_U8 = re.search(r'\\U00000061+', context).group(0)\n"
        "ok_N = re.search(r'\\N{LATIN SMALL LETTER A}+', context).group(0)\n"
        "ok_N_verbose = re.compile(r'(?: \\N{LATIN SMALL LETTER A} | b )+', re.VERBOSE).search('ab').group(0)\n"
        "ok_disjoint_case = re.search(r'(?:\\x61|A)+', 'aA').group(0)\n"
        "ok_oct_range = re.search(r'[\\141-\\142]+', 'ab').group(0)\n"
        "ok_bs_cc = re.search(r'(?:[\\b]|a)+', '\\x08a').group(0)\n"
        "ok_bytes_hex = re.search(rb'\\x61+', b'aaa').group(0)\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb_ok.get_var("ok_hex") == (True, "aaa")
    assert sb_ok.get_var("ok_hex_cc") == (True, "aaa")
    assert sb_ok.get_var("ok_oct_cc") == (True, "aaa")
    assert sb_ok.get_var("ok_u4") == (True, "aaa")
    assert sb_ok.get_var("ok_U8") == (True, "aaa")
    assert sb_ok.get_var("ok_N") == (True, "aaa")
    assert sb_ok.get_var("ok_N_verbose") == (True, "ab")
    assert sb_ok.get_var("ok_disjoint_case") == (True, "aA")
    assert sb_ok.get_var("ok_oct_range") == (True, "ab")
    assert sb_ok.get_var("ok_bs_cc") == (True, "\x08a")
    assert sb_ok.get_var("ok_bytes_hex") == (True, b"aaa")

    invalid_escape_cases = (
        r"import re; re.search(r'\N{NO_SUCH_NAME}+', context)",
        r"import re; re.search(r'\U00110000+', context)",
        r"import re; re.search(r'[\400]+', context)",
        r"import re; re.search(rb'\u0061+', b'aaa')",
    )
    for code in invalid_escape_cases:
        res_err = sb_ok.execute(code)
        assert res_err.ok is False, f"Invalid regex escape succeeded: {code}"
        assert res_err.error is not None and "_SandboxReError" in res_err.error


def test_sandbox_blocks_u0130_ignorecase_redos_json_generator_separators_and_scanner() -> None:
    """Sandbox blocks `U+0130` `IGNORECASE` ReDoS, `json.dumps` generator `separators` bypass, and `re.Pattern.scanner`."""
    u0130_redos_cases: tuple[tuple[str, str], ...] = (
        ("i" * 50_000, r"import re; re.search(r'(?i)\u0130+i+b', context)"),
        ("I" * 50_000, r"import re; re.search(r'(?i)\u0130+I+b', context)"),
        ("i" * 50_000, r"import re; re.search(r'(?i)[\u0130]+[i]+b', context)"),
        (
            "i" * 50_000,
            r"import re; re.search(r'(?i)\N{LATIN CAPITAL LETTER I WITH DOT ABOVE}+i+b', context)",
        ),
        ("i" * 50_000, r"import re; re.search(r'\u0130+i+b', context, re.I)"),
        ("i" * 40, r"import re; re.search(r'(?i)(?:\u0130\u0130|i)+b', context)"),
        ("\u0131" * 50_000, r"import re; re.search(r'(?i)\u0130+\u0131+b', context)"),
    )
    for payload, code in u0130_redos_cases:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"U+0130 ReDoS took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"U+0130 ReDoS unexpectedly succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    sb_pos = REPLSandbox("iii", timeout_s=0.5, max_loop_steps=500)
    res_u0130_ok = sb_pos.execute(
        "import re\n"
        "ok_u0130 = re.search(r'(?i)\\u0130+', context).group(0)\n"
        "ok_gen_sep = json_out = None\n"
    )
    assert res_u0130_ok.ok is True, res_u0130_ok.error
    assert sb_pos.get_var("ok_u0130") == (True, "iii")

    # json.dumps generator separators bombs & CPython error preservation
    json_sep_bombs = (
        "import json; json.dumps(list(range(2000)), separators=(x for x in [',' * 500_000, ':' * 500_000]))",
        "import json; json.dumps(list(range(200_000)), separators=('.' * 16, ':' * 16))",
        "import json; json.dumps(list(range(200_000)), separators=(x for x in ['.' * 16, ':' * 16]))",
    )
    for code in json_sep_bombs:
        t0 = time.monotonic()
        res = sb_pos.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.15, f"json.dumps separator bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False and res.error is not None and "SandboxSecurityError" in res.error

    # Oversized / bad-length / non-str generator separators preserve CPython errors without full iteration
    res_gen_large = sb_pos.execute(
        "import json; json.dumps([1, 2], separators=(',' for _ in range(1_000_000)))"
    )
    assert res_gen_large.ok is False and res_gen_large.error is not None and "ValueError" in res_gen_large.error

    for bad_gen_code, exc_name in (
        ("import json; json.dumps([1, 2], separators=(x for x in [',']))", "ValueError"),
        ("import json; json.dumps([1, 2], separators=(x for x in [',', ':', '!']))", "ValueError"),
        ("import json; json.dumps([1, 2], separators=(x for x in [1, 2]))", "TypeError"),
    ):
        res_bad = sb_pos.execute(bad_gen_code)
        assert res_bad.ok is False and res_bad.error is not None and exc_name in res_bad.error

    res_json_ok = sb_pos.execute(
        "import json\n"
        "out_gen = json.dumps({'a': [1, 2]}, separators=(x for x in [',', ':']))\n"
    )
    assert res_json_ok.ok is True, res_json_ok.error
    assert sb_pos.get_var("out_gen") == (True, '{"a":[1,2]}')

    # re.Pattern.scanner blocked
    res_scanner = sb_pos.execute("import re; re.compile(r'a').scanner('aaa')")
    assert res_scanner.ok is False and res_scanner.error is not None and "SandboxSecurityError" in res_scanner.error


def test_sandbox_guards_str_case_expansion_and_split_splitlines_rsplit() -> None:
    """Sandbox bounds `str` case-expansion methods and `str`/`bytes`/`bytearray` `splitlines`/`split`/`rsplit`."""
    from etp_measurement.rlm.sandbox import _rlm_method_call

    case_bombs: tuple[tuple[str, str], ...] = (
        ("\ufb03" * 2_000_000, "context.upper()"),
        ("\ufb03" * 2_000_000, "context.casefold()"),
        ("\ufb03" * 2_000_000, "context.swapcase()"),
        ("\u0130" * 2_000_000, "context.lower()"),
        (" \ufb03" * 1_000_000, "context.title()"),
        ("\u0130" * 2_000_000, "context.capitalize()"),
        ("\ufb03" * 2_000_000, "str.upper(context)"),
        ("\ufb03" * 2_000_000, "fn = context.casefold; fn()"),
        ("\ufb03" * 2_000_000, "fn = str.upper; fn(context)"),
    )
    for payload, code in case_bombs:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Case-expansion bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False and res.error is not None and "SandboxSecurityError" in res.error

    sb_ascii = REPLSandbox("a" * 2_000_000, timeout_s=1.0, max_loop_steps=500)
    res_ascii_ok = sb_ascii.execute(
        "n_up = len(context.upper())\n"
        "n_lo = len(str.lower('ABC'))\n"
        "ok_cf = 'SS' == 'ß'.upper() and 'ss' == 'ß'.casefold()\n"
        "ok_sw = 'AbC'.swapcase() == 'aBc' and 'hello world'.title() == 'Hello World' and 'hello'.capitalize() == 'Hello'\n"
    )
    assert res_ascii_ok.ok is True, res_ascii_ok.error
    assert sb_ascii.get_var("n_up") == (True, 2_000_000)
    assert sb_ascii.get_var("n_lo") == (True, 3)
    assert sb_ascii.get_var("ok_cf") == (True, True)
    assert sb_ascii.get_var("ok_sw") == (True, True)

    split_bombs: tuple[tuple[str | bytes | bytearray, str], ...] = (
        ("\n" * 2_000_000, "context.splitlines()"),
        ("\n" * 2_000_000, "str.splitlines(context)"),
        ("\n" * 2_000_000, "fn = context.splitlines; fn()"),
        ("\n" * 500_000, "context.splitlines(keepends=True)"),
        ("\u2028" * 500_000, "context.splitlines()"),
        ("\n" * 2_000_000, "context.split('\\n')"),
        ("\n" * 2_000_000, "context.rsplit('\\n')"),
        ("\n" * 2_000_000, "str.rsplit(context, sep='\\n')"),
        ("ab" * 1_000_000, "context.split('ab')"),
        ("a " * 1_000_000, "context.split()"),
        ("a " * 1_000_000, "context.rsplit()"),
        (b"\n" * 2_000_000, "context.splitlines()"),
        (b"\n" * 2_000_000, "bytes.split(context, b'\\n')"),
        (bytearray(b"\n" * 2_000_000), "context.splitlines()"),
        (bytearray(b"\n" * 2_000_000), "context.rsplit(b'\\n')"),
    )
    for payload, code in split_bombs:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1, f"Split/splitlines bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False and res.error is not None and "SandboxSecurityError" in res.error

    with pytest.raises(SandboxSecurityError):
        _rlm_method_call(bytearray, "splitlines", bytearray(b"\n" * 2_000_000))

    # Normal 50,000-line SCADA log + maxsplit + CPython error preservation
    sb_scada = REPLSandbox("MTR-101,500.0,75.0,45.0,OK\n" * 50_000, timeout_s=1.0, max_loop_steps=500)
    res_scada_ok = sb_scada.execute(
        "n_lines = len(context.splitlines())\n"
        "sp_max = 'a,b,c'.split(',', maxsplit=1)\n"
        "rsp_max = 'a,b,c'.rsplit(',', maxsplit=1)\n"
        "sp_keep = 'a\\nb\\n'.splitlines(keepends=True)\n"
        "sp_bytes = b'x:y:z'.rsplit(b':', 1)\n"
    )
    assert res_scada_ok.ok is True, res_scada_ok.error
    assert sb_scada.get_var("n_lines") == (True, 50_000)
    assert sb_scada.get_var("sp_max") == (True, ["a", "b,c"])
    assert sb_scada.get_var("rsp_max") == (True, ["a,b", "c"])
    assert sb_scada.get_var("sp_keep") == (True, ["a\n", "b\n"])
    assert sb_scada.get_var("sp_bytes") == (True, [b"x:y", b"z"])

    for bad_sig_code, exc_name in (
        ("'abc'.upper(1)", "TypeError"),
        ("'abc'.splitlines(1, 2)", "TypeError"),
        ("'abc'.splitlines(bad=1)", "TypeError"),
        ("'abc'.split('')", "ValueError"),
        ("'abc'.split(b',')", "TypeError"),
        ("'abc'.rsplit(',', 'bad')", "TypeError"),
    ):
        res_sig = sb_ascii.execute(bad_sig_code)
        assert res_sig.ok is False and res_sig.error is not None and exc_name in res_sig.error


def test_sandbox_bounds_list_and_bytearray_slice_assignment() -> None:
    """Sandbox bounds `list`/`bytearray` slice assignments across all AST target forms and preserves valid edits."""
    slice_bombs: tuple[tuple[str | bytearray, str], ...] = (
        (bytearray(b"a"), "ba = context\nfor _ in range(30): ba[0:0] = ba"),
        ("x", "a = [1]\nfor _ in range(26): a[0:0] = a"),
        ("x", "a = [1]; b = [2]\nfor _ in range(25): a[0:0], b[0:0] = a, b"),
        ("x", "a = [1] * 1_500_000; a[len(a):] = [2] * 1_500_000"),
        (bytearray(b"a" * 1_500_000), "ba = context; ba[len(ba):] = b'b' * 1_500_000"),
        ("x", "a = []\nfor _ in range(4): a[0:0] = range(1_000_000)"),
        ("x", "s = slice(0, 0); a = [1] * 1_500_000; a[s] = [2] * 1_500_000"),
        ("x", "a = [1] * 1_200_000; b = [2]; b[0:0] = a[0:0] = [3] * 1_200_000"),
        ("x", "a = [1] * 1_500_000; b = [2]; ((a[0:0],), b[0:0]) = (([3] * 1_500_000,), [4])"),
        ("x", "a = [1] * 1_500_000; *a[0:0], last = range(1_000_000)"),
        ("x", "a = [1] * 1_500_000\nfor a[0:0] in [[2] * 1_500_000]: pass"),
        ("x", "a = [1] * 1_500_000; a[0:0]: list = [2] * 1_500_000"),
        ("x", "a = [1] * 1_500_000; _ = [None for a[0:0] in [[2] * 1_500_000]]"),
        ("x", "a = [1] * 1_500_000; a[0:1] += [2] * 1_500_000"),
    )
    for payload, code in slice_bombs:
        sb = REPLSandbox(payload, timeout_s=1.0, max_loop_steps=500)
        t0 = time.monotonic()
        res = sb.execute(code)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"Slice assignment bomb took too long ({elapsed:.3f}s): {code}"
        assert res.ok is False, f"Slice assignment bomb succeeded: {code}"
        assert res.error is not None and "SandboxSecurityError" in res.error

    # Verify container remains unmutated on blocked single-shot slice assignment
    sb_list_keep = REPLSandbox("x", timeout_s=1.0, max_loop_steps=500)
    res_list_keep = sb_list_keep.execute("a = [1] * 1_500_000; a[len(a):] = [2] * 1_500_000")
    assert res_list_keep.ok is False
    assert len(sb_list_keep.get_var("a")[1]) == 1_500_000

    sb_ba_keep = REPLSandbox(bytearray(b"a" * 1_500_000), timeout_s=1.0, max_loop_steps=500)
    res_ba_keep = sb_ba_keep.execute("context[len(context):] = b'b' * 1_500_000")
    assert res_ba_keep.ok is False
    assert len(sb_ba_keep.namespace["context"]) == 1_500_000

    # Generator slice bombs hit _MAX_ALLOC_LEN before mutation
    sb_gen_list = REPLSandbox("x", timeout_s=2.0, max_loop_steps=5_000_000)
    res_gen_list = sb_gen_list.execute("a = [1] * 1_500_000; a[0:0] = (i for i in range(600_000))")
    assert res_gen_list.ok is False and res_gen_list.error is not None and "SandboxSecurityError" in res_gen_list.error
    assert len(sb_gen_list.get_var("a")[1]) == 1_500_000

    sb_gen_ba = REPLSandbox(bytearray(b"a" * 1_500_000), timeout_s=2.0, max_loop_steps=5_000_000)
    res_gen_ba = sb_gen_ba.execute("context[0:0] = (65 for _ in range(600_000))")
    assert res_gen_ba.ok is False and res_gen_ba.error is not None and "SandboxSecurityError" in res_gen_ba.error
    assert len(sb_gen_ba.namespace["context"]) == 1_500_000

    # Positive controls + exact 2_000_000-char single-line split/splitlines boundary
    sb_ok = REPLSandbox(bytearray(b"abcd"), timeout_s=1.0, max_loop_steps=500)
    res_ok = sb_ok.execute(
        "a = [1, 2, 3, 4]\n"
        "a[1:3] = [20, 30, 40]\n"
        "context[1:3] = b'XYZ'\n"
        "c = [1, 2, 3, 4]\n"
        "c[::2] = [10, 20]\n"
        "x = [1]; y = [2]\n"
        "x[0:1], y[0:1] = [9], [8]\n"
        "d = {'k': 1}\n"
        "d['x'] = 2\n"
        "g = [1, 2]\n"
        "g[0:1] = (v for v in [7, 8])\n"
        "aug = [1, 2, 3]\n"
        "aug[1:2] += [20, 30]\n"
        "s2m = 'a' * 2_000_000\n"
        "n_sl = len(s2m.splitlines())\n"
        "n_sp = len(s2m.split(','))\n"
        "n_ws = len(s2m.split())\n"
    )
    assert res_ok.ok is True, res_ok.error
    assert sb_ok.get_var("a") == (True, [1, 20, 30, 40, 4])
    assert sb_ok.namespace["context"] == bytearray(b"aXYZd")
    assert sb_ok.get_var("c") == (True, [10, 2, 20, 4])
    assert sb_ok.get_var("x") == (True, [9])
    assert sb_ok.get_var("y") == (True, [8])
    assert sb_ok.get_var("d") == (True, {"k": 1, "x": 2})
    assert sb_ok.get_var("g") == (True, [7, 8, 2])
    assert sb_ok.get_var("aug") == (True, [1, 2, 20, 30, 3])
    assert sb_ok.get_var("n_sl") == (True, 1)
    assert sb_ok.get_var("n_sp") == (True, 1)
    assert sb_ok.get_var("n_ws") == (True, 1)

    # CPython error semantics preserved on invalid slice assignments
    sb_err = REPLSandbox(bytearray(b"abcd"), timeout_s=0.5, max_loop_steps=500)
    for bad_code, exc_name in (
        ("a = [1, 2, 3, 4]; a[::2] = [1, 2, 3]", "ValueError"),
        ("a = [1, 2, 3, 4]; a[::2] = (i for i in range(100))", "ValueError"),
        ("a = [1, 2, 3, 4]; a[::0] = [1]", "ValueError"),
        ("a = [1, 2, 3, 4]; a[0:0] = 123", "TypeError"),
        ("context[0:0] = 'str'", "TypeError"),
        ("context[0:0] = [999]", "ValueError"),
        ("context[::2] = (65 for _ in range(100))", "ValueError"),
    ):
        res_bad = sb_err.execute(bad_code)
        assert res_bad.ok is False and res_bad.error is not None and exc_name in res_bad.error
