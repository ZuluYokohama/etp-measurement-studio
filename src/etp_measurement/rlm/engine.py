"""Recursive Language Model (RLM) execution loop, backends, and verification engine."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from etp_measurement.rlm.sandbox import (
    REPLSandbox,
    build_context_metadata,
    format_metadata_header,
)

_REPL_BLOCK_RE = re.compile(r"```repl[ \t]*\r?\n(.*?)```", re.DOTALL)
_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"``[^`\n]*``|`[^`\n]*`")
_DIRECTIVE_START_RE = re.compile(r"(?<![A-Za-z0-9_])(FINAL_VAR|FINAL)\(")
_PLAN_INTENT_RE = re.compile(
    r"\b(i will|let me|we will|first,?\s*i|step by step|inspect the context|check lines|plan to|going to|now inspect)\b",
    re.IGNORECASE,
)
_DEAD_SENTINEL = -999.25
_NULL_TOKENS: frozenset[str] = frozenset({"", "NULL", "NA", "N/A", "NAN", "NONE"})
_SUBCALL_LOCAL = threading.local()


_MAX_TIMEOUT_S = 3600.0
_MAX_ITERATIONS = 128
_MAX_CONCURRENCY = 64


@dataclass(frozen=True)
class RLMConfig:
    """Configuration and resource limits for Recursive Language Model audit execution."""

    max_iterations: int = 8
    max_stdout_chars: int = 4000
    max_subcalls: int = 32
    max_concurrency: int = 4
    timeout_s: float = 10.0
    max_ast_nodes: int = 2000
    max_loop_steps: int = 100_000

    def __post_init__(self) -> None:
        """Validate all numeric bounds strictly, allowing `max_subcalls >= 0` and bounded positive limits."""
        positive_int_fields = (
            ("max_iterations", self.max_iterations),
            ("max_stdout_chars", self.max_stdout_chars),
            ("max_concurrency", self.max_concurrency),
            ("max_ast_nodes", self.max_ast_nodes),
            ("max_loop_steps", self.max_loop_steps),
        )
        for name, val in positive_int_fields:
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if self.max_iterations > _MAX_ITERATIONS:
            raise ValueError(f"max_iterations must be <= {_MAX_ITERATIONS}, got {self.max_iterations!r}")
        if self.max_concurrency > _MAX_CONCURRENCY:
            raise ValueError(f"max_concurrency must be <= {_MAX_CONCURRENCY}, got {self.max_concurrency!r}")
        if isinstance(self.max_subcalls, bool) or not isinstance(self.max_subcalls, int) or self.max_subcalls < 0:
            raise ValueError(f"max_subcalls must be a non-negative integer, got {self.max_subcalls!r}")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(float(self.timeout_s))
            or float(self.timeout_s) <= 0.0
            or float(self.timeout_s) > _MAX_TIMEOUT_S
        ):
            raise ValueError(f"timeout_s must be in (0.0, {_MAX_TIMEOUT_S}], got {self.timeout_s!r}")


@runtime_checkable
class SubModelBackend(Protocol):
    """Protocol for root and sub-call language model backends."""

    def __call__(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        """Return a model completion string for the given prompt or message payload."""
        ...


def _invoke_backend(backend: Any, prompt: str) -> str:
    """Invoke a backend supporting `.complete()`, `.generate()`, or direct callability."""
    complete_fn = getattr(backend, "complete", None)
    if callable(complete_fn):
        return str(complete_fn(prompt))
    generate_fn = getattr(backend, "generate", None)
    if callable(generate_fn):
        return str(generate_fn(prompt))
    if callable(backend):
        return str(backend(prompt))
    raise TypeError(f"Backend {type(backend).__name__} must implement complete(), generate(), or __call__()")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler blocking redirects to non-HTTP/HTTPS schemes."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Validate redirect target scheme before constructing redirected request."""
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        scheme = urllib.parse.urlsplit(resolved).scheme.lower()
        if scheme not in {"http", "https"}:
            raise urllib.error.URLError(f"Blocked redirect to non-HTTP scheme {scheme!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpSubModelBackend:
    """Stdlib `urllib.request` JSON HTTP backend for external LLM endpoints."""

    def __init__(
        self,
        endpoint_url: str,
        *,
        model: str = "default",
        api_key: str | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        """Configure the HTTP completion endpoint, model identifier, and timeout."""
        if not endpoint_url or not isinstance(endpoint_url, str):
            raise ValueError("endpoint_url must be a non-empty string")
        parsed_url = urllib.parse.urlsplit(endpoint_url)
        if parsed_url.scheme.lower() not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(
                f"endpoint_url must use http:// or https:// scheme with a valid host, got {endpoint_url!r}"
            )
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
            or float(timeout_s) > _MAX_TIMEOUT_S
        ):
            raise ValueError(f"timeout_s must be in (0.0, {_MAX_TIMEOUT_S}]")
        self.endpoint_url = endpoint_url
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    def complete(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        """Send a JSON POST completion request and extract the response text."""
        del args, kwargs
        payload: dict[str, Any] = {"model": self.model}
        if isinstance(prompt_or_messages, list):
            payload["messages"] = prompt_or_messages
        else:
            payload["prompt"] = str(prompt_or_messages)
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint_url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        try:
            with opener.open(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", 200)
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_bytes = b""
            try:
                err_bytes = exc.read()
            except Exception:
                pass
            err_text = err_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"HttpSubModelBackend HTTP {exc.code} error: {err_text[:300] or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"HttpSubModelBackend request failed: {exc}") from exc

        if status is not None and (int(status) < 200 or int(status) >= 300):
            preview = raw_bytes.decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"HttpSubModelBackend unexpected HTTP status {status}: {preview}")

        try:
            raw = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RuntimeError(
                f"HttpSubModelBackend received invalid UTF-8 response body: {exc}"
            ) from exc

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw

        if isinstance(parsed, dict):
            for key in ("text", "response", "content", "output"):
                if key in parsed and parsed[key] is not None:
                    return str(parsed[key])
            if "choices" in parsed:
                choices = parsed.get("choices")
                if isinstance(choices, list) and choices:
                    first = choices[0]
                    if isinstance(first, dict):
                        msg = first.get("message")
                        if isinstance(msg, dict) and msg.get("content") is not None:
                            return str(msg["content"])
                        delta = first.get("delta")
                        if isinstance(delta, dict) and delta.get("content") is not None:
                            return str(delta["content"])
                        if first.get("text") is not None:
                            return str(first["text"])
                raise RuntimeError("HttpSubModelBackend response contained empty or invalid choices payload")
        return str(parsed)

    def __call__(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        """Delegate callable invocation to `complete()`."""
        return self.complete(prompt_or_messages, *args, **kwargs)


def extract_repl_blocks(text: str) -> list[str]:
    """Extract stripped Python code blocks from fenced ```` ```repl ```` sections."""
    if not isinstance(text, str):
        return []
    return [m.group(1).strip() for m in _REPL_BLOCK_RE.finditer(text) if m.group(1).strip()]


def _strip_outer_quotes(text: str) -> str:
    """Unwrap a single matching pair of outer single or double quotes when complete."""
    stripped = text.strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in {"'", '"'}:
        quote = stripped[0]
        escaped = False
        for idx, ch in enumerate(stripped[1:-1], start=1):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == quote:
                return stripped
        return stripped[1:-1]
    return stripped


def _is_contraction_apostrophe(text: str, pos: int) -> bool:
    """Return True if `'` at `pos` is an intra-word contraction or possessive apostrophe."""
    if text[pos] != "'":
        return False
    prev_alnum = pos > 0 and text[pos - 1].isalnum()
    next_alnum = pos + 1 < len(text) and text[pos + 1].isalnum()
    return prev_alnum and next_alnum


def _has_closing_quote(text: str, quote_pos: int, quote: str, *, stop_at_newline: bool) -> bool:
    """Return True if a matching unescaped `quote` delimiter exists ahead in `text`."""
    escaped = False
    for idx in range(quote_pos + 1, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == quote:
            if quote == "'" and _is_contraction_apostrophe(text, idx):
                continue
            return True
        if stop_at_newline and ch == "\n":
            return False
    return False


def _scan_balanced_call(text: str, open_paren_idx: int) -> tuple[str, int] | None:
    """Scan balanced parentheses starting at `open_paren_idx`, supporting quoted parens and apostrophes."""
    depth = 1
    in_quote: str | None = None
    escaped = False
    at_arg_start = True
    pos = open_paren_idx + 1
    while pos < len(text):
        ch = text[pos]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
        else:
            if ch in {"'", '"'}:
                if not _is_contraction_apostrophe(text, pos):
                    is_delim_pos = (pos == open_paren_idx + 1) or (text[pos - 1] in " \t\n\r(,=:[{")
                    if is_delim_pos and _has_closing_quote(
                        text,
                        pos,
                        ch,
                        stop_at_newline=not at_arg_start,
                    ):
                        in_quote = ch
                        at_arg_start = False
            elif ch == "(":
                depth += 1
                at_arg_start = False
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return text[open_paren_idx + 1 : pos], pos + 1
                at_arg_start = False
            elif not ch.isspace():
                at_arg_start = False
        pos += 1
    return None


def parse_final_directive(text: str) -> tuple[str, str] | None:
    """Parse `FINAL_VAR(...)` or `FINAL(...)` outside code spans/blocks using balanced parens."""
    if not isinstance(text, str):
        return None
    cleaned = _FENCED_BLOCK_RE.sub("", text)
    cleaned = _INLINE_CODE_RE.sub("", cleaned)
    matches = list(_DIRECTIVE_START_RE.finditer(cleaned))
    if not matches:
        return None

    parsed: list[tuple[str, str]] = []
    for match in matches:
        kind = match.group(1)
        scanned = _scan_balanced_call(cleaned, match.end() - 1)
        if scanned is None:
            continue
        inner_raw, _ = scanned
        inner = _strip_outer_quotes(inner_raw).strip()
        parsed.append((kind, inner))

    if not parsed:
        return None
    for kind, inner in parsed:
        if kind == "FINAL_VAR" and inner:
            return kind, inner
    for kind, inner in parsed:
        if kind == "FINAL" and inner:
            return kind, inner
    return parsed[0]


def _to_json_safe(
    obj: Any,
    *,
    _seen: set[int] | None = None,
    _depth: int = 0,
    max_depth: int = 32,
) -> Any:
    """Recursively convert values into strictly finite JSON-serializable structures with cycle/depth guards."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if _depth >= max_depth:
        return "[max_depth]"
    if isinstance(obj, (dict, list, tuple, set, frozenset)):
        if _seen is None:
            _seen = set()
        obj_id = id(obj)
        if obj_id in _seen:
            return "[cyclic]"
        _seen.add(obj_id)
        try:
            if isinstance(obj, dict):
                return {
                    str(k): _to_json_safe(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)
                    for k, v in obj.items()
                }
            if isinstance(obj, (list, tuple)):
                return [
                    _to_json_safe(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)
                    for v in obj
                ]
            items = [
                _to_json_safe(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)
                for v in obj
            ]
            return sorted(items, key=lambda x: repr(x))
        finally:
            _seen.remove(obj_id)
    try:
        return str(obj)
    except Exception:
        return f"<{type(obj).__name__}>"


def _format_final_var_answer(value: Any) -> str:
    """Format a resolved `FINAL_VAR` value into a concise human-readable answer string."""
    if isinstance(value, str):
        return value
    safe = _to_json_safe(value)
    return json.dumps(safe, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _truncate_text(text: str, limit: int) -> str:
    """Truncate text cleanly so `len(out) <= limit`."""
    if len(text) <= limit:
        return text
    suffix = "\n...[truncated]"
    if limit >= len(suffix) + 1:
        return text[: limit - len(suffix)] + suffix
    return text[:limit]


def _parse_float_token(raw: str) -> float | None:
    """Parse a numeric SCADA/ticket token returning `None` for explicit null tokens."""
    token = raw.strip()
    if token.upper() in _NULL_TOKENS:
        return None
    try:
        val = float(token)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    if abs(val - _DEAD_SENTINEL) < 1e-6:
        return _DEAD_SENTINEL
    return val


class DeterministicAuditBackend:
    """Genuine offline analytical backend generating REPL probing code and analyzing sub-calls."""

    @staticmethod
    def _analyze_oolong_pairs_segment(lines: list[str]) -> str:
        """Analyze pipe-delimited OOLONG-Pairs telemetry entries into per-asset fault flags."""
        assets: dict[str, dict[str, bool]] = {}
        for raw in lines:
            line = raw.strip()
            if not line or line.lower().startswith("date|") or line.lower().startswith("date |"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 6:
                continue
            _, asset_id, role, ticket_raw, scada_raw, temp_raw = parts[:6]
            entry = assets.setdefault(
                asset_id,
                {"discrepancy_breach": False, "missing_rtd": False, "sign_inversion": False},
            )
            ticket_val = _parse_float_token(ticket_raw)
            scada_val = _parse_float_token(scada_raw)
            temp_val = _parse_float_token(temp_raw)
            if temp_val is None or (abs(temp_val - _DEAD_SENTINEL) < 1e-6):
                entry["missing_rtd"] = True
            if ticket_val is None or scada_val is None:
                entry["discrepancy_breach"] = True
            else:
                denom = max(abs(ticket_val), abs(scada_val), 1e-9)
                if abs(ticket_val - scada_val) / denom > 0.0025:
                    entry["discrepancy_breach"] = True
                if role.lower() == "receipt" and scada_val < 0.0 < ticket_val:
                    entry["sign_inversion"] = True
        return json.dumps({"format": "oolong_pairs", "assets": assets}, sort_keys=True, allow_nan=False)

    @staticmethod
    def _analyze_oolong_segment(lines: list[str]) -> str:
        """Classify unlabeled OOLONG FLOWCAL/SCADA ledger records without reading any label text."""
        counts: dict[str, int] = {
            "DEAD_CHANNEL": 0,
            "MISSING_RTD": 0,
            "STUCK_PRESSURE": 0,
            "VARIANCE_BREACH": 0,
            "RECONCILED": 0,
        }
        total = 0
        for raw in lines:
            line = raw.strip()
            if not line or line.lower().startswith("record_id,"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            total += 1
            _, _, ticket_raw, scada_raw, temp_raw, press_hist_raw = parts[:6]
            ticket_val = _parse_float_token(ticket_raw)
            scada_val = _parse_float_token(scada_raw)
            temp_val = _parse_float_token(temp_raw)
            press_vals = [v for tok in press_hist_raw.split(";") if (v := _parse_float_token(tok)) is not None]

            is_dead = (
                (scada_val is not None and abs(scada_val - _DEAD_SENTINEL) < 1e-6)
                or (ticket_val is not None and abs(ticket_val - _DEAD_SENTINEL) < 1e-6)
            )
            is_missing_rtd = temp_val is None
            is_stuck_press = (
                len(press_vals) >= 3
                and (max(press_vals) - min(press_vals)) <= 1e-9
                and abs(press_vals[0]) > 1e-12
            )
            is_variance = False
            if ticket_val is not None and scada_val is not None:
                denom = max(abs(ticket_val), abs(scada_val), 1e-9)
                is_variance = (abs(ticket_val - scada_val) / denom) > 0.0025

            if is_dead:
                counts["DEAD_CHANNEL"] += 1
            elif is_missing_rtd:
                counts["MISSING_RTD"] += 1
            elif is_stuck_press:
                counts["STUCK_PRESSURE"] += 1
            elif is_variance:
                counts["VARIANCE_BREACH"] += 1
            else:
                counts["RECONCILED"] += 1
        return json.dumps({"format": "oolong", "counts": counts, "total": total}, sort_keys=True, allow_nan=False)

    @staticmethod
    def _analyze_jsonl_segment(lines: list[str]) -> str:
        """Summarize JSONL episode records in a corpus segment."""
        episodes = 0
        verified = 0
        categories: dict[str, int] = {}
        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                episodes += 1
                if obj.get("verified") is True:
                    verified += 1
                cat = str(obj.get("category") or obj.get("standard") or "unknown")
                categories[cat] = categories.get(cat, 0) + 1
        return json.dumps(
            {"format": "jsonl", "episodes": episodes, "verified": verified, "categories": categories},
            sort_keys=True,
            allow_nan=False,
        )

    @staticmethod
    def _looks_like_timestamp(token: str) -> bool:
        """Heuristic identifying ISO/SCADA timestamp tokens to prevent schema column shifting."""
        tok = token.strip()
        if not tok:
            return False
        return ":" in tok or bool(re.match(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2})?", tok))

    @staticmethod
    def _is_scada_header_line(line: str) -> bool:
        """Return True if a CSV row contains SCADA header column names."""
        cols = [c.strip().lower() for c in line.split(",")]
        if len(cols) < 4:
            return False
        header_keywords = {
            "asset_id",
            "asset",
            "meter_id",
            "scan_id",
            "timestamp_utc",
            "volume_bbl",
            "vol_bbl",
            "scada_vol_bbl",
            "temp_f",
            "temperature_f",
            "pressure_psig",
            "press_psig",
            "sox_note",
        }
        hits = sum(1 for col in cols if col in header_keywords)
        return "asset_id" in cols or hits >= 2

    @staticmethod
    def _parse_scada_header(header_line: str) -> tuple[int, int, int, int] | None:
        """Resolve `(asset_idx, vol_idx, temp_idx, press_idx)` from a SCADA CSV header."""
        cols = [c.strip().lower() for c in header_line.split(",")]
        idx_asset = next((cols.index(c) for c in ("asset_id", "asset", "meter_id") if c in cols), None)
        if idx_asset is None:
            return None
        idx_vol = next(
            (cols.index(c) for c in ("volume_bbl", "vol_bbl", "volume", "scada_vol_bbl") if c in cols),
            idx_asset + 2,
        )
        idx_temp = next(
            (cols.index(c) for c in ("temp_f", "temperature_f", "temp") if c in cols),
            idx_asset + 3,
        )
        idx_press = next(
            (cols.index(c) for c in ("pressure_psig", "press_psig", "pressure") if c in cols),
            idx_asset + 4,
        )
        return idx_asset, idx_vol, idx_temp, idx_press

    @staticmethod
    def _analyze_scada_segment(lines: list[str]) -> str:
        """Inspect SCADA CSV/log lines for dead channels, missing RTDs, and stuck transmitter stats."""
        dead_assets: set[str] = set()
        missing_temp_assets: set[str] = set()
        stuck_assets: set[str] = set()
        note_stuck_assets: set[str] = set()
        needle_hits: list[str] = []
        press_by_asset: dict[str, list[float]] = {}
        temp_by_asset: dict[str, list[float]] = {}
        header_indices: tuple[int, int, int, int] | None = None
        non_empty = 0

        for raw in lines:
            line = raw.strip()
            if not line:
                continue
            if DeterministicAuditBackend._is_scada_header_line(line):
                parsed_hdr = DeterministicAuditBackend._parse_scada_header(line)
                if parsed_hdr is not None:
                    header_indices = parsed_hdr
                continue
            non_empty += 1
            if "-999.25" in line or "DEAD_CHANNEL_NEEDLE" in line:
                needle_hits.append(line)

            parts = [p.strip() for p in line.split(",")]
            if (header_indices is not None and len(parts) > max(header_indices)) or len(parts) >= 6:
                if header_indices is not None and len(parts) > max(header_indices):
                    idx_asset, idx_vol, idx_temp, idx_press = header_indices
                elif (
                    DeterministicAuditBackend._looks_like_timestamp(parts[0])
                    and not DeterministicAuditBackend._looks_like_timestamp(parts[1])
                ):
                    idx_asset, idx_vol, idx_temp, idx_press = 1, 2, 3, 4
                elif (
                    DeterministicAuditBackend._looks_like_timestamp(parts[2])
                    and not DeterministicAuditBackend._looks_like_timestamp(parts[1])
                ):
                    idx_asset, idx_vol, idx_temp, idx_press = 1, 3, 4, 5
                elif DeterministicAuditBackend._looks_like_timestamp(parts[1]):
                    idx_asset, idx_vol, idx_temp, idx_press = 0, 2, 3, 4
                elif len(parts) >= 7 or parts[0].isdigit() or "scan" in parts[0].lower():
                    idx_asset, idx_vol, idx_temp, idx_press = 1, 3, 4, 5
                else:
                    idx_asset, idx_vol, idx_temp, idx_press = 0, 2, 3, 4

                asset_id = parts[idx_asset]
                if "STUCK_PRESSURE_SCAN" in line:
                    note_stuck_assets.add(asset_id)
                    stuck_assets.add(asset_id)

                vol_raw, temp_raw, press_raw = parts[idx_vol], parts[idx_temp], parts[idx_press]
                vol_val = _parse_float_token(vol_raw)
                temp_val = _parse_float_token(temp_raw)
                press_val = _parse_float_token(press_raw)
                if vol_val is not None and abs(vol_val - _DEAD_SENTINEL) < 1e-6:
                    dead_assets.add(asset_id)
                if temp_val is None:
                    missing_temp_assets.add(asset_id)
                elif abs(temp_val - _DEAD_SENTINEL) < 1e-6:
                    dead_assets.add(asset_id)
                else:
                    temp_by_asset.setdefault(asset_id, []).append(temp_val)
                if press_val is not None:
                    if abs(press_val - _DEAD_SENTINEL) < 1e-6:
                        dead_assets.add(asset_id)
                    else:
                        press_by_asset.setdefault(asset_id, []).append(press_val)
            elif "-999.25" in line or "DEAD_CHANNEL_NEEDLE" in line:
                tokens = re.findall(r"[A-Z]{2,5}-\d{2,4}", line)
                dead_assets.update(tokens)

        press_stats: dict[str, dict[str, Any]] = {}
        for aid, vals in press_by_asset.items():
            if vals:
                has_nz = any(abs(v) > 1e-12 for v in vals)
                press_stats[aid] = {
                    "min": min(vals),
                    "max": max(vals),
                    "count": len(vals),
                    "has_nonzero": has_nz,
                }
                if len(vals) >= 3 and (max(vals) - min(vals)) <= 1e-9 and has_nz:
                    stuck_assets.add(aid)

        temp_stats: dict[str, dict[str, Any]] = {}
        for aid, vals in temp_by_asset.items():
            if vals:
                temp_stats[aid] = {
                    "min": min(vals),
                    "max": max(vals),
                    "count": len(vals),
                }
                if len(vals) >= 3 and (max(vals) - min(vals)) <= 1e-9:
                    stuck_assets.add(aid)

        return json.dumps(
            {
                "format": "scada",
                "line_count": non_empty,
                "dead_assets": sorted(dead_assets),
                "stuck_assets": sorted(stuck_assets),
                "note_stuck_assets": sorted(note_stuck_assets),
                "missing_temp_assets": sorted(missing_temp_assets),
                "press_stats": press_stats,
                "temp_stats": temp_stats,
                "needle_hits": needle_hits[:5],
            },
            sort_keys=True,
            allow_nan=False,
        )

    def _answer_subcall(self, prompt: str) -> str:
        """Analyze a sub-call segment prompt deterministically based on mode tag or content."""
        lines = prompt.splitlines()
        first = lines[0].strip() if lines else ""
        if first.startswith("ANALYZE_SEGMENT:"):
            mode = first.split(":", 1)[1].strip().lower()
            body = lines[1:]
            if mode == "oolong_pairs":
                return self._analyze_oolong_pairs_segment(body)
            if mode == "oolong":
                return self._analyze_oolong_segment(body)
            if mode == "jsonl":
                return self._analyze_jsonl_segment(body)
            return self._analyze_scada_segment(body)

        if first.startswith("SUBCALL:"):
            body = [first[len("SUBCALL:") :].strip(), *lines[1:]]
        else:
            body = lines
        stripped = [ln for ln in body if ln.strip()]
        if stripped and stripped[0].lstrip().startswith("{"):
            return self._analyze_jsonl_segment(stripped)
        if stripped and "|" in stripped[0]:
            return self._analyze_oolong_pairs_segment(stripped)
        if stripped and stripped[0].lower().startswith("record_id,"):
            return self._analyze_oolong_segment(stripped)
        return self._analyze_scada_segment(stripped)

    @staticmethod
    def _extract_query_from_root_prompt(prompt: str) -> str:
        """Extract the user query line from the structured root prompt."""
        for line in prompt.splitlines():
            if line.startswith("Query: "):
                return line[len("Query: ") :].strip()
        return prompt

    @staticmethod
    def _pure_repl_code_for_query(query: str) -> str:
        """Generate an AST-safe pure-REPL script (`max_subcalls=0`) without recursive sub-calls."""
        q_low = query.lower()
        is_oolong_pairs = "oolong_pairs" in q_low or "unique sorted pairs" in q_low or "pairwise" in q_low
        is_jsonl = (not is_oolong_pairs) and (
            "jsonl" in q_low or "episode" in q_low or ("corpus" in q_low and "oolong" not in q_low)
        )
        is_oolong = (not is_oolong_pairs) and (not is_jsonl) and (
            "oolong" in q_low or "classify" in q_low or "category counts" in q_low or "ledger" in q_low
        )
        if is_jsonl:
            return (
                "```repl\n"
                "import json\n"
                "raw_lines = [ln for ln in context.splitlines() if ln.strip()]\n"
                "total_ep = 0\n"
                "verified_ep = 0\n"
                "cats = {}\n"
                "for ln in raw_lines:\n"
                "    try:\n"
                "        obj = json.loads(ln)\n"
                "    except Exception:\n"
                "        continue\n"
                "    if isinstance(obj, dict):\n"
                "        total_ep += 1\n"
                "        if obj.get('verified') is True:\n"
                "            verified_ep += 1\n"
                "        c = str(obj.get('category') or obj.get('standard') or 'unknown')\n"
                "        cats[c] = cats.get(c, 0) + 1\n"
                "audit_findings = {'total_episodes': total_ep, 'verified_episodes': verified_ep, 'categories': cats, 'summary': f'Counted {total_ep} JSONL episodes ({verified_ep} verified).'}\n"
                "print('JSONL_EPISODES', audit_findings['total_episodes'])\n"
                "```"
            )
        if is_oolong_pairs:
            return (
                "```repl\n"
                "import math\n"
                "text_body = context if isinstance(context, str) else str(context)\n"
                "raw_lines = [ln.strip() for ln in text_body.splitlines() if ln.strip()]\n"
                "null_toks = {'', 'NULL', 'NA', 'N/A', 'NAN', 'NONE'}\n"
                "assets = {}\n"
                "for ln in raw_lines:\n"
                "    low = ln.lower()\n"
                "    if low.startswith('date|') or low.startswith('date |'):\n"
                "        continue\n"
                "    parts = [p.strip() for p in ln.split('|')]\n"
                "    if len(parts) < 6:\n"
                "        continue\n"
                "    aid = parts[1]\n"
                "    role = parts[2].lower()\n"
                "    entry = assets.setdefault(aid, {'discrepancy_breach': False, 'missing_rtd': False, 'sign_inversion': False})\n"
                "    tv = None\n"
                "    sv = None\n"
                "    rv = None\n"
                "    if parts[3].upper() not in null_toks:\n"
                "        try:\n"
                "            tv = float(parts[3])\n"
                "            if not math.isfinite(tv):\n"
                "                tv = None\n"
                "        except ValueError:\n"
                "            tv = None\n"
                "    if parts[4].upper() not in null_toks:\n"
                "        try:\n"
                "            sv = float(parts[4])\n"
                "            if not math.isfinite(sv):\n"
                "                sv = None\n"
                "        except ValueError:\n"
                "            sv = None\n"
                "    if parts[5].upper() not in null_toks:\n"
                "        try:\n"
                "            rv = float(parts[5])\n"
                "            if not math.isfinite(rv):\n"
                "                rv = None\n"
                "        except ValueError:\n"
                "            rv = None\n"
                "    if rv is None or abs(rv + 999.25) < 1e-6:\n"
                "        entry['missing_rtd'] = True\n"
                "    if tv is None or sv is None:\n"
                "        entry['discrepancy_breach'] = True\n"
                "    else:\n"
                "        denom = max(abs(tv), abs(sv), 1e-9)\n"
                "        if abs(tv - sv) / denom > 0.0025:\n"
                "            entry['discrepancy_breach'] = True\n"
                "        if role == 'receipt' and sv < 0.0 < tv:\n"
                "            entry['sign_inversion'] = True\n"
                "qualifying = sorted(aid for aid, f in assets.items() if f['discrepancy_breach'] and f['missing_rtd'])\n"
                "pairs = []\n"
                "for i in range(len(qualifying)):\n"
                "    for j in range(i + 1, len(qualifying)):\n"
                "        pairs.append([qualifying[i], qualifying[j]])\n"
                "audit_findings = {'pairs': pairs, 'pair_count': len(pairs), 'qualifying_assets': qualifying, 'summary': f'Found {len(pairs)} qualifying asset pairs.'}\n"
                "print('PAIR_COUNT', len(pairs))\n"
                "```"
            )
        if is_oolong:
            return (
                "```repl\n"
                "import math\n"
                "text_body = context if isinstance(context, str) else str(context)\n"
                "raw_lines = [ln.strip() for ln in text_body.splitlines() if ln.strip()]\n"
                "null_toks = {'', 'NULL', 'NA', 'N/A', 'NAN', 'NONE'}\n"
                "counts = {'DEAD_CHANNEL': 0, 'MISSING_RTD': 0, 'STUCK_PRESSURE': 0, 'VARIANCE_BREACH': 0, 'RECONCILED': 0}\n"
                "for ln in raw_lines:\n"
                "    if ln.lower().startswith('record_id,'):\n"
                "        continue\n"
                "    parts = [p.strip() for p in ln.split(',')]\n"
                "    if len(parts) < 6:\n"
                "        continue\n"
                "    tv = None\n"
                "    sv = None\n"
                "    temp_v = None\n"
                "    if parts[2].upper() not in null_toks:\n"
                "        try:\n"
                "            tv = float(parts[2])\n"
                "            if not math.isfinite(tv):\n"
                "                tv = None\n"
                "        except ValueError:\n"
                "            tv = None\n"
                "    if parts[3].upper() not in null_toks:\n"
                "        try:\n"
                "            sv = float(parts[3])\n"
                "            if not math.isfinite(sv):\n"
                "                sv = None\n"
                "        except ValueError:\n"
                "            sv = None\n"
                "    if parts[4].upper() not in null_toks:\n"
                "        try:\n"
                "            temp_v = float(parts[4])\n"
                "            if not math.isfinite(temp_v):\n"
                "                temp_v = None\n"
                "        except ValueError:\n"
                "            temp_v = None\n"
                "    pvals = []\n"
                "    for ptok in parts[5].split(';'):\n"
                "        pt = ptok.strip()\n"
                "        if pt.upper() not in null_toks:\n"
                "            try:\n"
                "                pv = float(pt)\n"
                "                if math.isfinite(pv):\n"
                "                    pvals.append(pv)\n"
                "            except ValueError:\n"
                "                pass\n"
                "    is_dead = (sv is not None and abs(sv + 999.25) < 1e-6) or (tv is not None and abs(tv + 999.25) < 1e-6)\n"
                "    is_missing_rtd = temp_v is None\n"
                "    is_stuck_press = len(pvals) >= 3 and (max(pvals) - min(pvals)) <= 1e-9 and abs(pvals[0]) > 1e-12\n"
                "    is_variance = False\n"
                "    if tv is not None and sv is not None:\n"
                "        denom = max(abs(tv), abs(sv), 1e-9)\n"
                "        is_variance = (abs(tv - sv) / denom) > 0.0025\n"
                "    if is_dead:\n"
                "        counts['DEAD_CHANNEL'] += 1\n"
                "    elif is_missing_rtd:\n"
                "        counts['MISSING_RTD'] += 1\n"
                "    elif is_stuck_press:\n"
                "        counts['STUCK_PRESSURE'] += 1\n"
                "    elif is_variance:\n"
                "        counts['VARIANCE_BREACH'] += 1\n"
                "    else:\n"
                "        counts['RECONCILED'] += 1\n"
                "audit_findings = {'counts': counts, 'total_records': sum(counts.values()), 'batch_count': 0, 'summary': f'Classified {sum(counts.values())} ledger records.'}\n"
                "print('OOLONG_TOTAL', audit_findings['total_records'])\n"
                "```"
            )
        return (
            "```repl\n"
            "text_body = context if isinstance(context, str) else str(context)\n"
            "raw_lines = [ln.strip() for ln in text_body.splitlines() if ln.strip()]\n"
            "if not raw_lines:\n"
            "    audit_findings = {'status': 'empty_context', 'line_count': 0, 'dead_assets': [], 'stuck_assets': [], 'missing_temp_assets': [], 'needle_hits': [], 'summary': 'Empty context; 0 anomalies detected.'}\n"
            "    print('EMPTY_CONTEXT')\n"
            "else:\n"
            "    dead_set = set()\n"
            "    stuck_set = set()\n"
            "    miss_set = set()\n"
            "    hits = []\n"
            "    press_agg = {}\n"
            "    temp_agg = {}\n"
            "    line_count = 0\n"
            "    hdr = None\n"
            "    for ln in raw_lines:\n"
            "        cols = [c.strip().lower() for c in ln.split(',')]\n"
            "        if 'asset_id' in cols and len(cols) >= 4:\n"
            "            ia = cols.index('asset_id')\n"
            "            iv = cols.index('volume_bbl') if 'volume_bbl' in cols else ia + 2\n"
            "            it = cols.index('temp_f') if 'temp_f' in cols else ia + 3\n"
            "            ip = cols.index('pressure_psig') if 'pressure_psig' in cols else ia + 4\n"
            "            hdr = (ia, iv, it, ip)\n"
            "            continue\n"
            "        line_count += 1\n"
            "        if '-999.25' in ln or 'DEAD_CHANNEL_NEEDLE' in ln:\n"
            "            hits.append(ln)\n"
            "        parts = [p.strip() for p in ln.split(',')]\n"
            "        if hdr is not None and len(parts) > max(hdr):\n"
            "            ia, iv, it, ip = hdr\n"
            "        elif len(parts) >= 6:\n"
            "            ia, iv, it, ip = (1, 3, 4, 5) if (':' in parts[2] or parts[0].isdigit()) else (0, 2, 3, 4)\n"
            "        else:\n"
            "            continue\n"
            "        aid = parts[ia]\n"
            "        if 'STUCK_PRESSURE_SCAN' in ln:\n"
            "            stuck_set.add(aid)\n"
            "        if '-999.25' in (parts[iv], parts[it], parts[ip]) or 'DEAD_CHANNEL_NEEDLE' in ln:\n"
            "            dead_set.add(aid)\n"
            "        t_tok = parts[it].upper()\n"
            "        if t_tok in {'', 'NULL', 'NA', 'N/A', 'NAN', 'NONE'}:\n"
            "            miss_set.add(aid)\n"
            "        else:\n"
            "            try:\n"
            "                tv = float(parts[it])\n"
            "                cur_t = temp_agg.setdefault(aid, [tv, tv, 0])\n"
            "                cur_t[0] = min(cur_t[0], tv)\n"
            "                cur_t[1] = max(cur_t[1], tv)\n"
            "                cur_t[2] += 1\n"
            "            except ValueError:\n"
            "                pass\n"
            "        try:\n"
            "            pv = float(parts[ip])\n"
            "            if abs(pv + 999.25) > 1e-6:\n"
            "                cur_p = press_agg.setdefault(aid, [pv, pv, 0, False])\n"
            "                cur_p[0] = min(cur_p[0], pv)\n"
            "                cur_p[1] = max(cur_p[1], pv)\n"
            "                cur_p[2] += 1\n"
            "                if abs(pv) > 1e-12:\n"
            "                    cur_p[3] = True\n"
            "        except ValueError:\n"
            "            pass\n"
            "    for aid, st in press_agg.items():\n"
            "        if st[2] >= 3 and (st[1] - st[0]) <= 1e-9 and st[3]:\n"
            "            stuck_set.add(aid)\n"
            "    for aid, st in temp_agg.items():\n"
            "        if st[2] >= 3 and (st[1] - st[0]) <= 1e-9:\n"
            "            stuck_set.add(aid)\n"
            "    dead_list = sorted(dead_set)\n"
            "    stuck_list = sorted(stuck_set)\n"
            "    miss_list = sorted(miss_set)\n"
            "    audit_findings = {'line_count': line_count, 'dead_assets': dead_list, 'stuck_assets': stuck_list, 'missing_temp_assets': miss_list, 'needle_hits': hits[:10], 'summary': f'Dead={dead_list}, Stuck={stuck_list}, Lines={line_count}'}\n"
            "    print('SCADA_AUDIT', audit_findings['summary'])\n"
            "```"
        )

    @staticmethod
    def _repl_code_for_query(query: str, *, pure_repl: bool = False) -> str:
        """Generate a clean AST-safe REPL script tailored to the audit query."""
        if pure_repl:
            return DeterministicAuditBackend._pure_repl_code_for_query(query)
        q_low = query.lower()
        is_oolong_pairs = "oolong_pairs" in q_low or "unique sorted pairs" in q_low or "pairwise" in q_low
        is_jsonl = (not is_oolong_pairs) and (
            "jsonl" in q_low or "episode" in q_low or ("corpus" in q_low and "oolong" not in q_low)
        )
        is_oolong = (not is_oolong_pairs) and (not is_jsonl) and (
            "oolong" in q_low or "classify" in q_low or "category counts" in q_low or "ledger" in q_low
        )
        if is_jsonl:
            return (
                "```repl\n"
                "import json\n"
                "raw_lines = [ln for ln in context.splitlines() if ln.strip()]\n"
                "if not raw_lines:\n"
                "    audit_findings = {'total_episodes': 0, 'verified_episodes': 0, 'categories': {}, 'summary': 'Empty corpus'}\n"
                "else:\n"
                "    step = max(1, (len(raw_lines) + 3) // 4)\n"
                "    batches = ['ANALYZE_SEGMENT: jsonl\\n' + '\\n'.join(raw_lines[i:i + step]) for i in range(0, len(raw_lines), step)]\n"
                "    sub_out = llm_query_batch(batches)\n"
                "    total_ep = 0\n"
                "    verified_ep = 0\n"
                "    cats = {}\n"
                "    for raw in sub_out:\n"
                "        d = json.loads(raw)\n"
                "        total_ep += d.get('episodes', 0)\n"
                "        verified_ep += d.get('verified', 0)\n"
                "        for k, v in d.get('categories', {}).items():\n"
                "            cats[k] = cats.get(k, 0) + v\n"
                "    audit_findings = {'total_episodes': total_ep, 'verified_episodes': verified_ep, 'categories': cats, 'summary': f'Counted {total_ep} JSONL episodes ({verified_ep} verified).'}\n"
                "print('JSONL_EPISODES', audit_findings['total_episodes'])\n"
                "```"
            )
        if is_oolong_pairs:
            return (
                "```repl\n"
                "import json\n"
                "raw_lines = [ln.strip() for ln in context.splitlines() if ln.strip()]\n"
                "data_lines = [ln for ln in raw_lines if not ln.lower().startswith('date|') and not ln.lower().startswith('date |')]\n"
                "step = max(1, (len(data_lines) + 7) // 8)\n"
                "batches = ['ANALYZE_SEGMENT: oolong_pairs\\n' + '\\n'.join(data_lines[i:i + step]) for i in range(0, len(data_lines), step)]\n"
                "sub_out = llm_query_batch(batches) if batches else []\n"
                "merged = {}\n"
                "for raw in sub_out:\n"
                "    d = json.loads(raw)\n"
                "    for aid, flags in d.get('assets', {}).items():\n"
                "        cur = merged.setdefault(aid, {'discrepancy_breach': False, 'missing_rtd': False, 'sign_inversion': False})\n"
                "        for k in ('discrepancy_breach', 'missing_rtd', 'sign_inversion'):\n"
                "            if flags.get(k):\n"
                "                cur[k] = True\n"
                "qualifying = sorted(aid for aid, f in merged.items() if f['discrepancy_breach'] and f['missing_rtd'])\n"
                "pairs = []\n"
                "for i in range(len(qualifying)):\n"
                "    for j in range(i + 1, len(qualifying)):\n"
                "        pairs.append([qualifying[i], qualifying[j]])\n"
                "audit_findings = {'pairs': pairs, 'pair_count': len(pairs), 'qualifying_assets': qualifying, 'summary': f'Found {len(pairs)} qualifying asset pairs.'}\n"
                "print('PAIR_COUNT', len(pairs))\n"
                "```"
            )
        if is_oolong:
            return (
                "```repl\n"
                "import json\n"
                "raw_lines = [ln.strip() for ln in context.splitlines() if ln.strip()]\n"
                "data_lines = [ln for ln in raw_lines if not ln.lower().startswith('record_id,')]\n"
                "step = max(15, (len(data_lines) + 7) // 8)\n"
                "batches = ['ANALYZE_SEGMENT: oolong\\n' + '\\n'.join(data_lines[i:i + step]) for i in range(0, len(data_lines), step)]\n"
                "sub_out = llm_query_batch(batches) if batches else []\n"
                "counts = {'DEAD_CHANNEL': 0, 'MISSING_RTD': 0, 'STUCK_PRESSURE': 0, 'VARIANCE_BREACH': 0, 'RECONCILED': 0}\n"
                "for raw in sub_out:\n"
                "    d = json.loads(raw)\n"
                "    for k, v in d.get('counts', {}).items():\n"
                "        counts[k] = counts.get(k, 0) + v\n"
                "audit_findings = {'counts': counts, 'total_records': sum(counts.values()), 'batch_count': len(batches), 'summary': f'Classified {sum(counts.values())} ledger records.'}\n"
                "print('OOLONG_TOTAL', audit_findings['total_records'])\n"
                "```"
            )
        return (
            "```repl\n"
            "import json\n"
            "text_body = context if isinstance(context, str) else str(context)\n"
            "raw_lines = [ln.strip() for ln in text_body.splitlines() if ln.strip()]\n"
            "if not raw_lines:\n"
            "    audit_findings = {'status': 'empty_context', 'line_count': 0, 'dead_assets': [], 'stuck_assets': [], 'missing_temp_assets': [], 'needle_hits': [], 'summary': 'Empty context; 0 anomalies detected.'}\n"
            "    print('EMPTY_CONTEXT')\n"
            "else:\n"
            "    header_line = ''\n"
            "    data_lines = []\n"
            "    header_kws = {'asset_id', 'asset', 'meter_id', 'scan_id', 'timestamp_utc', 'volume_bbl', 'vol_bbl', 'scada_vol_bbl', 'temp_f', 'temperature_f', 'pressure_psig', 'press_psig', 'sox_note'}\n"
            "    for ln in raw_lines:\n"
            "        low = ln.lower()\n"
            "        if 'asset_id' in low or 'volume_bbl' in low or 'temp_f' in low or 'pressure_psig' in low or 'timestamp_utc' in low or 'scan_id' in low:\n"
            "            cols = {c.strip() for c in low.split(',')}\n"
            "            if 'asset_id' in cols or len(header_kws.intersection(cols)) >= 2:\n"
            "                if not header_line:\n"
            "                    header_line = ln\n"
            "                continue\n"
            "        data_lines.append(ln)\n"
            "    if not data_lines:\n"
            "        data_lines = raw_lines\n"
            "    header_prefix = (header_line + '\\n') if header_line else ''\n"
            "    step = max(1, (len(data_lines) + 3) // 4)\n"
            "    batches = ['ANALYZE_SEGMENT: scada\\n' + header_prefix + '\\n'.join(data_lines[i:i + step]) for i in range(0, len(data_lines), step)]\n"
            "    sub_out = llm_query_batch(batches)\n"
            "    dead_set = set()\n"
            "    stuck_set = set()\n"
            "    miss_set = set()\n"
            "    hits = []\n"
            "    press_agg = {}\n"
            "    temp_agg = {}\n"
            "    for raw in sub_out:\n"
            "        d = json.loads(raw)\n"
            "        dead_set.update(d.get('dead_assets', []))\n"
            "        stuck_set.update(d.get('note_stuck_assets', []))\n"
            "        miss_set.update(d.get('missing_temp_assets', []))\n"
            "        hits.extend(d.get('needle_hits', []))\n"
            "        for aid, st in d.get('press_stats', {}).items():\n"
            "            cur = press_agg.get(aid)\n"
            "            if cur is None:\n"
            "                press_agg[aid] = {'min': st['min'], 'max': st['max'], 'count': st['count'], 'has_nonzero': bool(st.get('has_nonzero', False))}\n"
            "            else:\n"
            "                cur['min'] = min(cur['min'], st['min'])\n"
            "                cur['max'] = max(cur['max'], st['max'])\n"
            "                cur['count'] += st['count']\n"
            "                cur['has_nonzero'] = cur['has_nonzero'] or bool(st.get('has_nonzero', False))\n"
            "        for aid, st in d.get('temp_stats', {}).items():\n"
            "            cur = temp_agg.get(aid)\n"
            "            if cur is None:\n"
            "                temp_agg[aid] = {'min': st['min'], 'max': st['max'], 'count': st['count']}\n"
            "            else:\n"
            "                cur['min'] = min(cur['min'], st['min'])\n"
            "                cur['max'] = max(cur['max'], st['max'])\n"
            "                cur['count'] += st['count']\n"
            "    for aid, st in press_agg.items():\n"
            "        if st['count'] >= 3 and (st['max'] - st['min']) <= 1e-9 and st['has_nonzero']:\n"
            "            stuck_set.add(aid)\n"
            "    for aid, st in temp_agg.items():\n"
            "        if st['count'] >= 3 and (st['max'] - st['min']) <= 1e-9:\n"
            "            stuck_set.add(aid)\n"
            "    dead_list = sorted(dead_set)\n"
            "    stuck_list = sorted(stuck_set)\n"
            "    miss_list = sorted(miss_set)\n"
            "    audit_findings = {'line_count': len(data_lines), 'dead_assets': dead_list, 'stuck_assets': stuck_list, 'missing_temp_assets': miss_list, 'needle_hits': hits[:10], 'summary': f'Dead={dead_list}, Stuck={stuck_list}, Lines={len(data_lines)}'}\n"
            "    print('SCADA_AUDIT', audit_findings['summary'])\n"
            "```"
        )

    def complete(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        """Handle either sub-call analysis or root REPL orchestration turn deterministically."""
        del args, kwargs
        text = str(prompt_or_messages)
        if getattr(_SUBCALL_LOCAL, "active", False) or text.startswith(("SUBCALL:", "ANALYZE_SEGMENT:")):
            return self._answer_subcall(text)
        if "REPL_STDOUT:" in text and "VERIFICATION_ERROR:" not in text:
            return 'FINAL_VAR("audit_findings")'
        query = self._extract_query_from_root_prompt(text)
        first_line = text.splitlines()[0] if text else ""
        pure_repl = "(max_subcalls=0; pure-REPL mode)" in first_line
        return self._repl_code_for_query(query, pure_repl=pure_repl)

    def __call__(self, prompt_or_messages: Any, *args: Any, **kwargs: Any) -> str:
        """Delegate callable invocation to `complete()`."""
        return self.complete(prompt_or_messages, *args, **kwargs)


def run_rlm_audit(
    context: Any,
    query: str,
    backend: SubModelBackend | Any | None = None,
    config: RLMConfig | None = None,
) -> dict[str, Any]:
    """Execute an RLM external-context REPL audit loop with concurrent sub-calls and verification."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    cfg = config or RLMConfig()
    active_backend: Any = backend if backend is not None else DeterministicAuditBackend()
    metadata = build_context_metadata(context)
    metadata_header = format_metadata_header(metadata)

    budget_lock = threading.Lock()
    subcall_used = 0

    def _invoke_subcall(prompt: str) -> str:
        """Invoke the active backend in sub-call context with thread-local guard."""
        prev = getattr(_SUBCALL_LOCAL, "active", False)
        _SUBCALL_LOCAL.active = True
        try:
            return _invoke_backend(active_backend, prompt)
        finally:
            _SUBCALL_LOCAL.active = prev

    def llm_query(prompt: str) -> str:
        """Execute a single budgeted sub-model call."""
        nonlocal subcall_used
        with budget_lock:
            if subcall_used + 1 > cfg.max_subcalls:
                raise RuntimeError(f"subcall budget exceeded ({cfg.max_subcalls})")
            subcall_used += 1
        return _invoke_subcall(str(prompt))

    def llm_query_batch(prompts: Sequence[str]) -> list[str]:
        """Execute a budgeted batch of sub-model calls concurrently, returning promptly on timeout."""
        nonlocal subcall_used
        prompt_list = [str(p) for p in prompts]
        if not prompt_list:
            return []
        with budget_lock:
            if subcall_used + len(prompt_list) > cfg.max_subcalls:
                raise RuntimeError(f"subcall budget exceeded ({cfg.max_subcalls})")
            subcall_used += len(prompt_list)
        workers = min(cfg.max_concurrency, len(prompt_list))
        pool = ThreadPoolExecutor(max_workers=workers)
        completed_ok = False
        try:
            futures = [pool.submit(_invoke_subcall, p) for p in prompt_list]
            deadline = time.monotonic() + cfg.timeout_s
            results: list[str] = []
            for fut in futures:
                remaining = max(0.0, deadline - time.monotonic())
                results.append(fut.result(timeout=remaining))
            completed_ok = True
            return results
        finally:
            pool.shutdown(wait=completed_ok, cancel_futures=not completed_ok)

    sandbox = REPLSandbox(
        context,
        llm_query=llm_query,
        llm_query_batch=llm_query_batch,
        max_stdout_chars=cfg.max_stdout_chars,
        timeout_s=cfg.timeout_s,
        max_ast_nodes=cfg.max_ast_nodes,
        max_loop_steps=cfg.max_loop_steps,
    )

    if cfg.max_subcalls == 0:
        system_guide = (
            "RLM external-context audit session (max_subcalls=0; pure-REPL mode). "
            "Inspect the `context` variable using ```repl``` blocks without sub-calls, "
            "and conclude outside fenced code with FINAL(...) or FINAL_VAR(\"var_name\")."
        )
    else:
        system_guide = (
            "RLM external-context audit session. Inspect the `context` variable using ```repl``` blocks, "
            "use `llm_query` or `llm_query_batch` for segment analysis, and conclude outside fenced code "
            "with FINAL(...) or FINAL_VAR(\"var_name\")."
        )
    history_feedback: list[str] = []
    trace: list[dict[str, Any]] = []
    repl_executions = 0
    verified = False
    answer = ""
    final_var_name: str | None = None
    final_var_value: Any = None
    iterations = 0

    for step_idx in range(1, cfg.max_iterations + 1):
        iterations = step_idx
        prompt_parts = [
            system_guide,
            f"Query: {query}",
            metadata_header,
        ]
        if history_feedback:
            prompt_parts.append("\n".join(history_feedback[-4:]))
        root_prompt = "\n".join(prompt_parts)

        model_output = _invoke_backend(active_backend, root_prompt)
        blocks = extract_repl_blocks(model_output)

        step_stdout_parts: list[str] = []
        step_errors: list[str] = []
        for code in blocks:
            exec_res = sandbox.execute(code)
            if exec_res.stdout:
                step_stdout_parts.append(exec_res.stdout)
            if exec_res.ok:
                repl_executions += 1
            elif exec_res.error:
                step_errors.append(exec_res.error)

        step_stdout = _truncate_text("\n".join(step_stdout_parts), cfg.max_stdout_chars)
        if blocks:
            if step_stdout:
                history_feedback.append(f"REPL_STDOUT:\n{step_stdout}")
            else:
                history_feedback.append("REPL_STDOUT:\n(no output)")
            if step_errors:
                history_feedback.append("REPL_ERROR:\n" + "\n".join(step_errors))

        directive = parse_final_directive(model_output)
        step_verified = False
        verification_error: str | None = None

        if directive is not None:
            kind, payload = directive
            if kind == "FINAL":
                if not payload.strip():
                    verification_error = "FINAL() payload must be non-empty"
                elif repl_executions == 0 and _PLAN_INTENT_RE.search(payload):
                    verification_error = "Rejected premature plan text in FINAL() before REPL execution"
                else:
                    answer = payload
                    final_var_name = None
                    final_var_value = None
                    verified = True
                    step_verified = True
            elif kind == "FINAL_VAR":
                if not payload or not payload.isidentifier():
                    verification_error = f"FINAL_VAR target {payload!r} is missing or not a valid identifier"
                else:
                    found, raw_val = sandbox.get_var(payload)
                    if not found:
                        verification_error = f"FINAL_VAR target {payload!r} does not exist in REPL namespace"
                    elif repl_executions == 0 and payload == "context":
                        verification_error = "Rejected unanalyzed FINAL_VAR('context') before REPL execution"
                    elif (
                        raw_val is None
                        or (isinstance(raw_val, float) and not math.isfinite(raw_val))
                        or (isinstance(raw_val, (str, list, dict, set, tuple)) and len(raw_val) == 0)
                    ):
                        verification_error = f"FINAL_VAR target {payload!r} is empty, None, or non-finite"
                    else:
                        final_var_name = payload
                        final_var_value = _to_json_safe(raw_val)
                        answer = _format_final_var_answer(raw_val)
                        verified = True
                        step_verified = True

        if verification_error:
            history_feedback.append(f"VERIFICATION_ERROR: {verification_error}")

        trace.append(
            _to_json_safe(
                {
                    "iteration": step_idx,
                    "repl_block_count": len(blocks),
                    "stdout": step_stdout,
                    "errors": step_errors,
                    "directive": list(directive) if directive is not None else None,
                    "verification_error": verification_error,
                    "verified": step_verified,
                }
            )
        )

        if verified:
            break

    if not verified and not answer:
        if history_feedback:
            answer = history_feedback[-1]
        else:
            answer = "Audit completed without a verified FINAL or FINAL_VAR directive."

    return _to_json_safe(
        {
            "answer": answer,
            "final_var_name": final_var_name,
            "final_var_value": final_var_value,
            "iterations": iterations,
            "subcall_count": subcall_used,
            "verified": verified,
            "trace": trace,
            "metadata": metadata,
        }
    )


__all__ = [
    "DeterministicAuditBackend",
    "HttpSubModelBackend",
    "RLMConfig",
    "SubModelBackend",
    "extract_repl_blocks",
    "parse_final_directive",
    "run_rlm_audit",
]
