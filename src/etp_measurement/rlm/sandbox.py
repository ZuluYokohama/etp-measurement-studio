"""AST-restricted external-context Python REPL sandbox for RLM execution."""

from __future__ import annotations

import ast
import codecs
import io
import json
import math
import re
import statistics
import threading
import time
import unicodedata
from collections.abc import Callable, ItemsView, MappingView, Sequence
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

SAFE_MODULES: frozenset[str] = frozenset({"re", "json", "math", "statistics"})

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "ctypes",
        "importlib",
        "shutil",
        "pathlib",
        "builtins",
        "io",
        "pty",
        "inspect",
        "gc",
        "multiprocessing",
        "threading",
        "urllib",
        "http",
        "pickle",
        "marshal",
        "code",
        "codeop",
        "signal",
        "resource",
        "fcntl",
        "mmap",
        "tempfile",
        "glob",
        "sqlite3",
        "ssl",
        "runpy",
        "pkgutil",
        "types",
        "operator",
        "functools",
    }
)

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "__class__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__closure__",
        "__code__",
        "__builtins__",
        "__dict__",
        "__init__",
        "__new__",
        "__import__",
        "__loader__",
        "__spec__",
        "__package__",
        "__cached__",
        "__file__",
        "__name__",
        "__qualname__",
        "__self__",
        "__func__",
        "__wrapped__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "tb_frame",
        "tb_next",
        "tb_lineno",
        "tb_lasti",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "sys",
        "modules",
        "builtins",
        "format",
        "format_map",
        "mro",
        "scanner",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "type",
        "object",
        "memoryview",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "BaseException",
        "__builtins__",
        "__loader__",
        "__spec__",
        "exit",
        "quit",
        "help",
        "__rlm_tick__",
        "__rlm_pow__",
        "__rlm_lshift__",
        "__rlm_mul__",
        "__rlm_add__",
        "__rlm_iadd__",
        "__rlm_sub_add__",
        "__rlm_sub__",
        "__rlm_isub__",
        "__rlm_sub_sub__",
        "__rlm_floordiv__",
        "__rlm_ifloordiv__",
        "__rlm_sub_floordiv__",
        "__rlm_method_call__",
        "__rlm_get_method__",
        "__rlm_fstr__",
        "__rlm_format__",
        "__rlm_mod__",
        "__rlm_imod__",
        "__rlm_sub_mod__",
        "__rlm_build_seq__",
        "__rlm_target__",
    }
)

ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.Expr,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Return,
    ast.If,
    ast.For,
    ast.While,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Import,
    ast.ImportFrom,
    ast.alias,
    ast.Try,
    ast.ExceptHandler,
    ast.Raise,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Lambda,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.List,
    ast.Tuple,
    ast.Set,
    ast.Dict,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.comprehension,
    ast.Starred,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.LShift,
    ast.RShift,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)

_MAX_RANGE_LEN = 1_000_000
_MAX_EXPONENT = 1000
_MAX_LSHIFT = 1024
_MAX_BIT_RESULT = 4096
_MAX_ALLOC_LEN = 2_000_000
_MAX_REGEX_LEN = 1000
_MAX_FACTORIAL = 1000
_MAX_COMB_N = 10_000
_MAX_MOD_POW_EXP = 1_000_000
_INTERNAL_NAMESPACE_KEYS: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__rlm_tick__",
        "__rlm_pow__",
        "__rlm_lshift__",
        "__rlm_mul__",
        "__rlm_add__",
        "__rlm_iadd__",
        "__rlm_sub_add__",
        "__rlm_sub__",
        "__rlm_isub__",
        "__rlm_sub_sub__",
        "__rlm_floordiv__",
        "__rlm_ifloordiv__",
        "__rlm_sub_floordiv__",
        "__rlm_method_call__",
        "__rlm_get_method__",
        "__rlm_fstr__",
        "__rlm_format__",
        "__rlm_mod__",
        "__rlm_imod__",
        "__rlm_sub_mod__",
        "__rlm_build_seq__",
        "__rlm_target__",
        "context",
        "re",
        "json",
        "math",
        "statistics",
        "llm_query",
        "llm_query_batch",
    }
)
_GUARDED_METHODS: frozenset[str] = frozenset(
    {
        "join",
        "extend",
        "zfill",
        "center",
        "ljust",
        "rjust",
        "replace",
        "expandtabs",
        "translate",
        "upper",
        "lower",
        "casefold",
        "swapcase",
        "title",
        "capitalize",
        "splitlines",
        "split",
        "rsplit",
        "encode",
        "decode",
        "from_bytes",
        "to_bytes",
        "hex",
        "fromhex",
        "sub",
        "subn",
        "findall",
        "expand",
    }
)
_MAX_OPTIONAL_CHAIN = 8
_MAX_JSON_INDENT = 16
_MAX_INT_STR_LEN = 65_536
_FORMAT_WIDTH_RE = re.compile(r"\d+")
_PERCENT_SPEC_RE = re.compile(
    r"%(?:\((?P<key>[^)]*)\))?[#0\- +]*(?P<width>\*|\d+)?(?:\.(?P<prec>\*|\d+))?[hlL]?(?P<conv>[diouxXeEfFgGcrsab%])"
)
_ACTIVE_TICK_LOCAL = threading.local()


class SandboxSecurityError(Exception):
    """Raised when sandboxed REPL code violates AST, import, resource, or security policy."""


class _SandboxAbort(BaseException):
    """Internal non-Exception abort signal that cannot be caught by `except Exception:`."""

    def __init__(self, public_exc: Exception) -> None:
        """Store the public exception (`SandboxSecurityError` or `TimeoutError`) to surface."""
        super().__init__(str(public_exc))
        self.public_exc = public_exc


_MODULE_PROXY_DATA: WeakKeyDictionary[Any, tuple[str, dict[str, Any]]] = WeakKeyDictionary()
_CALLABLE_PROXY_DATA: WeakKeyDictionary[Any, tuple[str, Callable[..., Any]]] = WeakKeyDictionary()


class _ReadOnlyModuleProxy:
    """Immutable read-only module proxy exposing only an explicit safe allowlist."""

    __slots__ = ("__weakref__",)

    def __init__(self, module_name: str, exports: dict[str, Any]) -> None:
        """Register an immutable proxy mapping for `module_name`."""
        _MODULE_PROXY_DATA[self] = (module_name, dict(exports))

    def __getattribute__(self, name: str) -> Any:
        """Return an allowlisted attribute or raise `AttributeError`."""
        module_name, exports = _MODULE_PROXY_DATA[self]
        if name in exports:
            return exports[name]
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Block attribute assignment on read-only module proxies."""
        del name, value
        module_name, _ = _MODULE_PROXY_DATA[self]
        raise SandboxSecurityError(f"Blocked mutation on read-only module proxy {module_name!r}")

    def __delattr__(self, name: str) -> None:
        """Block attribute deletion on read-only module proxies."""
        del name
        module_name, _ = _MODULE_PROXY_DATA[self]
        raise SandboxSecurityError(f"Blocked attribute deletion on read-only module proxy {module_name!r}")

    def __dir__(self) -> list[str]:
        """List only the explicitly allowlisted exports."""
        _, exports = _MODULE_PROXY_DATA[self]
        return sorted(exports.keys())

    def __repr__(self) -> str:
        """Return a safe representation of the read-only module proxy."""
        module_name, _ = _MODULE_PROXY_DATA[self]
        return f"<read-only module {module_name!r}>"


class _SandboxCallableProxy:
    """Opaque callable wrapper preventing inspection of host closures or attributes."""

    __slots__ = ("__weakref__",)

    def __init__(self, name: str, fn: Callable[..., Any]) -> None:
        """Register an opaque callable proxy for `name`."""
        _CALLABLE_PROXY_DATA[self] = (name, fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped callable transparently."""
        _, fn = _CALLABLE_PROXY_DATA[self]
        return fn(*args, **kwargs)

    def __getattribute__(self, name: str) -> Any:
        """Block all attribute inspection on opaque sandbox callables."""
        proxy_name, _ = _CALLABLE_PROXY_DATA[self]
        raise AttributeError(f"{proxy_name!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Block attribute mutation on opaque sandbox callables."""
        del name, value
        proxy_name, _ = _CALLABLE_PROXY_DATA[self]
        raise SandboxSecurityError(f"Blocked mutation on {proxy_name!r}")

    def __delattr__(self, name: str) -> None:
        """Block attribute deletion on opaque sandbox callables."""
        del name
        proxy_name, _ = _CALLABLE_PROXY_DATA[self]
        raise SandboxSecurityError(f"Blocked attribute deletion on {proxy_name!r}")

    def __repr__(self) -> str:
        """Return a safe representation without leaking callable metadata."""
        proxy_name, _ = _CALLABLE_PROXY_DATA[self]
        return f"<sandbox function {proxy_name}>"


class _ImmutableExceptionMeta(type):
    """Metaclass blocking attribute assignment and deletion on sandbox exception classes."""

    def __setattr__(cls, name: str, value: Any) -> None:
        """Block attribute mutation on sandbox exception classes."""
        del name, value
        raise SandboxSecurityError(f"Blocked mutation on {cls.__name__!r}")

    def __delattr__(cls, name: str) -> None:
        """Block attribute deletion on sandbox exception classes."""
        del name
        raise SandboxSecurityError(f"Blocked attribute deletion on {cls.__name__!r}")


class _SandboxReError(re.error, metaclass=_ImmutableExceptionMeta):
    """Immutable sandbox exception subclassing `re.error`."""


class _SandboxJSONDecodeError(json.JSONDecodeError, metaclass=_ImmutableExceptionMeta):
    """Immutable sandbox exception subclassing `json.JSONDecodeError`."""


class _SandboxStatisticsError(statistics.StatisticsError, metaclass=_ImmutableExceptionMeta):
    """Immutable sandbox exception subclassing `statistics.StatisticsError`."""


_NORMALDIST_PROXY_EXPORTS: dict[str, Any] = {}


class _SandboxNormalDistProxy:
    """Immutable proxy for `statistics.NormalDist` blocking class attribute mutation."""

    __slots__ = ("__weakref__",)

    def __call__(self, mu: float = 0.0, sigma: float = 1.0) -> statistics.NormalDist:
        """Construct a `statistics.NormalDist` instance with translated `StatisticsError`."""
        try:
            return statistics.NormalDist(mu, sigma)
        except statistics.StatisticsError as exc:
            raise _SandboxStatisticsError(*exc.args) from None

    def __getattribute__(self, name: str) -> Any:
        """Expose only allowlisted `NormalDist` classmethods (`from_samples`)."""
        if name in _NORMALDIST_PROXY_EXPORTS:
            return _NORMALDIST_PROXY_EXPORTS[name]
        raise AttributeError(f"'statistics.NormalDist' has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Block attribute assignment on `statistics.NormalDist` proxy."""
        del name, value
        raise SandboxSecurityError("Blocked mutation on 'statistics.NormalDist'")

    def __delattr__(self, name: str) -> None:
        """Block attribute deletion on `statistics.NormalDist` proxy."""
        del name
        raise SandboxSecurityError("Blocked attribute deletion on 'statistics.NormalDist'")

    def __repr__(self) -> str:
        """Return a safe representation of the `NormalDist` proxy."""
        return "<sandbox class 'statistics.NormalDist'>"


def _normaldist_from_samples(data: Any) -> statistics.NormalDist:
    """Wrap `statistics.NormalDist.from_samples` with translated `StatisticsError`."""
    try:
        return statistics.NormalDist.from_samples(data)
    except statistics.StatisticsError as exc:
        raise _SandboxStatisticsError(*exc.args) from None


_NORMALDIST_PROXY_EXPORTS["from_samples"] = _SandboxCallableProxy(
    "statistics.NormalDist.from_samples",
    _normaldist_from_samples,
)
_SANDBOX_NORMAL_DIST = _SandboxNormalDistProxy()
_DICT_ITEM_VIEW_TYPE: type[Any] = type({}.items())
_DICT_VIEW_TYPES: tuple[type[Any], ...] = (
    type({}.keys()),
    type({}.values()),
    _DICT_ITEM_VIEW_TYPE,
)
_SANDBOX_PROXY_TYPES: tuple[type[Any], ...] = (
    _ReadOnlyModuleProxy,
    _SandboxCallableProxy,
    _SandboxNormalDistProxy,
)


def _is_mapping_view(obj: Any) -> bool:
    """Return True if `obj` is a dict view or `MappingView` without invoking proxy `__getattribute__`."""
    if isinstance(obj, _DICT_VIEW_TYPES):
        return True
    if type(obj) in _SANDBOX_PROXY_TYPES:
        return False
    return isinstance(obj, MappingView)


def _is_items_view(obj: Any) -> bool:
    """Return True if `obj` is a `dict_items` or `ItemsView` without invoking proxy `__getattribute__`."""
    if isinstance(obj, _DICT_ITEM_VIEW_TYPE):
        return True
    if type(obj) in _SANDBOX_PROXY_TYPES:
        return False
    return isinstance(obj, ItemsView)


def _call_active_tick() -> None:
    """Invoke the active execution tick callback when running inside `REPLSandbox.execute`."""
    tick_fn = getattr(_ACTIVE_TICK_LOCAL, "tick", None)
    if tick_fn is not None:
        tick_fn()


def _consume_quantifier(pattern: str, idx: int) -> int:
    """Return index immediately after a regex quantifier starting at `idx`, or `idx` if none."""
    n = len(pattern)
    if idx >= n:
        return idx
    ch = pattern[idx]
    end = idx
    if ch in {"*", "+", "?"}:
        end = idx + 1
    elif ch == "{":
        close = pattern.find("}", idx + 1)
        if close == -1:
            return idx
        body = pattern[idx + 1 : close]
        if not re.fullmatch(r"(?:\d+(?:,\d*)?|,\d*)", body):
            return idx
        end = close + 1
    else:
        return idx
    if end < n and pattern[end] in {"?", "+"}:
        end += 1
    return end


def _is_repeating_quantifier(q_text: str) -> bool:
    """Return True if quantifier `q_text` permits 2 or more repetitions."""
    if not q_text:
        return False
    if q_text[0] in {"+", "*"}:
        return True
    if q_text[0] == "?":
        return False
    if q_text[0] == "{":
        close = q_text.find("}")
        if close == -1:
            return False
        body = q_text[1:close]
        if "," not in body:
            return int(body) >= 2
        _, hi = body.split(",", 1)
        if not hi:
            return True
        return int(hi) >= 2
    return False


def _is_variable_repeating_quantifier(q_text: str) -> bool:
    """Return True if quantifier `q_text` has a variable repetition count allowing `>= 2`."""
    if not q_text:
        return False
    if q_text[0] in {"+", "*"}:
        return True
    if q_text[0] == "?":
        return False
    if q_text[0] == "{":
        close = q_text.find("}")
        if close == -1:
            return False
        body = q_text[1:close]
        if "," not in body:
            return False
        lo_s, hi_s = body.split(",", 1)
        lo = int(lo_s) if lo_s else 0
        if not hi_s:
            return True
        hi = int(hi_s)
        return hi > lo and hi >= 2
    return False


def _is_nullable_quantifier(q_text: str) -> bool:
    """Return True if quantifier `q_text` permits zero repetitions (`?`, `*`, `{0,...}`, `{,...}`)."""
    if not q_text:
        return False
    if q_text[0] in {"?", "*"}:
        return True
    if q_text[0] == "{":
        close = q_text.find("}")
        if close == -1:
            return False
        body = q_text[1:close]
        lo_s = body.split(",", 1)[0]
        return (int(lo_s) if lo_s else 0) == 0
    return False


def _inline_flag_directive(pat: str, open_idx: int) -> tuple[int, str] | None:
    """Return `(close_idx, flag_body)` if `open_idx` starts a standalone `(?flags)` directive."""
    n = len(pat)
    if open_idx + 2 >= n or pat[open_idx : open_idx + 2] != "(?":
        return None
    pos = open_idx + 2
    while pos < n and pat[pos] in "aiLmsux-":
        pos += 1
    if pos > open_idx + 2 and pos < n and pat[pos] == ")":
        return pos, pat[open_idx + 2 : pos]
    return None


def _group_prefix_info(pat: str, open_idx: int) -> tuple[int, bool, bool | None, bool | None]:
    """Return `(body_start, is_assertion, ic_override, verbose_override)` for a `(` group at `open_idx`."""
    n = len(pat)
    if open_idx + 1 >= n or pat[open_idx + 1] != "?":
        return open_idx + 1, False, None, None
    if open_idx + 2 >= n:
        return open_idx + 2, False, None, None
    nxt = pat[open_idx + 2]
    if nxt in {":", ">"}:
        return open_idx + 3, False, None, None
    if nxt in {"=", "!"}:
        return open_idx + 3, True, None, None
    if nxt == "<" and open_idx + 3 < n and pat[open_idx + 3] in {"=", "!"}:
        return open_idx + 4, True, None, None
    if nxt == "P" and open_idx + 3 < n and pat[open_idx + 3] == "<":
        gt = pat.find(">", open_idx + 4)
        return (gt + 1 if gt != -1 else open_idx + 4), False, None, None
    pos = open_idx + 2
    flag_chars: list[str] = []
    while pos < n and pat[pos] in "aiLmsux-":
        flag_chars.append(pat[pos])
        pos += 1
    if pos < n and pat[pos] == ":":
        on_flags, _, off_flags = "".join(flag_chars).partition("-")
        ic_override = True if "i" in on_flags else (False if "i" in off_flags else None)
        vx_override = True if "x" in on_flags else (False if "x" in off_flags else None)
        return pos + 1, False, ic_override, vx_override
    return open_idx + 2, False, None, None


def _find_matching_paren(pat: str, open_idx: int, *, is_bytes: bool = False) -> int:
    """Find the matching `)` for `(` at `open_idx`, respecting escapes and character classes."""
    depth = 0
    in_cc = False
    cc_start = False
    i = open_idx
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "\\":
            i = _regex_escape_end(pat, i, in_char_class=in_cc, is_bytes=is_bytes)
            cc_start = False
            continue
        if in_cc:
            if ch == "]" and not cc_start:
                in_cc = False
            elif ch == "^" and cc_start:
                pass
            else:
                cc_start = False
            i += 1
            continue
        if ch == "[":
            in_cc = True
            cc_start = True
            i += 1
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _parse_char_class(
    pat: str,
    start: int,
    *,
    is_bytes: bool = False,
) -> tuple[set[str] | None, int]:
    """Parse a `[...]` character class starting at `start`, returning `(chars_or_none, end_idx)`."""
    n = len(pat)
    i = start + 1
    negated = False
    if i < n and pat[i] == "^":
        negated = True
        i += 1
    broad = negated
    first = True
    tokens: list[tuple[str, str | set[str]]] = []
    while i < n:
        ch = pat[i]
        if ch == "]" and not first:
            end_idx = i + 1
            break
        first = False
        if ch == "\\":
            if i + 1 >= n:
                return None, n
            esc = pat[i + 1]
            if esc in {"D", "S", "W"}:
                broad = True
                i += 2
            elif esc == "d":
                tokens.append(("set", set("0123456789")))
                i += 2
            elif esc == "s":
                tokens.append(("set", set(" \t\n\r\f\v")))
                i += 2
            elif esc == "w":
                tokens.append(("set", set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")))
                i += 2
            else:
                dec_ch, i = _decode_char_escape(
                    pat,
                    i,
                    in_char_class=True,
                    is_bytes=is_bytes,
                )
                if dec_ch is None:
                    broad = True
                else:
                    tokens.append(("lit", dec_ch))
        else:
            tokens.append(("raw", ch))
            i += 1
    else:
        return None, n

    if broad:
        return None, end_idx

    chars: set[str] = set()
    idx = 0
    while idx < len(tokens):
        if (
            idx + 2 < len(tokens)
            and tokens[idx + 1] == ("raw", "-")
            and tokens[idx][0] in {"raw", "lit"}
            and tokens[idx + 2][0] in {"raw", "lit"}
        ):
            lo_ch = str(tokens[idx][1])
            hi_ch = str(tokens[idx + 2][1])
            lo_ord, hi_ord = ord(lo_ch), ord(hi_ch)
            if hi_ord >= lo_ord:
                if hi_ord - lo_ord > 256:
                    return None, end_idx
                chars.update(chr(c) for c in range(lo_ord, hi_ord + 1))
            idx += 3
        else:
            kind, val = tokens[idx]
            if kind == "set" and isinstance(val, set):
                chars.update(val)
            elif isinstance(val, str):
                chars.add(val)
            idx += 1
    return chars, end_idx


def _split_top_level_branches(inner: str, *, is_bytes: bool = False) -> list[str]:
    """Split a group body string on top-level `|` characters outside escapes/classes/subgroups."""
    branches: list[str] = []
    depth = 0
    in_cc = False
    cc_start = False
    start = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "\\":
            i = _regex_escape_end(inner, i, in_char_class=in_cc, is_bytes=is_bytes)
            cc_start = False
            continue
        if in_cc:
            if ch == "]" and not cc_start:
                in_cc = False
            elif ch == "^" and cc_start:
                pass
            else:
                cc_start = False
            i += 1
            continue
        if ch == "[":
            in_cc = True
            cc_start = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "|" and depth == 0:
            branches.append(inner[start:i])
            start = i + 1
        i += 1
    branches.append(inner[start:])
    return branches


def _branch_first_chars(
    branch: str,
    *,
    ignore_case: bool = False,
    is_bytes: bool = False,
    _depth: int = 0,
) -> tuple[bool, set[str] | None]:
    """Compute `(can_match_empty, first_char_set_or_none)` for a regex alternation branch."""
    if _depth > 16:
        return True, None
    i = 0
    n = len(branch)
    first_chars: set[str] | None = set()

    def _merge(chars: set[str] | None) -> None:
        """Merge candidate starting characters into `first_chars`, preserving `None` wildcards."""
        nonlocal first_chars
        if chars is None or first_chars is None:
            first_chars = None
            return
        expanded = _expand_case_chars(chars, ignore_case, is_bytes=is_bytes)
        if expanded is None:
            first_chars = None
            return
        first_chars.update(expanded)

    while i < n:
        ch = branch[i]
        if ch in {"^", "$"}:
            i += 1
            continue
        atom_always_nullable = False
        atom_chars: set[str] | None
        if ch == "\\":
            if i + 1 >= n:
                return True, None
            is_anchor, atom_chars, atom_end = _parse_escape_atom(branch, i, is_bytes=is_bytes)
            if is_anchor:
                i = atom_end
                continue
        elif ch == "[":
            atom_chars, atom_end = _parse_char_class(branch, i, is_bytes=is_bytes)
        elif ch == "(":
            if i + 2 < n and branch[i + 1 : i + 3] == "?#":
                close_cmt = branch.find(")", i + 3)
                if close_cmt == -1:
                    return True, None
                i = close_cmt + 1
                continue
            if i + 4 <= n and branch[i : i + 4] == "(?P=":
                close_ref = branch.find(")", i + 4)
                if close_ref == -1:
                    return True, None
                atom_chars = None
                atom_end = close_ref + 1
            else:
                close_idx = _find_matching_paren(branch, i, is_bytes=is_bytes)
                if close_idx == -1:
                    return True, None
                body_start, is_assertion, ic_override, _ = _group_prefix_info(branch, i)
                if is_assertion:
                    return True, None
                inner = branch[body_start:close_idx]
                sub_branches = _split_top_level_branches(inner, is_bytes=is_bytes)
                sub_nullable = False
                sub_chars: set[str] | None = set()
                sub_ic = ignore_case if ic_override is None else ic_override
                for sub in sub_branches:
                    sn, sc = _branch_first_chars(
                        sub,
                        ignore_case=sub_ic,
                        is_bytes=is_bytes,
                        _depth=_depth + 1,
                    )
                    if sn:
                        sub_nullable = True
                    if sc is None or sub_chars is None:
                        sub_chars = None
                    else:
                        sub_chars.update(sc)
                atom_chars = sub_chars
                atom_always_nullable = sub_nullable
                atom_end = close_idx + 1
        elif ch == ".":
            atom_chars = None
            atom_end = i + 1
        else:
            atom_chars = {ch}
            atom_end = i + 1

        q_end = _consume_quantifier(branch, atom_end)
        q_text = branch[atom_end:q_end]
        q_nullable = _is_nullable_quantifier(q_text)
        _merge(atom_chars)
        if not (q_nullable or atom_always_nullable):
            return False, first_chars
        i = q_end

    return True, first_chars


def _branches_can_overlap(
    branches: list[str],
    *,
    ignore_case: bool = False,
    is_bytes: bool = False,
) -> bool:
    """Return True if any branch matches empty or any pair of branches can share a start char."""
    parsed = [
        _branch_first_chars(b, ignore_case=ignore_case, is_bytes=is_bytes)
        for b in branches
    ]
    for nullable, _ in parsed:
        if nullable:
            return True
    for idx_a in range(len(parsed)):
        chars_a = parsed[idx_a][1]
        if chars_a is None:
            return True
        for idx_b in range(idx_a + 1, len(parsed)):
            chars_b = parsed[idx_b][1]
            if chars_b is None or (chars_a & chars_b):
                return True
    return False


_ESC_CHAR_MAP: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "f": "\f",
    "v": "\v",
    "a": "\a",
}
_HEX_DIGITS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_OCT_DIGITS: frozenset[str] = frozenset("01234567")


def _decode_char_escape(
    pat: str,
    esc_idx: int,
    *,
    in_char_class: bool,
    is_bytes: bool,
) -> tuple[str | None, int]:
    """Decode a regex character escape at `esc_idx`, returning `(char_or_none, end_idx)`."""
    n = len(pat)
    if esc_idx + 1 >= n:
        return None, n
    esc = pat[esc_idx + 1]
    if esc in _ESC_CHAR_MAP:
        return _ESC_CHAR_MAP[esc], esc_idx + 2
    if in_char_class and esc == "b":
        return "\x08", esc_idx + 2
    if esc == "x":
        if (
            esc_idx + 3 < n
            and pat[esc_idx + 2] in _HEX_DIGITS
            and pat[esc_idx + 3] in _HEX_DIGITS
        ):
            return chr(int(pat[esc_idx + 2 : esc_idx + 4], 16)), esc_idx + 4
        j = esc_idx + 2
        while j < n and j < esc_idx + 4 and pat[j] in _HEX_DIGITS:
            j += 1
        return None, j
    if not is_bytes and esc == "u":
        if esc_idx + 5 < n and all(pat[k] in _HEX_DIGITS for k in range(esc_idx + 2, esc_idx + 6)):
            return chr(int(pat[esc_idx + 2 : esc_idx + 6], 16)), esc_idx + 6
        j = esc_idx + 2
        while j < n and j < esc_idx + 6 and pat[j] in _HEX_DIGITS:
            j += 1
        return None, j
    if not is_bytes and esc == "U":
        if esc_idx + 9 < n and all(pat[k] in _HEX_DIGITS for k in range(esc_idx + 2, esc_idx + 10)):
            val = int(pat[esc_idx + 2 : esc_idx + 10], 16)
            if val <= 0x10FFFF:
                return chr(val), esc_idx + 10
            return None, esc_idx + 10
        j = esc_idx + 2
        while j < n and j < esc_idx + 10 and pat[j] in _HEX_DIGITS:
            j += 1
        return None, j
    if not is_bytes and esc == "N":
        if esc_idx + 2 < n and pat[esc_idx + 2] == "{":
            close = pat.find("}", esc_idx + 3)
            if close != -1:
                name = pat[esc_idx + 3 : close]
                try:
                    return unicodedata.lookup(name), close + 1
                except (KeyError, TypeError, ValueError):
                    return None, close + 1
        return None, esc_idx + 2
    if in_char_class:
        if esc in _OCT_DIGITS:
            j = esc_idx + 2
            while j < n and j < esc_idx + 4 and pat[j] in _OCT_DIGITS:
                j += 1
            val = int(pat[esc_idx + 1 : j], 8)
            if val <= 0o377:
                return chr(val), j
            return None, j
        if "8" <= esc <= "9":
            return None, esc_idx + 2
    else:
        if esc == "0":
            j = esc_idx + 2
            while j < n and j < esc_idx + 4 and pat[j] in _OCT_DIGITS:
                j += 1
            return chr(int(pat[esc_idx + 1 : j], 8)), j
        if (
            "1" <= esc <= "7"
            and esc_idx + 3 < n
            and pat[esc_idx + 2] in _OCT_DIGITS
            and pat[esc_idx + 3] in _OCT_DIGITS
        ):
            val = int(pat[esc_idx + 1 : esc_idx + 4], 8)
            if val <= 0o377:
                return chr(val), esc_idx + 4
            return None, esc_idx + 4
    if ("a" <= esc <= "z") or ("A" <= esc <= "Z"):
        return None, esc_idx + 2
    return esc, esc_idx + 2


def _regex_escape_end(
    pat: str,
    esc_idx: int,
    *,
    in_char_class: bool,
    is_bytes: bool,
) -> int:
    """Return the index immediately after the regex escape sequence starting at `esc_idx`."""
    n = len(pat)
    if esc_idx + 1 >= n:
        return n
    esc = pat[esc_idx + 1]
    if not in_char_class and esc in {"b", "B", "A", "Z", "d", "D", "s", "S", "w", "W"}:
        return esc_idx + 2
    if in_char_class and esc in {"d", "D", "s", "S", "w", "W"}:
        return esc_idx + 2
    if not in_char_class and "1" <= esc <= "9":
        if (
            esc_idx + 3 < n
            and esc in _OCT_DIGITS
            and pat[esc_idx + 2] in _OCT_DIGITS
            and pat[esc_idx + 3] in _OCT_DIGITS
        ):
            return esc_idx + 4
        if esc_idx + 2 < n and "0" <= pat[esc_idx + 2] <= "9":
            return esc_idx + 3
        return esc_idx + 2
    _, end_idx = _decode_char_escape(
        pat,
        esc_idx,
        in_char_class=in_char_class,
        is_bytes=is_bytes,
    )
    return end_idx


def _expand_case_chars(
    chars: set[str] | None,
    ignore_case: bool,
    *,
    is_bytes: bool = False,
) -> set[str] | None:
    """Expand character set with case-insensitive variants (including Unicode `U+0130`/`U+0131` <-> `'i'`/`'I'`) when `ignore_case` is active."""
    if chars is None or not ignore_case:
        return chars
    expanded: set[str] = set()
    for ch in chars:
        if is_bytes:
            if "a" <= ch <= "z" or "A" <= ch <= "Z":
                expanded.add(ch.lower())
                expanded.add(ch.upper())
            else:
                expanded.add(ch)
        else:
            expanded.add(ch)
            expanded.add(ch.lower())
            expanded.add(ch.upper())
            expanded.add(ch.casefold())
            if ch in {"i", "I", "\u0130", "\u0131"}:
                expanded.update({"i", "I", "\u0130", "\u0131"})
    return expanded


def _parse_escape_atom(
    pat: str,
    esc_idx: int,
    *,
    is_bytes: bool = False,
) -> tuple[bool, set[str] | None, int]:
    """Parse an escape sequence at `esc_idx`, returning `(is_anchor, chars_or_none, end_idx)`."""
    n = len(pat)
    if esc_idx + 1 >= n:
        return True, None, esc_idx + 1
    esc = pat[esc_idx + 1]
    if esc in {"b", "B", "A", "Z"}:
        return True, None, esc_idx + 2
    if esc in {"D", "S", "W"}:
        return False, None, esc_idx + 2
    if esc == "d":
        return False, set("0123456789"), esc_idx + 2
    if esc == "s":
        return False, set(" \t\n\r\f\v"), esc_idx + 2
    if esc == "w":
        return (
            False,
            set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"),
            esc_idx + 2,
        )
    if "1" <= esc <= "9" and not (
        esc_idx + 3 < n
        and esc in _OCT_DIGITS
        and pat[esc_idx + 2] in _OCT_DIGITS
        and pat[esc_idx + 3] in _OCT_DIGITS
    ):
        if esc_idx + 2 < n and "0" <= pat[esc_idx + 2] <= "9":
            return False, None, esc_idx + 3
        return False, None, esc_idx + 2
    dec_ch, end_idx = _decode_char_escape(
        pat,
        esc_idx,
        in_char_class=False,
        is_bytes=is_bytes,
    )
    return False, None if dec_ch is None else {dec_ch}, end_idx


def _normalize_regex_for_validation(
    pat: str,
    *,
    verbose: bool = False,
    is_bytes: bool = False,
) -> str:
    """Strip `(?#...)` comments and unescaped `re.VERBOSE` whitespace/`#` comments outside `[...]`."""
    out: list[str] = []
    v_stack: list[bool] = [verbose]
    in_cc = False
    cc_start = False
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "\\":
            if i + 1 < n:
                esc_end = _regex_escape_end(
                    pat,
                    i,
                    in_char_class=in_cc,
                    is_bytes=is_bytes,
                )
                out.append(pat[i:esc_end])
                i = esc_end
            else:
                out.append(ch)
                i += 1
            cc_start = False
            continue
        if in_cc:
            out.append(ch)
            if ch == "]" and not cc_start:
                in_cc = False
            elif ch == "^" and cc_start:
                pass
            else:
                cc_start = False
            i += 1
            continue
        if ch == "[":
            in_cc = True
            cc_start = True
            out.append(ch)
            i += 1
            continue
        if ch == "(":
            if i + 2 < n and pat[i + 1 : i + 3] == "?#":
                close_cmt = pat.find(")", i + 3)
                if close_cmt == -1:
                    break
                i = close_cmt + 1
                continue
            if i + 4 <= n and pat[i : i + 4] == "(?P=":
                close_ref = pat.find(")", i + 4)
                if close_ref == -1:
                    out.append(pat[i:])
                    break
                out.append(pat[i : close_ref + 1])
                i = close_ref + 1
                continue
            directive = _inline_flag_directive(pat, i)
            if directive is not None:
                close_pos, flag_body = directive
                on_flags, _, off_flags = flag_body.partition("-")
                if "x" in on_flags:
                    v_stack[-1] = True
                elif "x" in off_flags:
                    v_stack[-1] = False
                out.append(pat[i : close_pos + 1])
                i = close_pos + 1
                continue
            body_start, _, _, vx_override = _group_prefix_info(pat, i)
            v_stack.append(v_stack[-1] if vx_override is None else vx_override)
            out.append(pat[i:body_start])
            i = body_start
            continue
        if ch == ")":
            if len(v_stack) > 1:
                v_stack.pop()
            out.append(ch)
            i += 1
            continue
        if v_stack[-1]:
            if ch in " \t\n\r\f\v":
                i += 1
                continue
            if ch == "#":
                nl = pat.find("\n", i + 1)
                i = nl + 1 if nl != -1 else n
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _chars_overlap(chars_a: set[str] | None, chars_b: set[str] | None) -> tuple[bool, set[str] | None]:
    """Return `(overlaps, common_chars)` for two regex atom character sets (`None` = wildcard)."""
    if chars_a is None:
        return True, chars_b
    if chars_b is None:
        return True, chars_a
    common = chars_a & chars_b
    return bool(common), common


def _union_chars(chars_a: set[str] | None, chars_b: set[str] | None) -> set[str] | None:
    """Return the union of two regex character sets (`None` represents wildcard)."""
    if chars_a is None or chars_b is None:
        return None
    return chars_a | chars_b


def _validate_regex_pattern(
    pattern: Any,
    *,
    ignore_case: bool = False,
    verbose: bool = False,
) -> None:
    """Reject overly long regexes, nested quantifiers, overlapping alternations, adjacent quantifiers, and long optional chains."""
    raw = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
    is_bytes = isinstance(raw, bytes)
    if is_bytes:
        if len(raw) > _MAX_REGEX_LEN:
            raise SandboxSecurityError(
                f"Blocked regex pattern length {len(raw)} exceeding {_MAX_REGEX_LEN}"
            )
        pat = raw.decode("latin-1")
    elif isinstance(raw, str):
        if len(raw) > _MAX_REGEX_LEN:
            raise SandboxSecurityError(
                f"Blocked regex pattern length {len(raw)} exceeding {_MAX_REGEX_LEN}"
            )
        pat = raw
    else:
        return

    if isinstance(pattern, re.Pattern):
        if pattern.flags & re.IGNORECASE:
            ignore_case = True
        if pattern.flags & re.VERBOSE:
            verbose = True

    pat = _normalize_regex_for_validation(pat, verbose=verbose, is_bytes=is_bytes)

    def _new_state(*, ic: bool, is_assertion: bool = False, branch_start: int = 0) -> dict[str, Any]:
        """Create a regex validation frame state dictionary."""
        return {
            "has_quantifier": False,
            "has_overlapping_alt": False,
            "branches": [],
            "branch_start": branch_start,
            "ignore_case": ic,
            "is_assertion": is_assertion,
            "at_branch_start": True,
            "cur_lead_set": False,
            "cur_lead_chars": set(),
            "trail_set": False,
            "trail_chars": set(),
            "branch_leads": [],
            "branch_trails": [],
            "opt_len": 0,
            "opt_common": set(),
            "alt_chain_len": 0,
            "alt_chars": set(),
            "branch_all_nullable": True,
        }

    top_state = _new_state(ic=ignore_case)
    stack: list[dict[str, Any]] = []

    def _cur_state() -> dict[str, Any]:
        """Return the active innermost group frame or the top-level state."""
        return stack[-1] if stack else top_state

    def _finish_branch(state: dict[str, Any]) -> None:
        """Record the completed branch's leading/trailing variable-quantifier state and reset for next branch."""
        state["branch_leads"].append((state["cur_lead_set"], state["cur_lead_chars"]))
        state["branch_trails"].append((state["trail_set"], state["trail_chars"]))
        state["at_branch_start"] = True
        state["cur_lead_set"] = False
        state["cur_lead_chars"] = set()
        state["trail_set"] = False
        state["trail_chars"] = set()
        state["opt_len"] = 0
        state["opt_common"] = set()
        state["alt_chain_len"] = 0
        state["alt_chars"] = set()
        state["branch_all_nullable"] = True

    def _record_segment(
        *,
        lead_var_set: bool,
        lead_var_chars: set[str] | None,
        trail_var_set: bool,
        trail_var_chars: set[str] | None,
        opt_count: int,
        opt_chars: set[str] | None,
        alt_count: int,
        alt_chars: set[str] | None,
        seg_chars: set[str] | None,
        is_all_nullable: bool,
        has_q: bool,
    ) -> None:
        """Record an atom or group segment into the active frame and reject ReDoS collisions."""
        state = _cur_state()
        if has_q and stack:
            state["has_quantifier"] = True

        if state["trail_set"] and lead_var_set:
            overlaps, _ = _chars_overlap(state["trail_chars"], lead_var_chars)
            if overlaps:
                raise SandboxSecurityError(
                    "Blocked potential ReDoS adjacent overlapping-quantifier regex pattern"
                )

        if state["at_branch_start"] or state["branch_all_nullable"]:
            state["at_branch_start"] = False
            if lead_var_set:
                if not state["cur_lead_set"]:
                    state["cur_lead_set"] = True
                    state["cur_lead_chars"] = lead_var_chars
                else:
                    state["cur_lead_chars"] = _union_chars(state["cur_lead_chars"], lead_var_chars)

        if not is_all_nullable:
            if trail_var_set:
                state["trail_set"] = True
                state["trail_chars"] = trail_var_chars
            else:
                state["trail_set"] = False
                state["trail_chars"] = set()
        elif trail_var_set:
            if state["trail_set"]:
                state["trail_chars"] = _union_chars(state["trail_chars"], trail_var_chars)
            else:
                state["trail_set"] = True
                state["trail_chars"] = trail_var_chars

        if opt_count > 0:
            if state["opt_len"] == 0:
                state["opt_len"] = opt_count
                state["opt_common"] = opt_chars
            else:
                overlaps, new_common = _chars_overlap(state["opt_common"], opt_chars)
                if overlaps:
                    state["opt_len"] += opt_count
                    state["opt_common"] = new_common
                else:
                    state["opt_len"] = opt_count
                    state["opt_common"] = opt_chars
            if state["opt_len"] >= _MAX_OPTIONAL_CHAIN:
                raise SandboxSecurityError(
                    "Blocked potential ReDoS optional-quantifier chain regex pattern"
                )
        elif not is_all_nullable:
            state["opt_len"] = 0
            state["opt_common"] = set()

        if alt_count > 0:
            if state["alt_chain_len"] == 0:
                state["alt_chain_len"] = alt_count
                state["alt_chars"] = alt_chars
            else:
                overlaps, _ = _chars_overlap(state["alt_chars"], alt_chars)
                if overlaps:
                    state["alt_chain_len"] += alt_count
                    state["alt_chars"] = _union_chars(state["alt_chars"], alt_chars)
                else:
                    state["alt_chain_len"] = alt_count
                    state["alt_chars"] = alt_chars
            if state["alt_chain_len"] >= _MAX_OPTIONAL_CHAIN:
                raise SandboxSecurityError(
                    "Blocked potential ReDoS overlapping-alternation chain regex pattern"
                )
        elif not is_all_nullable:
            overlaps, _ = (
                _chars_overlap(state["alt_chars"], seg_chars)
                if state["alt_chain_len"] > 0
                else (False, set())
            )
            if not overlaps:
                state["alt_chain_len"] = 0
                state["alt_chars"] = set()

        if not is_all_nullable:
            state["branch_all_nullable"] = False

    def _record_atom(atom_chars: set[str] | None, q_text: str, *, ic: bool) -> None:
        """Record a single quantified atom into the active validation frame."""
        exp_chars = _expand_case_chars(atom_chars, ic, is_bytes=is_bytes)
        is_var = _is_variable_repeating_quantifier(q_text)
        is_null = _is_nullable_quantifier(q_text)
        _record_segment(
            lead_var_set=is_var,
            lead_var_chars=exp_chars if is_var else set(),
            trail_var_set=is_var,
            trail_var_chars=exp_chars if is_var else set(),
            opt_count=1 if is_null else 0,
            opt_chars=exp_chars if is_null else set(),
            alt_count=0,
            alt_chars=set(),
            seg_chars=exp_chars,
            is_all_nullable=is_null,
            has_q=is_var or is_null,
        )

    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        cur_ic = bool(_cur_state()["ignore_case"])
        if ch == "\\":
            is_anchor, atom_chars, atom_end = _parse_escape_atom(pat, i, is_bytes=is_bytes)
            if is_anchor:
                i = atom_end
                continue
            q_end = _consume_quantifier(pat, atom_end)
            _record_atom(atom_chars, pat[atom_end:q_end], ic=cur_ic)
            i = q_end
            continue
        if ch == "[":
            atom_chars, atom_end = _parse_char_class(pat, i, is_bytes=is_bytes)
            q_end = _consume_quantifier(pat, atom_end)
            _record_atom(atom_chars, pat[atom_end:q_end], ic=cur_ic)
            i = q_end
            continue
        if ch == "(":
            if i + 2 < n and pat[i + 1 : i + 3] == "?#":
                close_cmt = pat.find(")", i + 3)
                if close_cmt == -1:
                    break
                i = close_cmt + 1
                continue
            if i + 4 <= n and pat[i : i + 4] == "(?P=":
                close_ref = pat.find(")", i + 4)
                if close_ref == -1:
                    break
                atom_end = close_ref + 1
                q_end = _consume_quantifier(pat, atom_end)
                _record_atom(None, pat[atom_end:q_end], ic=cur_ic)
                i = q_end
                continue
            directive = _inline_flag_directive(pat, i)
            if directive is not None:
                close_pos, flag_body = directive
                on_flags, _, off_flags = flag_body.partition("-")
                if "i" in on_flags:
                    _cur_state()["ignore_case"] = True
                elif "i" in off_flags:
                    _cur_state()["ignore_case"] = False
                i = close_pos + 1
                continue
            body_start, is_assertion, ic_override, _ = _group_prefix_info(pat, i)
            grp_ic = cur_ic if ic_override is None else ic_override
            stack.append(_new_state(ic=grp_ic, is_assertion=is_assertion, branch_start=body_start))
            i = body_start
            continue
        if ch == "|":
            state = _cur_state()
            state["branches"].append(pat[state["branch_start"] : i])
            state["branch_start"] = i + 1
            _finish_branch(state)
            i += 1
            continue
        if ch == ")":
            frame = stack.pop() if stack else _new_state(ic=top_state["ignore_case"], branch_start=i)
            frame["branches"].append(pat[frame["branch_start"] : i])
            single_branch_all_null = len(frame["branches"]) == 1 and bool(frame["branch_all_nullable"])
            single_opt_len = int(frame["opt_len"])
            single_opt_chars: set[str] | None = frame["opt_common"]
            single_alt_len = int(frame["alt_chain_len"]) if len(frame["branches"]) == 1 else 0
            single_alt_chars: set[str] | None = frame["alt_chars"] if len(frame["branches"]) == 1 else set()
            _finish_branch(frame)
            q_end = _consume_quantifier(pat, i + 1)
            has_outer_q = q_end > i + 1
            q_text = pat[i + 1 : q_end] if has_outer_q else ""
            if has_outer_q and frame["has_quantifier"]:
                raise SandboxSecurityError("Blocked potential ReDoS nested-quantifier regex pattern")
            frame_ic = bool(frame["ignore_case"])
            local_overlap = len(frame["branches"]) >= 2 and _branches_can_overlap(
                frame["branches"],
                ignore_case=frame_ic,
                is_bytes=is_bytes,
            )
            has_overlap = local_overlap or bool(frame["has_overlapping_alt"])
            if has_outer_q and _is_repeating_quantifier(q_text) and has_overlap:
                raise SandboxSecurityError(
                    "Blocked potential ReDoS overlapping-alternation regex pattern"
                )
            if stack:
                if (
                    frame["has_quantifier"]
                    or _is_variable_repeating_quantifier(q_text)
                    or _is_nullable_quantifier(q_text)
                ):
                    stack[-1]["has_quantifier"] = True
                if has_overlap:
                    stack[-1]["has_overlapping_alt"] = True
            if not frame.get("is_assertion", False):
                grp_chars: set[str] | None = set()
                grp_nullable = False
                for branch in frame["branches"]:
                    b_null, b_chars = _branch_first_chars(
                        branch,
                        ignore_case=frame_ic,
                        is_bytes=is_bytes,
                    )
                    if b_null:
                        grp_nullable = True
                    grp_chars = _union_chars(grp_chars, b_chars)
                exp_grp = _expand_case_chars(grp_chars, frame_ic, is_bytes=is_bytes)
                if has_outer_q:
                    is_var = _is_variable_repeating_quantifier(q_text)
                    is_null = _is_nullable_quantifier(q_text) or grp_nullable
                    _record_segment(
                        lead_var_set=is_var,
                        lead_var_chars=exp_grp if is_var else set(),
                        trail_var_set=is_var,
                        trail_var_chars=exp_grp if is_var else set(),
                        opt_count=1 if is_null else 0,
                        opt_chars=exp_grp if is_null else set(),
                        alt_count=1 if has_overlap else 0,
                        alt_chars=exp_grp if has_overlap else set(),
                        seg_chars=exp_grp,
                        is_all_nullable=is_null,
                        has_q=is_var or is_null,
                    )
                else:
                    lead_set = False
                    lead_chars: set[str] | None = set()
                    for b_has, b_chars in frame["branch_leads"]:
                        if b_has:
                            lead_chars = b_chars if not lead_set else _union_chars(lead_chars, b_chars)
                            lead_set = True
                    trail_set = False
                    trail_chars: set[str] | None = set()
                    for b_has, b_chars in frame["branch_trails"]:
                        if b_has:
                            trail_chars = b_chars if not trail_set else _union_chars(trail_chars, b_chars)
                            trail_set = True
                    if single_branch_all_null:
                        out_opt_count = single_opt_len
                        out_opt_chars = single_opt_chars
                    elif grp_nullable and (exp_grp is None or len(exp_grp) > 0):
                        out_opt_count = 1
                        out_opt_chars = exp_grp
                    else:
                        out_opt_count = 0
                        out_opt_chars = set()

                    if local_overlap:
                        out_alt_count = 1
                        out_alt_chars = exp_grp
                    elif single_alt_len > 0:
                        out_alt_count = single_alt_len
                        out_alt_chars = single_alt_chars
                    elif has_overlap:
                        out_alt_count = 1
                        out_alt_chars = exp_grp
                    else:
                        out_alt_count = 0
                        out_alt_chars = set()

                    _record_segment(
                        lead_var_set=lead_set,
                        lead_var_chars=lead_chars if lead_set else set(),
                        trail_var_set=trail_set,
                        trail_var_chars=trail_chars if trail_set else set(),
                        opt_count=out_opt_count,
                        opt_chars=out_opt_chars,
                        alt_count=out_alt_count,
                        alt_chars=out_alt_chars,
                        seg_chars=exp_grp,
                        is_all_nullable=grp_nullable,
                        has_q=bool(frame["has_quantifier"]),
                    )
            i = q_end if has_outer_q else i + 1
            continue
        if ch in {"^", "$"}:
            i += 1
            continue
        atom_chars = None if ch == "." else {ch}
        atom_end = i + 1
        q_end = _consume_quantifier(pat, atom_end)
        _record_atom(atom_chars, pat[atom_end:q_end], ic=cur_ic)
        i = q_end


def _parse_re_sub_template(
    repl: str | bytes | bytearray,
) -> tuple[int, dict[int | str, int]] | None:
    """Analytically parse a `re.sub` replacement template into `(literal_len, group_ref_counts)`."""
    tpl = repl.decode("latin-1") if isinstance(repl, (bytes, bytearray)) else repl
    n = len(tpl)
    literal_len = 0
    group_counts: dict[int | str, int] = {}
    i = 0
    while i < n:
        if i & 1023 == 0:
            _call_active_tick()
        ch = tpl[i]
        if ch != "\\":
            literal_len += 1
            i += 1
            continue
        if i + 1 >= n:
            return None
        esc = tpl[i + 1]
        if esc in {"a", "b", "f", "n", "r", "t", "v", "\\"}:
            literal_len += 1
            i += 2
        elif esc == "g":
            if i + 2 >= n or tpl[i + 2] != "<":
                return None
            gt = tpl.find(">", i + 3)
            if gt == -1:
                return None
            inner = tpl[i + 3 : gt]
            if not inner:
                return None
            grp: int | str = int(inner) if (inner.isascii() and inner.isdigit()) else inner
            group_counts[grp] = group_counts.get(grp, 0) + 1
            i = gt + 1
        elif esc == "0":
            j = i + 2
            while j < n and j < i + 4 and tpl[j] in "01234567":
                j += 1
            literal_len += 1
            i = j
        elif "1" <= esc <= "9":
            if (
                i + 3 < n
                and esc in "01234567"
                and tpl[i + 2] in "01234567"
                and tpl[i + 3] in "01234567"
            ):
                if int(tpl[i + 1 : i + 4], 8) > 0o377:
                    return None
                literal_len += 1
                i += 4
            elif i + 2 < n and "0" <= tpl[i + 2] <= "9":
                grp_num = int(tpl[i + 1 : i + 3])
                group_counts[grp_num] = group_counts.get(grp_num, 0) + 1
                i += 3
            else:
                grp_num = int(esc)
                group_counts[grp_num] = group_counts.get(grp_num, 0) + 1
                i += 2
        elif ("a" <= esc <= "z") or ("A" <= esc <= "Z"):
            return None
        else:
            literal_len += 2
            i += 2
    return literal_len, group_counts


def _execute_guarded_re_sub(
    name: str,
    fn: Callable[..., Any],
    pattern: Any,
    repl: Any,
    string: Any,
    count: Any,
    flags: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    is_method: bool = False,
) -> Any:
    """Enforce `_MAX_ALLOC_LEN` before and after `re.sub` / `re.subn` / `Pattern.sub` / `Pattern.subn`."""
    is_subn = name == "subn"
    call_args = args
    call_kwargs = kwargs

    if isinstance(string, (str, bytes, bytearray)):
        if callable(repl):
            running_delta = 0
            match_idx = 0
            base_len = len(string)

            def _bounded_repl(m: re.Match[Any]) -> Any:
                """Track cumulative replacement output length and tick during `re.sub` callbacks."""
                nonlocal running_delta, match_idx
                if match_idx & 63 == 0:
                    _call_active_tick()
                match_idx += 1
                piece = repl(m)
                if isinstance(piece, (str, bytes, bytearray)):
                    running_delta += len(piece) - (m.end() - m.start())
                    if base_len + running_delta > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked re.{name} output length exceeding limit {_MAX_ALLOC_LEN}"
                        )
                return piece

            if is_method:
                if len(args) >= 1:
                    call_args = (_bounded_repl, *args[1:])
                else:
                    call_kwargs = {**kwargs, "repl": _bounded_repl}
            else:
                if len(args) >= 2:
                    call_args = (args[0], _bounded_repl, *args[2:])
                else:
                    call_kwargs = {**kwargs, "repl": _bounded_repl}
        elif isinstance(repl, (str, bytes, bytearray)):
            if len(repl) > _MAX_ALLOC_LEN and len(string) == 0:
                raise SandboxSecurityError(
                    f"Blocked re.{name} replacement length {len(repl)} exceeding limit {_MAX_ALLOC_LEN}"
                )
            has_backref = (b"\\" in repl) if isinstance(repl, (bytes, bytearray)) else ("\\" in repl)
            parsed_tpl = _parse_re_sub_template(repl) if has_backref else (len(repl), {})
            if (
                parsed_tpl is not None
                and pattern is not None
                and len(string) > 0
                and not (isinstance(pattern, re.Pattern) and flags)
            ):
                literal_len, group_counts = parsed_tpl
                if group_counts or (
                    literal_len > 1 and len(string) + (len(string) + 1) * literal_len > _MAX_ALLOC_LEN
                ):
                    iter_matches = (
                        pattern.finditer(string)
                        if isinstance(pattern, re.Pattern)
                        else re.finditer(pattern, string, flags)
                    )
                    est_len = len(string)
                    if isinstance(count, int) and not isinstance(count, bool):
                        max_hits: int | None = 0 if count < 0 else (count if count > 0 else None)
                    else:
                        max_hits = None
                    for idx, m in enumerate(iter_matches):
                        if idx & 255 == 0:
                            _call_active_tick()
                        if max_hits is not None and idx >= max_hits:
                            break
                        if group_counts:
                            try:
                                rep_len = literal_len
                                for grp, cnt in group_counts.items():
                                    s_idx, e_idx = m.span(grp)
                                    if s_idx >= 0 and e_idx >= s_idx:
                                        rep_len += (e_idx - s_idx) * cnt
                            except IndexError:
                                break
                        else:
                            rep_len = literal_len
                        est_len += rep_len - (m.end() - m.start())
                        if est_len > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked re.{name} output length (~{est_len}) exceeding limit {_MAX_ALLOC_LEN}"
                            )

    out = fn(*call_args, **call_kwargs)
    res_str = out[0] if is_subn and isinstance(out, tuple) else out
    if isinstance(res_str, (str, bytes, bytearray)) and len(res_str) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked re.{name} output length {len(res_str)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    return out


def _execute_guarded_re_findall(
    name: str,
    fn: Callable[..., Any],
    pattern: Any,
    string: Any,
    flags: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    is_method: bool = False,
) -> Any:
    """Enforce `_MAX_ALLOC_LEN` incrementally during `re.findall` / `Pattern.findall`."""
    if is_method:
        if not isinstance(pattern, re.Pattern):
            return fn(*args, **kwargs)
        pat = pattern
        iter_matches = pat.finditer(*args, **kwargs)
    else:
        valid_sig = (
            len(args) <= 3
            and (not kwargs or set(kwargs) <= {"pattern", "string", "flags"})
            and not (len(args) >= 1 and "pattern" in kwargs)
            and not (len(args) >= 2 and "string" in kwargs)
            and not (len(args) >= 3 and "flags" in kwargs)
        )
        if not valid_sig or pattern is None or string is None or (isinstance(pattern, re.Pattern) and flags):
            return fn(*args, **kwargs)
        if not isinstance(string, (str, bytes, bytearray)):
            return fn(*args, **kwargs)
        pat = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
        iter_matches = pat.finditer(string)

    empty_val: str | bytes = b"" if isinstance(pat.pattern, bytes) else ""
    n_groups = pat.groups
    results: list[Any] = []
    total_size = 0
    for idx, m in enumerate(iter_matches):
        if idx & 255 == 0:
            _call_active_tick()
        if n_groups == 0:
            item: Any = m.group(0)
            item_size = len(item) + 4
        elif n_groups == 1:
            g1 = m.group(1)
            item = g1 if g1 is not None else empty_val
            item_size = len(item) + 4
        else:
            item = tuple(g if g is not None else empty_val for g in m.groups())
            item_size = sum(len(g) for g in item) + 4 * (1 + n_groups)
        total_size += item_size
        if total_size > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked re.{name} output size (~{total_size}) exceeding limit {_MAX_ALLOC_LEN}"
            )
        results.append(item)
    return results


def _execute_guarded_re_split(
    name: str,
    fn: Callable[..., Any],
    pattern: Any,
    string: Any,
    maxsplit: Any,
    flags: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    is_method: bool = False,
) -> Any:
    """Enforce `_MAX_ALLOC_LEN` before and after `re.split` / `Pattern.split`."""
    if isinstance(string, (str, bytes, bytearray)):
        if len(string) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked re.{name} input length {len(string)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        valid_maxsplit = isinstance(maxsplit, int) and not isinstance(maxsplit, bool)
        if (not valid_maxsplit or maxsplit >= 0) and pattern is not None:
            if is_method:
                pat: re.Pattern[Any] | None = pattern if isinstance(pattern, re.Pattern) else None
            elif isinstance(pattern, re.Pattern):
                pat = None if flags else pattern
            else:
                pat = re.compile(pattern, flags) if isinstance(flags, int) else None
            if pat is not None and (pat.groups >= 1 or len(string) > 100_000):
                max_hits = maxsplit if (valid_maxsplit and maxsplit > 0) else None
                char_len = len(string)
                slot_count = 1
                for idx, m in enumerate(pat.finditer(string)):
                    if idx & 255 == 0:
                        _call_active_tick()
                    if max_hits is not None and idx >= max_hits:
                        break
                    grp_len = sum(len(g) for g in m.groups() if g is not None)
                    char_len += grp_len - (m.end() - m.start())
                    slot_count += 1 + pat.groups
                    est_size = max(0, char_len) + 4 * slot_count
                    if est_size > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked re.{name} output size (~{est_size}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
    out = fn(*args, **kwargs)
    if isinstance(out, list):
        post_size = sum(
            (len(item) if isinstance(item, (str, bytes, bytearray)) else 0) + 4
            for item in out
        )
        if post_size > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked re.{name} output size {post_size} exceeding limit {_MAX_ALLOC_LEN}"
            )
    return out


def _wrap_re_fn(name: str, fn: Callable[..., Any]) -> _SandboxCallableProxy:
    """Wrap a `re` module function with `_validate_regex_pattern`, output caps, exception translation, and proxy isolation."""

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        """Validate regex pattern and output bounds before calling underlying `re` function."""
        pattern = args[0] if args else kwargs.get("pattern")
        flags = kwargs.get("flags", 0)
        if not flags:
            if name == "compile" and len(args) >= 2 and isinstance(args[1], int):
                flags = args[1]
            elif name in {"search", "match", "fullmatch", "findall", "finditer"} and len(args) >= 3 and isinstance(args[2], int):
                flags = args[2]
            elif name == "split" and len(args) >= 4 and isinstance(args[3], int):
                flags = args[3]
            elif name in {"sub", "subn"} and len(args) >= 5 and isinstance(args[4], int):
                flags = args[4]
        if pattern is not None:
            _validate_regex_pattern(
                pattern,
                ignore_case=bool(flags & re.IGNORECASE),
                verbose=bool(flags & re.VERBOSE),
            )
        try:
            if name in {"sub", "subn"}:
                repl = args[1] if len(args) >= 2 else kwargs.get("repl")
                string = args[2] if len(args) >= 3 else kwargs.get("string")
                count = args[3] if len(args) >= 4 else kwargs.get("count", 0)
                return _execute_guarded_re_sub(
                    name,
                    fn,
                    pattern,
                    repl,
                    string,
                    count,
                    int(flags) if isinstance(flags, int) else 0,
                    args,
                    kwargs,
                    is_method=False,
                )
            if name == "findall":
                string = args[1] if len(args) >= 2 else kwargs.get("string")
                return _execute_guarded_re_findall(
                    name,
                    fn,
                    pattern,
                    string,
                    flags,
                    args,
                    kwargs,
                    is_method=False,
                )
            if name == "split":
                string = args[1] if len(args) >= 2 else kwargs.get("string")
                maxsplit = args[2] if len(args) >= 3 else kwargs.get("maxsplit", 0)
                return _execute_guarded_re_split(
                    name,
                    fn,
                    pattern,
                    string,
                    maxsplit,
                    flags,
                    args,
                    kwargs,
                    is_method=False,
                )
            return fn(*args, **kwargs)
        except re.error as exc:
            raise _SandboxReError(exc.msg, exc.pattern, exc.pos) from None

    return _SandboxCallableProxy(f"re.{name}", _guarded)


def _estimate_json_str_len(
    text: str,
    *,
    ensure_ascii: bool,
    limit: int,
    str_cache: dict[int, int] | None = None,
) -> int:
    """Estimate or compute serialized JSON string literal length with caching, tick, and `_MAX_ALLOC_LEN` guards."""
    text_id = id(text)
    if str_cache is not None and text_id in str_cache:
        cached = str_cache[text_id]
        if cached > limit:
            raise SandboxSecurityError(
                f"Blocked json.dumps string length ({cached}) exceeding limit {limit}"
            )
        return cached
    raw_len = 2 + len(text)
    if raw_len > limit:
        raise SandboxSecurityError(
            f"Blocked json.dumps string length ({raw_len}) exceeding limit {limit}"
        )
    if not text or (
        (text.isascii() or not ensure_ascii)
        and min(text) >= " "
        and '"' not in text
        and "\\" not in text
    ):
        if str_cache is not None:
            str_cache[text_id] = raw_len
        return raw_len
    total = 2
    for idx, ch in enumerate(text):
        if idx & 1023 == 0:
            _call_active_tick()
        code = ord(ch)
        if ch in {'"', "\\", "\b", "\f", "\n", "\r", "\t"}:
            total += 2
        elif code < 0x20:
            total += 6
        elif ensure_ascii and code >= 0x80:
            total += 12 if code >= 0x10000 else 6
        else:
            total += 1
        if total > limit:
            raise SandboxSecurityError(
                f"Blocked json.dumps string length ({total}) exceeding limit {limit}"
            )
    if str_cache is not None:
        str_cache[text_id] = total
    return total


def _estimate_json_size(
    obj: Any,
    *,
    limit: int,
    ensure_ascii: bool,
    indent_step: int,
    has_default: bool = False,
    item_sep_len: int = 1,
    key_sep_len: int = 1,
    _seen: set[int] | None = None,
    _depth: int = 0,
    _acc: list[int] | None = None,
    _counter: list[int] | None = None,
    _str_cache: dict[int, int] | None = None,
) -> int:
    """Walk an object graph before `json.dumps` to reject oversized outputs and unbounded walks early."""
    if _acc is None:
        _acc = [0]
    if _counter is None:
        _counter = [0]
    if _seen is None:
        _seen = set()
    if _str_cache is None:
        _str_cache = {}

    _counter[0] += 1
    if _counter[0] & 255 == 0:
        _call_active_tick()

    if obj is None:
        delta = 4
    elif isinstance(obj, bool):
        delta = 5
    elif isinstance(obj, int):
        delta = max(1, int(abs(obj).bit_length() * 0.302) + 2)
    elif isinstance(obj, float):
        delta = 8
    elif isinstance(obj, str):
        delta = _estimate_json_str_len(
            obj,
            ensure_ascii=ensure_ascii,
            limit=limit - _acc[0],
            str_cache=_str_cache,
        )
    elif isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in _seen:
            return _acc[0]
        if _depth > 256:
            raise SandboxSecurityError("Object nesting exceeds sandbox depth limit")
        _seen.add(obj_id)
        try:
            _acc[0] += 2
            if _acc[0] > limit:
                raise SandboxSecurityError(
                    f"Blocked json.dumps output size (~{_acc[0]}) exceeding limit {limit}"
                )
            for idx, item in enumerate(obj):
                if idx > 0:
                    _acc[0] += item_sep_len + (1 + (_depth + 1) * indent_step if indent_step > 0 else 0)
                    if _acc[0] > limit:
                        raise SandboxSecurityError(
                            f"Blocked json.dumps output size (~{_acc[0]}) exceeding limit {limit}"
                        )
                _estimate_json_size(
                    item,
                    limit=limit,
                    ensure_ascii=ensure_ascii,
                    indent_step=indent_step,
                    has_default=has_default,
                    item_sep_len=item_sep_len,
                    key_sep_len=key_sep_len,
                    _seen=_seen,
                    _depth=_depth + 1,
                    _acc=_acc,
                    _counter=_counter,
                    _str_cache=_str_cache,
                )
            return _acc[0]
        finally:
            _seen.remove(obj_id)
    elif isinstance(obj, dict):
        obj_id = id(obj)
        if obj_id in _seen:
            return _acc[0]
        if _depth > 256:
            raise SandboxSecurityError("Object nesting exceeds sandbox depth limit")
        _seen.add(obj_id)
        try:
            _acc[0] += 2
            if _acc[0] > limit:
                raise SandboxSecurityError(
                    f"Blocked json.dumps output size (~{_acc[0]}) exceeding limit {limit}"
                )
            for idx, (k, v) in enumerate(obj.items()):
                if idx > 0:
                    _acc[0] += item_sep_len + (1 + (_depth + 1) * indent_step if indent_step > 0 else 0)
                if isinstance(k, str):
                    k_len = _estimate_json_str_len(
                        k,
                        ensure_ascii=ensure_ascii,
                        limit=limit - _acc[0],
                        str_cache=_str_cache,
                    )
                elif k is None or isinstance(k, (bool, float)):
                    k_len = 6
                elif isinstance(k, int):
                    k_len = max(1, int(abs(k).bit_length() * 0.302) + 3)
                else:
                    k_len = 8
                _acc[0] += k_len + key_sep_len
                if _acc[0] > limit:
                    raise SandboxSecurityError(
                        f"Blocked json.dumps output size (~{_acc[0]}) exceeding limit {limit}"
                    )
                _estimate_json_size(
                    v,
                    limit=limit,
                    ensure_ascii=ensure_ascii,
                    indent_step=indent_step,
                    has_default=has_default,
                    item_sep_len=item_sep_len,
                    key_sep_len=key_sep_len,
                    _seen=_seen,
                    _depth=_depth + 1,
                    _acc=_acc,
                    _counter=_counter,
                    _str_cache=_str_cache,
                )
            return _acc[0]
        finally:
            _seen.remove(obj_id)
    elif has_default:
        delta = _estimate_repr_size(
            obj,
            is_ascii=ensure_ascii,
            limit=max(0, limit - _acc[0]),
            _seen=_seen,
            _counter=_counter,
            _str_cache=_str_cache,
        )
    else:
        delta = 16

    _acc[0] += delta
    if _acc[0] > limit:
        raise SandboxSecurityError(
            f"Blocked json.dumps output size (~{_acc[0]}) exceeding limit {limit}"
        )
    return _acc[0]


def _wrap_json_dumps(fn: Callable[..., Any]) -> _SandboxCallableProxy:
    """Wrap `json.dumps` with pre-serialization size/indent bounds and post-check."""

    def _guarded(*args: Any, **kwargs: Any) -> str:
        """Validate `indent`, `separators`, and estimated JSON size before calling `json.dumps`."""
        indent = kwargs.get("indent")
        indent_step = 0
        if isinstance(indent, bool):
            indent_step = 1 if indent else 0
        elif isinstance(indent, int):
            if indent > _MAX_JSON_INDENT:
                raise SandboxSecurityError(
                    f"Blocked json.dumps indent={indent} exceeding limit {_MAX_JSON_INDENT}"
                )
            indent_step = max(0, indent)
        elif isinstance(indent, str):
            if len(indent) > _MAX_JSON_INDENT:
                raise SandboxSecurityError(
                    f"Blocked json.dumps indent length {len(indent)} exceeding limit {_MAX_JSON_INDENT}"
                )
            indent_step = len(indent)

        call_kwargs = dict(kwargs)
        separators = kwargs.get("separators")
        item_sep_len = 2 if indent is None else 1
        key_sep_len = 2
        if isinstance(separators, str):
            if len(separators) == 2:
                item_sep_len = 1
                key_sep_len = 1
        elif separators is not None and not isinstance(separators, (bytes, bytearray)):
            sep_iter = iter(separators)
            sep_items: list[Any] = []
            for _ in range(3):
                _call_active_tick()
                try:
                    sep_items.append(next(sep_iter))
                except StopIteration:
                    break
            if len(sep_items) < 2:
                raise ValueError(
                    f"not enough values to unpack (expected 2, got {len(sep_items)})"
                )
            if len(sep_items) > 2:
                raise ValueError("too many values to unpack (expected 2)")
            item_sep, key_sep = sep_items
            if isinstance(item_sep, str) and len(item_sep) > _MAX_JSON_INDENT:
                raise SandboxSecurityError(
                    f"Blocked json.dumps separator length {len(item_sep)} exceeding limit {_MAX_JSON_INDENT}"
                )
            if isinstance(key_sep, str) and len(key_sep) > _MAX_JSON_INDENT:
                raise SandboxSecurityError(
                    f"Blocked json.dumps separator length {len(key_sep)} exceeding limit {_MAX_JSON_INDENT}"
                )
            call_kwargs["separators"] = (item_sep, key_sep)
            if isinstance(item_sep, str):
                item_sep_len = len(item_sep)
            if isinstance(key_sep, str):
                key_sep_len = len(key_sep)

        ensure_ascii = bool(kwargs.get("ensure_ascii", True))
        default_fn = call_kwargs.get("default")
        has_default = callable(default_fn)
        if args:
            _estimate_json_size(
                args[0],
                limit=_MAX_ALLOC_LEN,
                ensure_ascii=ensure_ascii,
                indent_step=indent_step,
                has_default=has_default,
                item_sep_len=item_sep_len,
                key_sep_len=key_sep_len,
            )
        elif "obj" in kwargs:
            _estimate_json_size(
                kwargs["obj"],
                limit=_MAX_ALLOC_LEN,
                ensure_ascii=ensure_ascii,
                indent_step=indent_step,
                has_default=has_default,
                item_sep_len=item_sep_len,
                key_sep_len=key_sep_len,
            )

        if callable(default_fn):
            default_acc = [0]

            def _bounded_default(val: Any) -> Any:
                """Track cumulative serialized size returned by `json.dumps(..., default=...)`."""
                _call_active_tick()
                res = default_fn(val)
                size = _estimate_json_size(
                    res,
                    limit=_MAX_ALLOC_LEN - default_acc[0],
                    ensure_ascii=ensure_ascii,
                    indent_step=indent_step,
                    has_default=False,
                    item_sep_len=item_sep_len,
                    key_sep_len=key_sep_len,
                )
                default_acc[0] += size
                if default_acc[0] > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked json.dumps default output size (~{default_acc[0]}) exceeding limit {_MAX_ALLOC_LEN}"
                    )
                return res

            call_kwargs["default"] = _bounded_default

        out = fn(*args, **call_kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked json.dumps output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    return _SandboxCallableProxy("json.dumps", _guarded)


def _wrap_json_loads(fn: Callable[..., Any]) -> _SandboxCallableProxy:
    """Wrap `json.loads` to raise immutable `_SandboxJSONDecodeError` inside the sandbox."""

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        """Execute `json.loads` and translate `JSONDecodeError` to `_SandboxJSONDecodeError`."""
        try:
            return fn(*args, **kwargs)
        except json.JSONDecodeError as exc:
            raise _SandboxJSONDecodeError(exc.msg, exc.doc, exc.pos) from None

    return _SandboxCallableProxy("json.loads", _guarded)


def _wrap_stats_fn(name: str, fn: Callable[..., Any]) -> _SandboxCallableProxy:
    """Wrap a `statistics` function in `_SandboxCallableProxy` and translate `StatisticsError`."""

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        """Execute a `statistics` function safely with translated `StatisticsError`."""
        try:
            return fn(*args, **kwargs)
        except statistics.StatisticsError as exc:
            raise _SandboxStatisticsError(*exc.args) from None

    return _SandboxCallableProxy(f"statistics.{name}", _guarded)


def _safe_factorial(n: int) -> int:
    """Bounded `math.factorial` preventing giant integer allocation."""
    if isinstance(n, int) and not isinstance(n, bool) and n > _MAX_FACTORIAL:
        raise SandboxSecurityError(f"Blocked factorial argument {n} exceeding {_MAX_FACTORIAL}")
    return math.factorial(n)


def _safe_comb(n: int, k: int) -> int:
    """Bounded `math.comb` enforcing input and estimated/actual bit-length limits."""
    if isinstance(n, int) and not isinstance(n, bool):
        if n > _MAX_COMB_N:
            raise SandboxSecurityError(f"Blocked math.comb n={n} exceeding {_MAX_COMB_N}")
        if isinstance(k, int) and not isinstance(k, bool) and 0 <= k <= n:
            est_log2 = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)
            if est_log2 > _MAX_BIT_RESULT:
                raise SandboxSecurityError(
                    f"Blocked math.comb(~{int(est_log2)} bits) exceeding limit {_MAX_BIT_RESULT}"
                )
    res = math.comb(n, k)
    if res.bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked math.comb result ({res.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return res


def _safe_perm(n: int, k: int | None = None) -> int:
    """Bounded `math.perm` enforcing input and estimated/actual bit-length limits."""
    if isinstance(n, int) and not isinstance(n, bool):
        if n > _MAX_COMB_N:
            raise SandboxSecurityError(f"Blocked math.perm n={n} exceeding {_MAX_COMB_N}")
        k_eff = n if k is None else k
        if isinstance(k_eff, int) and not isinstance(k_eff, bool) and 0 <= k_eff <= n:
            est_log2 = (math.lgamma(n + 1) - math.lgamma(n - k_eff + 1)) / math.log(2.0)
            if est_log2 > _MAX_BIT_RESULT:
                raise SandboxSecurityError(
                    f"Blocked math.perm(~{int(est_log2)} bits) exceeding limit {_MAX_BIT_RESULT}"
                )
    res = math.perm(n, k)
    if res.bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked math.perm result ({res.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return res


def _safe_prod(iterable: Any, /, *, start: Any = 1) -> Any:
    """Bounded `math.prod` ticking per element and enforcing bit/allocation limits on each step."""
    acc = start
    if isinstance(acc, int) and not isinstance(acc, bool) and abs(acc).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked math.prod start ({abs(acc).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    if isinstance(acc, (str, bytes, bytearray, list, tuple)) and len(acc) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked math.prod start length {len(acc)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    for item in iterable:
        _call_active_tick()
        acc = _rlm_mul(acc, item)
    return acc


def _safe_lcm(*integers: Any) -> int:
    """Bounded `math.lcm` ticking across arguments and enforcing `_MAX_BIT_RESULT` per step."""
    acc = 1
    for idx, val in enumerate(integers):
        if idx & 255 == 0:
            _call_active_tick()
        if isinstance(val, int) and not isinstance(val, bool) and abs(val).bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked math.lcm operand ({abs(val).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
        acc = math.lcm(acc, val)
        if acc.bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked math.lcm result ({acc.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
    return acc


_RE_ESCAPE_SPECIAL_STR: frozenset[str] = frozenset("()[]{}?*+-|^$\\.&~# \t\n\r\x0b\x0c")
_RE_ESCAPE_SPECIAL_BYTES: frozenset[int] = frozenset(b"()[]{}?*+-|^$\\.&~# \t\n\r\x0b\x0c")


def _wrap_re_escape(fn: Callable[..., Any]) -> _SandboxCallableProxy:
    """Wrap `re.escape` with `_MAX_ALLOC_LEN` pre-checks, chunked exact length counting, and post-check."""

    def _guarded(*args: Any, **kwargs: Any) -> Any:
        """Validate `re.escape` pattern input and escaped output length against `_MAX_ALLOC_LEN`."""
        pattern = args[0] if args else kwargs.get("pattern")
        if pattern is not None and not isinstance(pattern, (str, bytes)):
            raise TypeError(f"re.escape() pattern must be str or bytes, not {type(pattern).__name__}")
        if isinstance(pattern, (str, bytes)):
            if len(pattern) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked re.escape input length {len(pattern)} exceeding limit {_MAX_ALLOC_LEN}"
                )
            if len(pattern) * 2 > _MAX_ALLOC_LEN:
                special_count = 0
                if isinstance(pattern, str):
                    for start in range(0, len(pattern), 65_536):
                        _call_active_tick()
                        chunk = pattern[start : start + 65_536]
                        for ch in _RE_ESCAPE_SPECIAL_STR:
                            if ch in chunk:
                                special_count += chunk.count(ch)
                        if len(pattern) + special_count > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked re.escape output length (~{len(pattern) + special_count}) exceeding limit {_MAX_ALLOC_LEN}"
                            )
                else:
                    for start in range(0, len(pattern), 65_536):
                        _call_active_tick()
                        chunk_b = pattern[start : start + 65_536]
                        for bval in _RE_ESCAPE_SPECIAL_BYTES:
                            special_count += chunk_b.count(bval)
                        if len(pattern) + special_count > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked re.escape output length (~{len(pattern) + special_count}) exceeding limit {_MAX_ALLOC_LEN}"
                            )
        out = fn(*args, **kwargs)
        if isinstance(out, (str, bytes)) and len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked re.escape output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    return _SandboxCallableProxy("re.escape", _guarded)


def _build_safe_module_map() -> dict[str, _ReadOnlyModuleProxy]:
    """Build isolated read-only module proxies containing only explicit safe allowlists."""
    re_exports: dict[str, Any] = {
        "compile": _wrap_re_fn("compile", re.compile),
        "search": _wrap_re_fn("search", re.search),
        "match": _wrap_re_fn("match", re.match),
        "fullmatch": _wrap_re_fn("fullmatch", re.fullmatch),
        "findall": _wrap_re_fn("findall", re.findall),
        "finditer": _wrap_re_fn("finditer", re.finditer),
        "sub": _wrap_re_fn("sub", re.sub),
        "subn": _wrap_re_fn("subn", re.subn),
        "split": _wrap_re_fn("split", re.split),
        "escape": _wrap_re_escape(re.escape),
        "error": _SandboxReError,
        "Pattern": re.Pattern,
        "Match": re.Match,
        "IGNORECASE": re.IGNORECASE,
        "I": re.I,
        "MULTILINE": re.MULTILINE,
        "M": re.M,
        "DOTALL": re.DOTALL,
        "S": re.S,
        "VERBOSE": re.VERBOSE,
        "X": re.X,
        "ASCII": re.ASCII,
        "A": re.A,
        "UNICODE": re.UNICODE,
        "U": re.U,
    }
    json_exports: dict[str, Any] = {
        "loads": _wrap_json_loads(json.loads),
        "dumps": _wrap_json_dumps(json.dumps),
        "JSONDecodeError": _SandboxJSONDecodeError,
    }
    math_names = (
        "pi",
        "e",
        "tau",
        "inf",
        "nan",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "cbrt",
        "ceil",
        "comb",
        "copysign",
        "cos",
        "cosh",
        "degrees",
        "dist",
        "erf",
        "erfc",
        "exp",
        "exp2",
        "expm1",
        "fabs",
        "floor",
        "fmod",
        "frexp",
        "fsum",
        "gamma",
        "gcd",
        "hypot",
        "isclose",
        "isfinite",
        "isinf",
        "isnan",
        "isqrt",
        "lcm",
        "ldexp",
        "lgamma",
        "log",
        "log10",
        "log1p",
        "log2",
        "modf",
        "nextafter",
        "perm",
        "pow",
        "prod",
        "radians",
        "remainder",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
        "ulp",
    )
    math_exports: dict[str, Any] = {
        name: getattr(math, name) for name in math_names if hasattr(math, name)
    }
    math_exports["factorial"] = _SandboxCallableProxy("math.factorial", _safe_factorial)
    math_exports["comb"] = _SandboxCallableProxy("math.comb", _safe_comb)
    math_exports["perm"] = _SandboxCallableProxy("math.perm", _safe_perm)
    math_exports["prod"] = _SandboxCallableProxy("math.prod", _safe_prod)
    math_exports["lcm"] = _SandboxCallableProxy("math.lcm", _safe_lcm)

    stats_fn_names = (
        "mean",
        "fmean",
        "geometric_mean",
        "harmonic_mean",
        "median",
        "median_low",
        "median_high",
        "median_grouped",
        "mode",
        "multimode",
        "quantiles",
        "pstdev",
        "pvariance",
        "stdev",
        "variance",
        "covariance",
        "correlation",
        "linear_regression",
    )
    stats_exports: dict[str, Any] = {
        name: _wrap_stats_fn(name, getattr(statistics, name))
        for name in stats_fn_names
        if hasattr(statistics, name)
    }
    stats_exports["NormalDist"] = _SANDBOX_NORMAL_DIST
    stats_exports["StatisticsError"] = _SandboxStatisticsError

    return {
        "re": _ReadOnlyModuleProxy("re", re_exports),
        "json": _ReadOnlyModuleProxy("json", json_exports),
        "math": _ReadOnlyModuleProxy("math", math_exports),
        "statistics": _ReadOnlyModuleProxy("statistics", stats_exports),
    }


_SAFE_MODULE_MAP: dict[str, _ReadOnlyModuleProxy] = _build_safe_module_map()


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of a single REPL code block execution inside the sandbox."""

    ok: bool
    stdout: str
    truncated: bool
    error: str | None = None
    elapsed_s: float = 0.0
    variables: list[str] = field(default_factory=list)


def _safe_import(
    name: str,
    globals_dict: dict[str, Any] | None = None,
    locals_dict: dict[str, Any] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    """Restricted `__import__` hook permitting only `SAFE_MODULES`."""
    del globals_dict, locals_dict
    if level != 0 or name not in SAFE_MODULES:
        raise SandboxSecurityError(f"Blocked import: {name!r}")
    for item in fromlist or ():
        if item == "*" or str(item).startswith("_"):
            raise SandboxSecurityError(f"Blocked import member {item!r} from {name!r}")
    return _SAFE_MODULE_MAP[name]


def _bounded_range(*args: int) -> range:
    """Bounded `range` preventing multi-million-element loop allocation."""
    r = range(*args)
    if len(r) > _MAX_RANGE_LEN:
        raise SandboxSecurityError(f"Blocked range length {len(r)} exceeding {_MAX_RANGE_LEN}")
    return r


def _rlm_pow(left: Any, right: Any) -> Any:
    """Runtime-bounded `**` operator enforcing exponent and bit-length limits."""
    if isinstance(right, (int, float)) and not isinstance(right, bool):
        if not math.isfinite(float(right)) or abs(right) > _MAX_EXPONENT:
            raise SandboxSecurityError(
                f"Blocked exponent {right} exceeding sandbox limit {_MAX_EXPONENT}"
            )
    if (
        isinstance(left, int)
        and not isinstance(left, bool)
        and isinstance(right, int)
        and not isinstance(right, bool)
        and right > 0
        and abs(left) > 1
    ):
        est_min_bits = (abs(left).bit_length() - 1) * right + 1
        if est_min_bits > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked exponentiation result (~{est_min_bits} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
    result = left**right
    if isinstance(result, int) and result.bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked exponentiation result ({result.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return result


def _rlm_lshift(left: Any, right: Any) -> Any:
    """Runtime-bounded `<<` operator enforcing shift width and bit-length limits."""
    if isinstance(right, int) and not isinstance(right, bool):
        if right < 0 or right > _MAX_LSHIFT:
            raise SandboxSecurityError(
                f"Blocked shift width {right} exceeding sandbox limit {_MAX_LSHIFT}"
            )
        if isinstance(left, int) and not isinstance(left, bool) and left != 0:
            est_bits = abs(left).bit_length() + right
            if est_bits > _MAX_BIT_RESULT:
                raise SandboxSecurityError(
                    f"Blocked shift result ({est_bits} bits) exceeding limit {_MAX_BIT_RESULT}"
                )
    result = left << right
    if isinstance(result, int) and result.bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked shift result ({result.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return result


def _rlm_mul(left: Any, right: Any) -> Any:
    """Runtime-bounded `*` operator blocking oversized sequence repetition and huge integer products."""
    if isinstance(left, int) and isinstance(right, int):
        if left != 0 and right != 0:
            est_max_bits = abs(left).bit_length() + abs(right).bit_length()
            if est_max_bits > _MAX_BIT_RESULT + 1:
                raise SandboxSecurityError(
                    f"Blocked integer multiplication (~{est_max_bits} bits) exceeding limit {_MAX_BIT_RESULT}"
                )
        result = left * right
        if isinstance(result, int) and result.bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked integer multiplication ({result.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
        return result
    if isinstance(left, (str, bytes, bytearray, list, tuple)) and isinstance(right, int):
        if right > 0 and len(left) * right > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked sequence repetition length {len(left) * right} exceeding limit {_MAX_ALLOC_LEN}"
            )
    elif isinstance(right, (str, bytes, bytearray, list, tuple)) and isinstance(left, int):
        if left > 0 and len(right) * left > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked sequence repetition length {len(right) * left} exceeding limit {_MAX_ALLOC_LEN}"
            )
    return left * right


def _rlm_add(left: Any, right: Any) -> Any:
    """Runtime-bounded `+` operator blocking oversized sequence concatenation and huge integer sums."""
    if isinstance(left, (str, bytes, bytearray, list, tuple)) and isinstance(
        right, (str, bytes, bytearray, list, tuple)
    ):
        total_len = len(left) + len(right)
        if total_len > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked concatenation length {total_len} exceeding limit {_MAX_ALLOC_LEN}"
            )
    result = left + right
    if isinstance(left, int) and isinstance(right, int) and isinstance(result, int):
        if result.bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked integer sum ({result.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
    return result


def _rlm_iadd(target: Any, value: Any) -> Any:
    """Runtime-bounded `+=` preserving in-place list/bytearray semantics under `_MAX_ALLOC_LEN`."""
    if isinstance(target, list):
        if isinstance(value, (list, tuple, str, bytes, bytearray, range, dict, set, frozenset)):
            total_len = len(target) + len(value)
            if total_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked list augmentation length {total_len} exceeding limit {_MAX_ALLOC_LEN}"
                )
            target.extend(list(value) if value is target else value)
            return target
        base_len = len(target)
        added: list[Any] = []
        for idx, item in enumerate(value):
            if idx & 255 == 0:
                _call_active_tick()
            if base_len + len(added) + 1 > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked list augmentation length exceeding limit {_MAX_ALLOC_LEN}"
                )
            added.append(item)
        target.extend(added)
        return target
    if isinstance(target, bytearray):
        if isinstance(value, (bytes, bytearray, list, tuple, range)):
            total_len = len(target) + len(value)
            if total_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked bytearray augmentation length {total_len} exceeding limit {_MAX_ALLOC_LEN}"
                )
        target += value
        if len(target) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked bytearray augmentation length {len(target)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return target
    return _rlm_add(target, value)


_SLICE_TARGET_DATA: WeakKeyDictionary[Any, list[Any] | bytearray] = WeakKeyDictionary()


def _rlm_setitem(container: Any, key: Any, value: Any) -> None:
    """Assign `container[key] = value` while bounding `list`/`bytearray` slice growth to `_MAX_ALLOC_LEN`."""
    if not isinstance(key, slice) or not isinstance(container, (list, bytearray)):
        container[key] = value
        return

    cur_len = len(container)
    start, stop, step = key.indices(cur_len)
    replaced_len = len(range(start, stop, step))
    base_len = cur_len - replaced_len
    max_rhs = _MAX_ALLOC_LEN - base_len

    if isinstance(container, bytearray):
        if isinstance(value, (bytes, bytearray, memoryview)):
            rhs_len = len(value)
            if base_len + rhs_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked bytearray slice assignment length {base_len + rhs_len} exceeding limit {_MAX_ALLOC_LEN}"
                )
            if step != 1 and rhs_len != replaced_len:
                container[key] = value
                return
            rhs_bytes = bytes(value) if value is container else value
            container[key] = rhs_bytes
            return

        if isinstance(value, str):
            container[key] = value
            return

        if isinstance(value, (list, tuple, range, dict, set, frozenset)) or isinstance(value, MappingView):
            rhs_len = len(value)
            if base_len + rhs_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked bytearray slice assignment length {base_len + rhs_len} exceeding limit {_MAX_ALLOC_LEN}"
                )
            container[key] = value
            return

        try:
            it = iter(value)
        except TypeError:
            container[key] = value
            return

        buf = bytearray()
        for idx, item in enumerate(it):
            if idx & 255 == 0:
                _call_active_tick()
            if step == 1:
                if len(buf) + 1 > max_rhs:
                    raise SandboxSecurityError(
                        f"Blocked bytearray slice assignment length exceeding limit {_MAX_ALLOC_LEN}"
                    )
            elif len(buf) >= replaced_len:
                buf.append(item)
                raise ValueError(
                    f"attempt to assign sequence of size >= {len(buf)} to extended slice of size {replaced_len}"
                )
            buf.append(item)
        container[key] = buf
        return

    if isinstance(value, (list, tuple, str, bytes, bytearray, range, dict, set, frozenset)) or isinstance(
        value, MappingView
    ):
        rhs_len = len(value)
        if base_len + rhs_len > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked list slice assignment length {base_len + rhs_len} exceeding limit {_MAX_ALLOC_LEN}"
            )
        if step != 1 and rhs_len != replaced_len:
            container[key] = value
            return
        rhs_list = list(value) if value is container else value
        container[key] = rhs_list
        return

    try:
        it = iter(value)
    except TypeError:
        container[key] = value
        return

    buf_list: list[Any] = []
    for idx, item in enumerate(it):
        if idx & 255 == 0:
            _call_active_tick()
        if step == 1:
            if len(buf_list) + 1 > max_rhs:
                raise SandboxSecurityError(
                    f"Blocked list slice assignment length exceeding limit {_MAX_ALLOC_LEN}"
                )
        elif len(buf_list) >= replaced_len:
            raise ValueError(
                f"attempt to assign sequence of size >= {len(buf_list) + 1} to extended slice of size {replaced_len}"
            )
        buf_list.append(item)
    container[key] = buf_list


class _BoundedSliceTarget:
    """Ephemeral subscript-assignment proxy enforcing `_MAX_ALLOC_LEN` on `list`/`bytearray` slices."""

    __slots__ = ("__weakref__",)

    def __init__(self, container: list[Any] | bytearray) -> None:
        """Bind `container` in an out-of-band side table."""
        _SLICE_TARGET_DATA[self] = container

    def __getitem__(self, key: Any) -> Any:
        """Delegate subscript reads for augmented assignments."""
        return _SLICE_TARGET_DATA[self][key]

    def __setitem__(self, key: Any, value: Any) -> None:
        """Route subscript assignments through `_rlm_setitem`."""
        _rlm_setitem(_SLICE_TARGET_DATA[self], key, value)

    def __repr__(self) -> str:
        """Return an opaque representation of the slice target proxy."""
        return "<bounded slice target>"


def _rlm_target(container: Any) -> Any:
    """Wrap `list` or `bytearray` subscript targets so slice assignments respect `_MAX_ALLOC_LEN`."""
    if isinstance(container, (list, bytearray)):
        return _BoundedSliceTarget(container)
    return container


def _rlm_sub_add(container: Any, key: Any, rhs: Any) -> None:
    """Runtime-bounded subscript `container[key] += rhs` preserving single evaluation."""
    cur = container[key]
    if isinstance(cur, (list, bytearray)):
        updated = _rlm_iadd(cur, rhs)
    else:
        updated = _rlm_add(cur, rhs)
    _rlm_setitem(container, key, updated)


def _rlm_sub(left: Any, right: Any) -> Any:
    """Runtime-bounded `-` operator enforcing `_MAX_BIT_RESULT` on integer operands and results."""
    if isinstance(left, int) and not isinstance(left, bool) and abs(left).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked integer subtraction operand ({abs(left).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    if isinstance(right, int) and not isinstance(right, bool) and abs(right).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked integer subtraction operand ({abs(right).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    result = left - right
    if isinstance(left, int) and isinstance(right, int) and isinstance(result, int):
        if abs(result).bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked integer difference ({abs(result).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
    return result


def _rlm_isub(target: Any, value: Any) -> Any:
    """Runtime-bounded `-=` operator preserving in-place set difference under `_MAX_BIT_RESULT`."""
    if isinstance(target, set):
        target -= value
        return target
    return _rlm_sub(target, value)


def _rlm_sub_sub(container: Any, key: Any, rhs: Any) -> None:
    """Runtime-bounded subscript `container[key] -= rhs` preserving single evaluation."""
    cur = container[key]
    _rlm_setitem(container, key, _rlm_isub(cur, rhs))


def _rlm_floordiv(left: Any, right: Any) -> Any:
    """Runtime-bounded `//` operator enforcing `_MAX_BIT_RESULT` on integer operands and results."""
    if isinstance(left, int) and not isinstance(left, bool) and abs(left).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked integer floor division operand ({abs(left).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    if isinstance(right, int) and not isinstance(right, bool) and abs(right).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked integer floor division operand ({abs(right).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    result = left // right
    if isinstance(result, int) and not isinstance(result, bool) and abs(result).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked integer floor division result ({abs(result).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return result


def _rlm_ifloordiv(target: Any, value: Any) -> Any:
    """Runtime-bounded `//=` operator enforcing `_MAX_BIT_RESULT`."""
    return _rlm_floordiv(target, value)


def _rlm_sub_floordiv(container: Any, key: Any, rhs: Any) -> None:
    """Runtime-bounded subscript `container[key] //= rhs` preserving single evaluation."""
    cur = container[key]
    _rlm_setitem(container, key, _rlm_ifloordiv(cur, rhs))


def _safe_divmod(left: Any, right: Any) -> tuple[Any, Any]:
    """Bounded `divmod` enforcing `_MAX_BIT_RESULT` on integer operands and results."""
    if isinstance(left, int) and not isinstance(left, bool) and abs(left).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked divmod operand ({abs(left).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    if isinstance(right, int) and not isinstance(right, bool) and abs(right).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked divmod operand ({abs(right).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    q, r = divmod(left, right)
    if isinstance(q, int) and not isinstance(q, bool) and abs(q).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked divmod quotient ({abs(q).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    if isinstance(r, int) and not isinstance(r, bool) and abs(r).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked divmod remainder ({abs(r).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return q, r


def _safe_int(*args: Any, **kwargs: Any) -> int:
    """Bounded `int` constructor rejecting oversized string/bytes inputs and `>_MAX_BIT_RESULT` ints."""
    if not args and not kwargs:
        return 0
    if len(args) > 2:
        raise TypeError(f"int() takes at most 2 arguments ({len(args)} given)")
    val_arg = args[0] if args else None
    base_given = len(args) >= 2 or "base" in kwargs
    base_arg = args[1] if len(args) >= 2 else kwargs.get("base", 10)
    if isinstance(val_arg, (str, bytes, bytearray)):
        if len(val_arg) > _MAX_INT_STR_LEN:
            raise SandboxSecurityError(
                f"Blocked int() input length {len(val_arg)} exceeding limit {_MAX_INT_STR_LEN}"
            )
        if (
            isinstance(base_arg, int)
            and not isinstance(base_arg, bool)
            and (base_arg == 0 or 2 <= base_arg <= 36)
        ):
            txt = val_arg.decode("latin-1") if isinstance(val_arg, (bytes, bytearray)) else val_arg
            stripped = txt.strip()
            if stripped.startswith(("+", "-")):
                stripped = stripped[1:]
            eff_base = base_arg
            if eff_base == 0:
                low = stripped.lower()
                if low.startswith("0b"):
                    eff_base = 2
                    stripped = stripped[2:]
                elif low.startswith("0o"):
                    eff_base = 8
                    stripped = stripped[2:]
                elif low.startswith("0x"):
                    eff_base = 16
                    stripped = stripped[2:]
                else:
                    eff_base = 10
            elif eff_base == 2 and stripped.lower().startswith("0b"):
                stripped = stripped[2:]
            elif eff_base == 8 and stripped.lower().startswith("0o"):
                stripped = stripped[2:]
            elif eff_base == 16 and stripped.lower().startswith("0x"):
                stripped = stripped[2:]
            digits_only = stripped.replace("_", "").lstrip("0")
            if len(digits_only) > 1:
                est_min_bits = (len(digits_only) - 1) * math.log2(eff_base)
                if est_min_bits >= _MAX_BIT_RESULT:
                    raise SandboxSecurityError(
                        f"Blocked int() string (~{int(est_min_bits) + 1} bits) exceeding limit {_MAX_BIT_RESULT}"
                    )
    elif not base_given and isinstance(val_arg, int) and abs(val_arg).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked int() argument ({abs(val_arg).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    res = int(*args, **kwargs)
    if abs(res).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked int() result ({abs(res).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return res


def _unwrap_safe_classinfo(classinfo: Any, *, _depth: int = 0) -> Any:
    """Map sandbox type proxies (`int`, `str`, `bytes`, `NormalDist`) back to real types for `isinstance`."""
    if _depth > 32:
        raise SandboxSecurityError("Blocked deeply nested classinfo tuple in isinstance()")
    if classinfo is _SAFE_INT_PROXY:
        return int
    if classinfo is _SAFE_STR_PROXY:
        return str
    if classinfo is _SAFE_BYTES_PROXY:
        return bytes
    if classinfo is _SANDBOX_NORMAL_DIST:
        return statistics.NormalDist
    if isinstance(classinfo, tuple):
        return tuple(_unwrap_safe_classinfo(item, _depth=_depth + 1) for item in classinfo)
    return classinfo


def _safe_isinstance(obj: Any, classinfo: Any) -> bool:
    """Proxy-aware `isinstance` supporting sandboxed `int`, `str`, `bytes`, and `NormalDist`."""
    return isinstance(obj, _unwrap_safe_classinfo(classinfo))


def _estimate_repr_str_len(
    text: str,
    *,
    is_ascii: bool,
    limit: int,
    str_cache: dict[int, int] | None = None,
) -> int:
    """Estimate or compute `repr(str)` / `ascii(str)` length with caching while guarding `_MAX_ALLOC_LEN`."""
    text_id = id(text)
    if str_cache is not None and text_id in str_cache:
        cached = str_cache[text_id]
        if cached > limit:
            raise SandboxSecurityError(
                f"Blocked {'ascii' if is_ascii else 'repr'} string length ({cached}) exceeding limit {limit}"
            )
        return cached
    base_len = 2 + len(text)
    if base_len > limit:
        raise SandboxSecurityError(
            f"Blocked {'ascii' if is_ascii else 'repr'} string length ({base_len}) exceeding limit {limit}"
        )
    if not text or (
        text.isascii()
        and min(text) >= " "
        and max(text) <= "~"
        and "\\" not in text
        and "'" not in text
        and '"' not in text
    ):
        if str_cache is not None:
            str_cache[text_id] = base_len
        return base_len
    total = 2
    for idx, ch in enumerate(text):
        if idx & 1023 == 0:
            _call_active_tick()
        code = ord(ch)
        if ch in {"\\", "\t", "\n", "\r", "'", '"'}:
            total += 2
        elif code < 0x20 or (0x7F <= code <= 0x9F):
            total += 4
        elif is_ascii and code >= 0x80:
            total += 10 if code >= 0x10000 else (6 if code >= 0x100 else 4)
        elif not is_ascii and not ch.isprintable():
            total += 10 if code >= 0x10000 else (6 if code >= 0x100 else 4)
        else:
            total += 1
        if total > limit:
            raise SandboxSecurityError(
                f"Blocked {'ascii' if is_ascii else 'repr'} string length ({total}) exceeding limit {limit}"
            )
    if str_cache is not None:
        str_cache[text_id] = total
    return total


def _estimate_repr_size(
    obj: Any,
    *,
    is_ascii: bool,
    limit: int,
    _seen: set[int] | None = None,
    _depth: int = 0,
    _acc: list[int] | None = None,
    _counter: list[int] | None = None,
    _str_cache: dict[int, int] | None = None,
) -> int:
    """Walk an object graph before `repr()` / `ascii()` to block multi-megabyte allocations early."""
    if _acc is None:
        _acc = [0]
    if _counter is None:
        _counter = [0]
    if _seen is None:
        _seen = set()
    if _str_cache is None:
        _str_cache = {}

    _counter[0] += 1
    if _counter[0] & 255 == 0:
        _call_active_tick()

    if obj is None:
        delta = 4
    elif isinstance(obj, bool):
        delta = 5
    elif isinstance(obj, int):
        delta = max(1, int(abs(obj).bit_length() * 0.302) + 2)
    elif isinstance(obj, float):
        delta = 8
    elif isinstance(obj, str):
        delta = _estimate_repr_str_len(
            obj,
            is_ascii=is_ascii,
            limit=limit - _acc[0],
            str_cache=_str_cache,
        )
    elif isinstance(obj, (bytes, bytearray)):
        obj_id = id(obj)
        overhead = 13 if isinstance(obj, bytearray) else 3
        if obj_id in _str_cache:
            delta = _str_cache[obj_id]
            if delta > limit - _acc[0]:
                raise SandboxSecurityError(
                    f"Blocked {'ascii' if is_ascii else 'repr'} bytes length exceeding limit {limit}"
                )
        elif overhead + len(obj) > limit - _acc[0]:
            raise SandboxSecurityError(
                f"Blocked {'ascii' if is_ascii else 'repr'} bytes length exceeding limit {limit}"
            )
        elif not obj or (
            min(obj) >= 0x20
            and max(obj) <= 0x7E
            and 92 not in obj
            and 39 not in obj
        ):
            delta = overhead + len(obj)
            _str_cache[obj_id] = delta
        else:
            total = overhead
            for idx, bval in enumerate(obj):
                if idx & 1023 == 0:
                    _call_active_tick()
                if bval in {9, 10, 13, 39, 92}:
                    total += 2
                elif 0x20 <= bval <= 0x7E:
                    total += 1
                else:
                    total += 4
                if total > limit - _acc[0]:
                    raise SandboxSecurityError(
                        f"Blocked {'ascii' if is_ascii else 'repr'} bytes length exceeding limit {limit}"
                    )
            delta = total
            _str_cache[obj_id] = delta
    elif isinstance(obj, (list, tuple, set, frozenset, dict)):
        obj_id = id(obj)
        if obj_id in _seen:
            delta = 5
        elif _depth > 128:
            raise SandboxSecurityError("Object nesting exceeds sandbox depth limit")
        else:
            _seen.add(obj_id)
            try:
                _acc[0] += 2
                if _acc[0] > limit:
                    raise SandboxSecurityError(
                        f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                    )
                if isinstance(obj, dict):
                    for idx, (k, v) in enumerate(obj.items()):
                        if idx > 0:
                            _acc[0] += 2
                        _estimate_repr_size(
                            k,
                            is_ascii=is_ascii,
                            limit=limit,
                            _seen=_seen,
                            _depth=_depth + 1,
                            _acc=_acc,
                            _counter=_counter,
                            _str_cache=_str_cache,
                        )
                        _acc[0] += 2
                        if _acc[0] > limit:
                            raise SandboxSecurityError(
                                f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                            )
                        _estimate_repr_size(
                            v,
                            is_ascii=is_ascii,
                            limit=limit,
                            _seen=_seen,
                            _depth=_depth + 1,
                            _acc=_acc,
                            _counter=_counter,
                            _str_cache=_str_cache,
                        )
                else:
                    for idx, item in enumerate(obj):
                        if idx > 0:
                            _acc[0] += 2
                        if _acc[0] > limit:
                            raise SandboxSecurityError(
                                f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                            )
                        _estimate_repr_size(
                            item,
                            is_ascii=is_ascii,
                            limit=limit,
                            _seen=_seen,
                            _depth=_depth + 1,
                            _acc=_acc,
                            _counter=_counter,
                            _str_cache=_str_cache,
                        )
                return _acc[0]
            finally:
                _seen.remove(obj_id)
    elif _is_mapping_view(obj):
        obj_id = id(obj)
        if obj_id in _seen:
            delta = 5
        elif _depth > 128:
            raise SandboxSecurityError("Object nesting exceeds sandbox depth limit")
        else:
            _seen.add(obj_id)
            try:
                _acc[0] += 15
                if _acc[0] > limit:
                    raise SandboxSecurityError(
                        f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                    )
                if _is_items_view(obj):
                    for idx, (k, v) in enumerate(obj):
                        if idx & 255 == 0:
                            _call_active_tick()
                        if idx > 0:
                            _acc[0] += 2
                        _acc[0] += 4
                        if _acc[0] > limit:
                            raise SandboxSecurityError(
                                f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                            )
                        _estimate_repr_size(
                            k,
                            is_ascii=is_ascii,
                            limit=limit,
                            _seen=_seen,
                            _depth=_depth + 1,
                            _acc=_acc,
                            _counter=_counter,
                            _str_cache=_str_cache,
                        )
                        _estimate_repr_size(
                            v,
                            is_ascii=is_ascii,
                            limit=limit,
                            _seen=_seen,
                            _depth=_depth + 1,
                            _acc=_acc,
                            _counter=_counter,
                            _str_cache=_str_cache,
                        )
                else:
                    for idx, item in enumerate(obj):
                        if idx & 255 == 0:
                            _call_active_tick()
                        if idx > 0:
                            _acc[0] += 2
                        if _acc[0] > limit:
                            raise SandboxSecurityError(
                                f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                            )
                        _estimate_repr_size(
                            item,
                            is_ascii=is_ascii,
                            limit=limit,
                            _seen=_seen,
                            _depth=_depth + 1,
                            _acc=_acc,
                            _counter=_counter,
                            _str_cache=_str_cache,
                        )
                return _acc[0]
            finally:
                _seen.remove(obj_id)
    elif isinstance(obj, slice):
        obj_id = id(obj)
        if obj_id in _seen:
            delta = 5
        elif _depth > 128:
            raise SandboxSecurityError("Object nesting exceeds sandbox depth limit")
        else:
            _seen.add(obj_id)
            try:
                _acc[0] += 11
                if _acc[0] > limit:
                    raise SandboxSecurityError(
                        f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                    )
                for bound in (obj.start, obj.stop, obj.step):
                    _estimate_repr_size(
                        bound,
                        is_ascii=is_ascii,
                        limit=limit,
                        _seen=_seen,
                        _depth=_depth + 1,
                        _acc=_acc,
                        _counter=_counter,
                        _str_cache=_str_cache,
                    )
                return _acc[0]
            finally:
                _seen.remove(obj_id)
    elif isinstance(obj, BaseException):
        obj_id = id(obj)
        if obj_id in _seen:
            delta = 5
        elif _depth > 128:
            raise SandboxSecurityError("Object nesting exceeds sandbox depth limit")
        else:
            _seen.add(obj_id)
            try:
                _acc[0] += len(type(obj).__name__) + 4
                if _acc[0] > limit:
                    raise SandboxSecurityError(
                        f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                    )
                for idx, arg in enumerate(obj.args):
                    if idx & 255 == 0:
                        _call_active_tick()
                    if idx > 0:
                        _acc[0] += 2
                    if _acc[0] > limit:
                        raise SandboxSecurityError(
                            f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
                        )
                    _estimate_repr_size(
                        arg,
                        is_ascii=is_ascii,
                        limit=limit,
                        _seen=_seen,
                        _depth=_depth + 1,
                        _acc=_acc,
                        _counter=_counter,
                        _str_cache=_str_cache,
                    )
                return _acc[0]
            finally:
                _seen.remove(obj_id)
    else:
        delta = 16

    _acc[0] += delta
    if _acc[0] > limit:
        raise SandboxSecurityError(
            f"Blocked {'ascii' if is_ascii else 'repr'} output size (~{_acc[0]}) exceeding limit {limit}"
        )
    return _acc[0]


def _safe_repr(obj: Any) -> str:
    """Bounded `repr(obj)` enforcing `_MAX_ALLOC_LEN` before and after formatting."""
    _estimate_repr_size(obj, is_ascii=False, limit=_MAX_ALLOC_LEN)
    out = repr(obj)
    if len(out) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked repr output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    return out


def _safe_ascii(obj: Any) -> str:
    """Bounded `ascii(obj)` enforcing `_MAX_ALLOC_LEN` before and after formatting."""
    _estimate_repr_size(obj, is_ascii=True, limit=_MAX_ALLOC_LEN)
    out = ascii(obj)
    if len(out) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked ascii output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    return out


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    """Bounded `pow` preventing huge integer exponentiation and huge 3-arg modular powers."""
    if mod is None:
        return _rlm_pow(base, exp)
    if isinstance(base, int) and not isinstance(base, bool) and abs(base).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked 3-arg pow base ({abs(base).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    if isinstance(exp, int) and not isinstance(exp, bool):
        if abs(exp).bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked 3-arg pow exponent ({abs(exp).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
        if abs(exp) > _MAX_MOD_POW_EXP:
            raise SandboxSecurityError(
                f"Blocked 3-arg pow exponent {exp} exceeding limit {_MAX_MOD_POW_EXP}"
            )
    if isinstance(mod, int) and not isinstance(mod, bool) and abs(mod).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked 3-arg pow modulus ({abs(mod).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    result = pow(base, exp, mod)
    if isinstance(result, int) and abs(result).bit_length() > _MAX_BIT_RESULT:
        raise SandboxSecurityError(
            f"Blocked 3-arg pow result ({abs(result).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
        )
    return result


def _safe_iter(obj: Any) -> Any:
    """Single-argument `iter(obj)` wrapper blocking 2-arg `iter(callable, sentinel)` C loops."""
    return iter(obj)


def _safe_bytes(*args: Any, **kwargs: Any) -> bytes:
    """Bounded `bytes` constructor blocking oversized positional, keyword, and encoded allocations."""
    if not args and not kwargs:
        return b""
    duplicate_kw = (
        len(args) > 3
        or (len(args) >= 1 and "source" in kwargs)
        or (len(args) >= 2 and "encoding" in kwargs)
        or (len(args) >= 3 and "errors" in kwargs)
    )
    if not duplicate_kw:
        source = args[0] if args else kwargs.get("source")
        encoding = args[1] if len(args) >= 2 else kwargs.get("encoding")
        errors = args[2] if len(args) >= 3 else kwargs.get("errors")
        if isinstance(source, int) and not isinstance(source, bool):
            if source > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked bytes allocation length {source} exceeding limit {_MAX_ALLOC_LEN}"
                )
        elif isinstance(source, (bytes, bytearray, list, tuple, set, frozenset, dict, range)):
            if len(source) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked bytes allocation length {len(source)} exceeding limit {_MAX_ALLOC_LEN}"
                )
        elif isinstance(source, str):
            if len(source) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked bytes input string length {len(source)} exceeding limit {_MAX_ALLOC_LEN}"
                )
            enc = encoding.lower().replace("_", "-") if isinstance(encoding, str) else ""
            err_s = errors.lower() if isinstance(errors, str) else ""
            if enc in {"utf-32", "utf32", "utf-32-be", "utf-32-le", "utf-32be", "utf-32le", "u32"}:
                if len(source) * 4 > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked bytes({encoding!r}) length {len(source) * 4} exceeding limit {_MAX_ALLOC_LEN}"
                    )
            elif enc in {"utf-16", "utf16", "utf-16-be", "utf-16-le", "utf-16be", "utf-16le", "u16"}:
                if len(source) * 2 > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked bytes({encoding!r}) length {len(source) * 2} exceeding limit {_MAX_ALLOC_LEN}"
                    )
            elif isinstance(encoding, str) and (
                (
                    err_s in {"backslashreplace", "namereplace", "xmlcharrefreplace"}
                    and len(source) > 16_384
                    and not source.isascii()
                )
                or (
                    len(source) > 100_000
                    and enc not in {"ascii", "latin-1", "latin1", "iso-8859-1", "iso8859-1"}
                    and not (enc in {"utf-8", "utf8", "u8", "utf-8-sig"} and source.isascii())
                )
            ):
                total_bytes = 0
                for start in range(0, len(source), 65_536):
                    _call_active_tick()
                    chunk = source[start : start + 65_536]
                    chunk_enc = (
                        chunk.encode(encoding, errors)
                        if errors is not None
                        else chunk.encode(encoding)
                    )
                    total_bytes += len(chunk_enc)
                    if total_bytes > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked bytes({encoding!r}) length {total_bytes} exceeding limit {_MAX_ALLOC_LEN}"
                        )
    result = bytes(*args, **kwargs)
    if len(result) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked bytes allocation length {len(result)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    return result


def _safe_sum(iterable: Any, start: Any = 0) -> Any:
    """Bounded `sum` blocking sequence concatenation and ticking on every element."""
    if isinstance(start, (list, tuple, str, bytes, bytearray)):
        raise SandboxSecurityError(
            f"Blocked sequence concatenation in sum() with start type {type(start).__name__!r}"
        )
    total = start
    for item in iterable:
        _call_active_tick()
        if isinstance(item, (list, tuple, str, bytes, bytearray)):
            raise SandboxSecurityError(
                f"Blocked sequence concatenation in sum() with element type {type(item).__name__!r}"
            )
        total = total + item
        if isinstance(total, int) and total.bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked sum integer ({total.bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
    return total


def _safe_str(*args: Any, **kwargs: Any) -> str:
    """Bounded `str` constructor enforcing `_MAX_ALLOC_LEN` before and after formatting."""
    if not args and not kwargs:
        return ""
    if len(args) > 3:
        raise TypeError(f"str() takes at most 3 arguments ({len(args)} given)")
    obj = args[0] if args else kwargs.get("object", "")
    has_codec_args = len(args) >= 2 or "encoding" in kwargs or "errors" in kwargs
    if has_codec_args:
        if isinstance(obj, (bytes, bytearray)):
            if len(obj) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked str() input bytes length {len(obj)} exceeding limit {_MAX_ALLOC_LEN}"
                )
            errors_arg = args[2] if len(args) >= 3 else kwargs.get("errors", "strict")
            if (
                isinstance(errors_arg, str)
                and errors_arg in {"backslashreplace", "namereplace"}
                and len(obj) * 4 > _MAX_ALLOC_LEN
            ):
                raise SandboxSecurityError(
                    f"Blocked str() input bytes length {len(obj)} with errors={errors_arg!r} exceeding limit {_MAX_ALLOC_LEN}"
                )
    else:
        if isinstance(obj, str):
            if len(obj) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked str() string length {len(obj)} exceeding limit {_MAX_ALLOC_LEN}"
                )
        elif obj is not None and not isinstance(obj, (int, float, bool)):
            _estimate_repr_size(obj, is_ascii=False, limit=_MAX_ALLOC_LEN)

    out = str(*args, **kwargs)
    if len(out) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked str() output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    return out


def _safe_format(value: Any, format_spec: str = "") -> str:
    """Bounded `format(value, format_spec)` preventing giant width/precision and container allocations."""
    if not isinstance(format_spec, str):
        raise TypeError("format() argument 2 must be str")
    for m in _FORMAT_WIDTH_RE.finditer(format_spec):
        digits = m.group(0)
        if len(digits) > 9 or int(digits) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked format width {digits} exceeding limit {_MAX_ALLOC_LEN}"
            )
    if value is not None and not isinstance(value, (str, int, float, bool)):
        _estimate_repr_size(value, is_ascii=False, limit=_MAX_ALLOC_LEN)
    elif isinstance(value, str) and len(value) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked format input length {len(value)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    out = format(value, format_spec)
    if len(out) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked formatted string length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    return out


def _rlm_fstr(*parts: str) -> str:
    """Concatenate f-string parts while enforcing total length `<= _MAX_ALLOC_LEN`."""
    total = 0
    for part in parts:
        total += len(part)
        if total > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked f-string length {total} exceeding limit {_MAX_ALLOC_LEN}"
            )
    return "".join(parts)


def _validate_percent_format(fmt_obj: str | bytes | bytearray, right: Any) -> None:
    """Validate printf-style `%` width, precision, and payload sizes against `_MAX_ALLOC_LEN`."""
    if len(fmt_obj) > _MAX_ALLOC_LEN:
        raise SandboxSecurityError(
            f"Blocked format string length {len(fmt_obj)} exceeding limit {_MAX_ALLOC_LEN}"
        )
    is_bytes_fmt = isinstance(fmt_obj, (bytes, bytearray))
    fmt = fmt_obj.decode("latin-1") if is_bytes_fmt else fmt_obj
    is_tuple = isinstance(right, tuple)
    is_dict = isinstance(right, dict)
    arg_idx = 0
    est_total = len(fmt_obj)
    for m in _PERCENT_SPEC_RE.finditer(fmt):
        conv = m.group("conv")
        if conv == "%":
            continue
        key = m.group("key")
        width = m.group("width")
        prec = m.group("prec")
        width_val = 0
        if width is not None:
            if width == "*":
                w_val = right[arg_idx] if (is_tuple and arg_idx < len(right)) else right
                arg_idx += 1
                if isinstance(w_val, int) and not isinstance(w_val, bool):
                    if abs(w_val) > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked format width {w_val} exceeding limit {_MAX_ALLOC_LEN}"
                        )
                    width_val = abs(w_val)
            elif len(width) > 9 or int(width) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked format width {width} exceeding limit {_MAX_ALLOC_LEN}"
                )
            else:
                width_val = int(width)
        prec_val = 0
        if prec is not None:
            if prec == "*":
                p_val = right[arg_idx] if (is_tuple and arg_idx < len(right)) else right
                arg_idx += 1
                if isinstance(p_val, int) and not isinstance(p_val, bool):
                    if abs(p_val) > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked format precision {p_val} exceeding limit {_MAX_ALLOC_LEN}"
                        )
                    prec_val = abs(p_val)
            elif len(prec) > 9 or int(prec) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked format precision {prec} exceeding limit {_MAX_ALLOC_LEN}"
                )
            else:
                prec_val = int(prec)
        val: Any = None
        if key is not None:
            if is_dict:
                lookup_key: Any = key.encode("latin-1") if is_bytes_fmt else key
                if lookup_key in right:
                    val = right[lookup_key]
        else:
            if is_tuple and arg_idx < len(right):
                val = right[arg_idx]
            elif not is_tuple and arg_idx == 0:
                val = right
            arg_idx += 1
        val_len = 0
        rem_limit = max(0, _MAX_ALLOC_LEN - est_total)
        if isinstance(val, (list, tuple, dict, set, frozenset, slice, BaseException)) or _is_mapping_view(val):
            val_len = _estimate_repr_size(val, is_ascii=(conv == "a"), limit=rem_limit)
        elif isinstance(val, (str, bytes, bytearray)):
            if conv in {"r", "a"} or (
                not is_bytes_fmt and conv == "s" and isinstance(val, (bytes, bytearray))
            ):
                val_len = _estimate_repr_size(val, is_ascii=(conv == "a"), limit=rem_limit)
            else:
                val_len = len(val)
        elif conv in {"d", "i", "o", "u", "x", "X", "e", "E", "f", "F", "g", "G"}:
            val_len = prec_val
        est_total += max(width_val, val_len)
        if est_total > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked format result length (~{est_total}) exceeding limit {_MAX_ALLOC_LEN}"
            )


def _rlm_mod(left: Any, right: Any) -> Any:
    """Runtime-bounded `%` operator guarding `str`/`bytes`/`bytearray` printf formatting."""
    if isinstance(left, (str, bytes, bytearray)):
        _validate_percent_format(left, right)
        out = left % right
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked formatted length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out
    return left % right


def _rlm_imod(target: Any, value: Any) -> Any:
    """Runtime-bounded `%=` assignment operator guarding `str`/`bytes`/`bytearray` formatting."""
    if isinstance(target, (str, bytes, bytearray)):
        return _rlm_mod(target, value)
    target %= value
    return target


def _rlm_sub_mod(container: Any, key: Any, rhs: Any) -> None:
    """Runtime-bounded subscript `container[key] %= rhs` preserving single evaluation."""
    cur = container[key]
    _rlm_setitem(container, key, _rlm_imod(cur, rhs))


def _rlm_build_seq(kind: str, items: list[tuple[str, Any]]) -> Any:
    """Build a list, tuple, or set containing `*` starred unpacking within `_MAX_ALLOC_LEN`."""
    out: list[Any] = []
    for tag, val in items:
        if tag == "single":
            if len(out) + 1 > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked {kind} construction length exceeding limit {_MAX_ALLOC_LEN}"
                )
            out.append(val)
        else:
            if isinstance(val, (list, tuple, str, bytes, bytearray, range, dict, set, frozenset)):
                if len(out) + len(val) > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked {kind} starred unpacking length {len(out) + len(val)} exceeding limit {_MAX_ALLOC_LEN}"
                    )
            for idx, elem in enumerate(val):
                if idx & 255 == 0:
                    _call_active_tick()
                if len(out) + 1 > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked {kind} starred unpacking length exceeding limit {_MAX_ALLOC_LEN}"
                    )
                out.append(elem)
    if kind == "tuple":
        return tuple(out)
    if kind == "set":
        return set(out)
    return out


def _rlm_method_call(obj: Any, attr: str, /, *args: Any, **kwargs: Any) -> Any:
    """Guard memory-amplifying sequence methods, `str` case-conversion, `splitlines`/`split`/`rsplit`, `str.encode`, `bytes.decode`/`hex`/`fromhex`, `re.Pattern` methods, `re.Match.expand`, and `int.from_bytes`/`to_bytes`."""
    _call_active_tick()
    if obj is _SAFE_INT_PROXY:
        obj = int
    elif obj is _SAFE_STR_PROXY:
        obj = str
    elif obj is _SAFE_BYTES_PROXY:
        obj = bytes

    if isinstance(obj, type) and obj in {str, bytes, bytearray, list, re.Pattern, re.Match} and args and isinstance(args[0], obj):
        return _rlm_method_call(args[0], attr, *args[1:], **kwargs)

    if attr == "hex" and isinstance(obj, (bytes, bytearray)):
        sep = args[0] if args else kwargs.get("sep")
        bps = args[1] if len(args) >= 2 else kwargs.get("bytes_per_sep", 1)
        if (
            sep is not None
            and isinstance(sep, (str, bytes))
            and len(sep) == 1
            and isinstance(bps, int)
            and not isinstance(bps, bool)
            and bps != 0
            and len(obj) > 0
        ):
            est_len = len(obj) * 2 + (len(obj) - 1) // abs(bps)
        else:
            est_len = len(obj) * 2
        if est_len > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.hex output length (~{est_len}) exceeding limit {_MAX_ALLOC_LEN}"
            )
        out = obj.hex(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.hex output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "fromhex" and (obj is bytes or obj is bytearray):
        raw_hex = args[0] if args else kwargs.get("string")
        if isinstance(raw_hex, str) and len(raw_hex) > _MAX_ALLOC_LEN * 2:
            non_ws = (
                len(raw_hex)
                - raw_hex.count(" ")
                - raw_hex.count("\n")
                - raw_hex.count("\t")
                - raw_hex.count("\r")
            )
            if non_ws // 2 > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked {obj.__name__}.fromhex output length (~{non_ws // 2}) exceeding limit {_MAX_ALLOC_LEN}"
                )
        out = obj.fromhex(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {obj.__name__}.fromhex output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "to_bytes" and (obj is int or obj is bool or isinstance(obj, int)):
        if obj is int or obj is bool:
            if not args:
                return getattr(obj, attr)(*args, **kwargs)
            length = args[1] if len(args) >= 2 else kwargs.get("length", 1)
        else:
            length = args[0] if args else kwargs.get("length", 1)
        if isinstance(length, int) and not isinstance(length, bool):
            if length < 0 or length > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked int.to_bytes length {length} outside [0, {_MAX_ALLOC_LEN}]"
                )
        out = getattr(obj, attr)(*args, **kwargs)
        if isinstance(out, bytes) and len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked int.to_bytes output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "encode" and isinstance(obj, str):
        duplicate_kw = (
            len(args) > 2
            or (len(args) >= 1 and "encoding" in kwargs)
            or (len(args) >= 2 and "errors" in kwargs)
        )
        if not duplicate_kw:
            encoding = args[0] if args else kwargs.get("encoding", "utf-8")
            errors = args[1] if len(args) >= 2 else kwargs.get("errors", "strict")
            enc = str(encoding).lower().replace("_", "-") if isinstance(encoding, str) else ""
            err_s = errors.lower() if isinstance(errors, str) else ""
            if enc in {"utf-32", "utf32", "utf-32-be", "utf-32-le", "utf-32be", "utf-32le", "u32"}:
                if len(obj) * 4 > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked str.encode({encoding!r}) length {len(obj) * 4} exceeding limit {_MAX_ALLOC_LEN}"
                    )
            elif enc in {"utf-16", "utf16", "utf-16-be", "utf-16-le", "utf-16be", "utf-16le", "u16"}:
                if len(obj) * 2 > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked str.encode({encoding!r}) length {len(obj) * 2} exceeding limit {_MAX_ALLOC_LEN}"
                    )
            elif len(obj) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked str.encode input length {len(obj)} exceeding limit {_MAX_ALLOC_LEN}"
                )
            elif (
                err_s in {"backslashreplace", "namereplace", "xmlcharrefreplace"}
                and len(obj) > 16_384
                and not obj.isascii()
            ) or (
                len(obj) > 100_000
                and enc not in {"ascii", "latin-1", "latin1", "iso-8859-1", "iso8859-1"}
                and not (enc in {"utf-8", "utf8", "u8", "utf-8-sig"} and obj.isascii())
            ):
                chunk_kw = {k: v for k, v in kwargs.items() if k != "encoding"}
                chunk_args = args[1:] if args else ()
                total_bytes = 0
                for start in range(0, len(obj), 65_536):
                    _call_active_tick()
                    chunk_enc = obj[start : start + 65_536].encode(encoding, *chunk_args, **chunk_kw)
                    total_bytes += len(chunk_enc)
                    if total_bytes > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked str.encode({encoding!r}) length {total_bytes} exceeding limit {_MAX_ALLOC_LEN}"
                        )
        out = obj.encode(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked str.encode output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "decode" and isinstance(obj, (bytes, bytearray)):
        duplicate_kw = (
            len(args) > 2
            or (len(args) >= 1 and "encoding" in kwargs)
            or (len(args) >= 2 and "errors" in kwargs)
            or not set(kwargs) <= {"encoding", "errors"}
        )
        if not duplicate_kw:
            encoding = args[0] if args else kwargs.get("encoding", "utf-8")
            errors = args[1] if len(args) >= 2 else kwargs.get("errors", "strict")
            if isinstance(encoding, str) and isinstance(errors, str):
                if len(obj) > _MAX_ALLOC_LEN * 4:
                    raise SandboxSecurityError(
                        f"Blocked {type(obj).__name__}.decode input length {len(obj)} exceeding limit {_MAX_ALLOC_LEN * 4}"
                    )
                enc_norm = encoding.lower().replace("_", "-")
                err_norm = errors.lower()
                needs_chunked = len(obj) > _MAX_ALLOC_LEN or (
                    err_norm not in {"strict", "ignore", "replace", "surrogateescape", "surrogatepass"}
                    and len(obj) * 4 > _MAX_ALLOC_LEN
                )
                if needs_chunked:
                    try:
                        codec_info = codecs.lookup(encoding)
                    except LookupError:
                        codec_info = None
                    if codec_info is not None and getattr(codec_info, "_is_text_encoding", True):
                        dec_encoding = encoding
                        if enc_norm in {"utf-16", "utf16", "u16"} and bytes(obj[:2]) not in {
                            b"\xff\xfe",
                            b"\xfe\xff",
                        }:
                            dec_encoding = (
                                "utf-16-le" if codecs.BOM_UTF16 == codecs.BOM_UTF16_LE else "utf-16-be"
                            )
                        elif enc_norm in {"utf-32", "utf32", "u32"} and bytes(obj[:4]) not in {
                            b"\xff\xfe\x00\x00",
                            b"\x00\x00\xfe\xff",
                        }:
                            dec_encoding = (
                                "utf-32-le" if codecs.BOM_UTF32 == codecs.BOM_UTF32_LE else "utf-32-be"
                            )
                        try:
                            dec = codecs.getincrementaldecoder(dec_encoding)(errors)
                            total_chars = 0
                            n_bytes = len(obj)
                            for start in range(0, n_bytes, 65_536):
                                _call_active_tick()
                                end = start + 65_536
                                decoded_chunk = dec.decode(obj[start:end], final=(end >= n_bytes))
                                total_chars += len(decoded_chunk)
                                if total_chars > _MAX_ALLOC_LEN:
                                    raise SandboxSecurityError(
                                        f"Blocked {type(obj).__name__}.decode({encoding!r}, errors={errors!r}) "
                                        f"output length {total_chars} exceeding limit {_MAX_ALLOC_LEN}"
                                    )
                        except (UnicodeError, LookupError, TypeError):
                            pass
        out = obj.decode(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.decode output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "expand" and isinstance(obj, re.Match):
        valid_sig = (len(args) == 1 and not kwargs) or (not args and len(kwargs) == 1 and "template" in kwargs)
        if valid_sig:
            template = args[0] if args else kwargs["template"]
            if isinstance(template, (str, bytes, bytearray)):
                if len(template) > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked re.Match.expand template length {len(template)} exceeding limit {_MAX_ALLOC_LEN}"
                    )
                if isinstance(obj.string, str) == isinstance(template, str):
                    parsed_tpl = _parse_re_sub_template(template)
                    if parsed_tpl is not None:
                        literal_len, group_counts = parsed_tpl
                        est_len: int | None = literal_len
                        for grp, cnt in group_counts.items():
                            try:
                                s_idx = obj.start(grp)
                                e_idx = obj.end(grp)
                            except IndexError:
                                est_len = None
                                break
                            if s_idx >= 0 and e_idx >= s_idx:
                                assert est_len is not None
                                est_len += (e_idx - s_idx) * cnt
                            if est_len is not None and est_len > _MAX_ALLOC_LEN:
                                raise SandboxSecurityError(
                                    f"Blocked re.Match.expand output length (~{est_len}) exceeding limit {_MAX_ALLOC_LEN}"
                                )
                        if est_len is not None and est_len > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked re.Match.expand output length (~{est_len}) exceeding limit {_MAX_ALLOC_LEN}"
                            )
        try:
            out = obj.expand(*args, **kwargs)
        except re.error as exc:
            raise _SandboxReError(exc.msg, exc.pattern, exc.pos) from None
        if isinstance(out, (str, bytes, bytearray)) and len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked re.Match.expand output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr in {"sub", "subn"} and isinstance(obj, re.Pattern):
        repl = args[0] if len(args) >= 1 else kwargs.get("repl")
        string = args[1] if len(args) >= 2 else kwargs.get("string")
        count = args[2] if len(args) >= 3 else kwargs.get("count", 0)
        try:
            return _execute_guarded_re_sub(
                attr,
                getattr(obj, attr),
                obj,
                repl,
                string,
                count,
                0,
                args,
                kwargs,
                is_method=True,
            )
        except re.error as exc:
            raise _SandboxReError(exc.msg, exc.pattern, exc.pos) from None

    if attr == "findall" and isinstance(obj, re.Pattern):
        string = args[0] if len(args) >= 1 else kwargs.get("string")
        try:
            return _execute_guarded_re_findall(
                attr,
                getattr(obj, attr),
                obj,
                string,
                0,
                args,
                kwargs,
                is_method=True,
            )
        except re.error as exc:
            raise _SandboxReError(exc.msg, exc.pattern, exc.pos) from None

    if attr == "split" and isinstance(obj, re.Pattern):
        string = args[0] if len(args) >= 1 else kwargs.get("string")
        maxsplit = args[1] if len(args) >= 2 else kwargs.get("maxsplit", 0)
        try:
            return _execute_guarded_re_split(
                attr,
                getattr(obj, attr),
                obj,
                string,
                maxsplit,
                0,
                args,
                kwargs,
                is_method=True,
            )
        except re.error as exc:
            raise _SandboxReError(exc.msg, exc.pattern, exc.pos) from None

    if attr == "from_bytes" and (obj is int or obj is bool or isinstance(obj, int)):
        max_bytes = _MAX_BIT_RESULT // 8
        call_args = list(args)
        call_kwargs = dict(kwargs)
        raw_bytes = call_args[0] if call_args else call_kwargs.get("bytes")
        if isinstance(raw_bytes, (bytes, bytearray)):
            if len(raw_bytes) > max_bytes:
                raise SandboxSecurityError(
                    f"Blocked int.from_bytes input length {len(raw_bytes)} exceeding limit {max_bytes}"
                )
        elif raw_bytes is not None:
            if (
                isinstance(raw_bytes, (list, tuple, range, dict, set, frozenset))
                and len(raw_bytes) > max_bytes
            ):
                raise SandboxSecurityError(
                    f"Blocked int.from_bytes input length {len(raw_bytes)} exceeding limit {max_bytes}"
                )
            collected: list[Any] = []
            for idx, item in enumerate(raw_bytes):
                if idx & 255 == 0:
                    _call_active_tick()
                if len(collected) >= max_bytes:
                    raise SandboxSecurityError(
                        f"Blocked int.from_bytes input length exceeding limit {max_bytes}"
                    )
                collected.append(item)
            if call_args:
                call_args[0] = collected
            else:
                call_kwargs["bytes"] = collected
        out = getattr(obj, attr)(*call_args, **call_kwargs)
        if isinstance(out, int) and abs(out).bit_length() > _MAX_BIT_RESULT:
            raise SandboxSecurityError(
                f"Blocked int.from_bytes result ({abs(out).bit_length()} bits) exceeding limit {_MAX_BIT_RESULT}"
            )
        return out

    if attr == "join" and isinstance(obj, (str, bytes, bytearray)):
        if len(args) != 1 or kwargs:
            return getattr(obj, attr)(*args, **kwargs)
        sep_len = len(obj)
        pieces: list[Any] = []
        total_len = 0
        for idx, item in enumerate(args[0]):
            if idx & 255 == 0:
                _call_active_tick()
            if isinstance(obj, str):
                if not isinstance(item, str):
                    return obj.join([*pieces, item])
            elif not isinstance(item, (bytes, bytearray)):
                return obj.join([*pieces, item])
            total_len += len(item) + (sep_len if idx > 0 else 0)
            if total_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked join allocation length {total_len} exceeding limit {_MAX_ALLOC_LEN}"
                )
            pieces.append(item)
        return obj.join(pieces)

    if attr == "extend" and isinstance(obj, (list, bytearray)):
        if len(args) != 1 or kwargs:
            return obj.extend(*args, **kwargs)
        iterable = args[0]
        if isinstance(iterable, (list, tuple, str, bytes, bytearray, range, dict, set, frozenset)):
            total_len = len(obj) + len(iterable)
            if total_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked {type(obj).__name__}.extend length {total_len} exceeding limit {_MAX_ALLOC_LEN}"
                )
            obj.extend(bytes(iterable) if (isinstance(obj, bytearray) and iterable is obj) else (list(iterable) if iterable is obj else iterable))
            return None
        base_len = len(obj)
        extra: list[Any] = []
        for idx, item in enumerate(iterable):
            if idx & 255 == 0:
                _call_active_tick()
            if base_len + len(extra) + 1 > _MAX_ALLOC_LEN:
                raise SandboxSecurityError(
                    f"Blocked {type(obj).__name__}.extend length exceeding limit {_MAX_ALLOC_LEN}"
                )
            extra.append(item)
        obj.extend(bytes(extra) if isinstance(obj, bytearray) else extra)
        return None

    if attr in {"zfill", "center", "ljust", "rjust"} and isinstance(obj, (str, bytes, bytearray)):
        width = args[0] if args else kwargs.get("width")
        if isinstance(width, int) and not isinstance(width, bool) and width > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.{attr} length {width} exceeding limit {_MAX_ALLOC_LEN}"
            )
        out = getattr(obj, attr)(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.{attr} length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "replace" and isinstance(obj, (str, bytes, bytearray)):
        if (
            len(args) >= 2
            and len(args) <= 3
            and set(kwargs) <= {"count"}
            and not (len(args) >= 3 and "count" in kwargs)
        ):
            old_sub, new_sub = args[0], args[1]
            types_ok = (
                isinstance(obj, str) and isinstance(old_sub, str) and isinstance(new_sub, str)
            ) or (
                isinstance(obj, (bytes, bytearray))
                and isinstance(old_sub, (bytes, bytearray))
                and isinstance(new_sub, (bytes, bytearray))
            )
            count = args[2] if len(args) == 3 else kwargs.get("count", -1)
            if types_ok and isinstance(count, int):
                if count == 0 or len(new_sub) <= len(old_sub):
                    est_len = len(obj)
                elif len(old_sub) == 0:
                    n_repl = len(obj) + 1 if count < 0 else min(count, len(obj) + 1)
                    est_len = len(obj) + n_repl * len(new_sub)
                else:
                    delta = len(new_sub) - len(old_sub)
                    max_hits = len(obj) // len(old_sub)
                    if count >= 0:
                        max_hits = min(max_hits, count)
                    if len(obj) + max_hits * delta > _MAX_ALLOC_LEN:
                        hits = obj.count(old_sub)
                        if count >= 0:
                            hits = min(hits, count)
                        est_len = len(obj) + hits * delta
                    else:
                        est_len = len(obj) + max_hits * delta
                if est_len > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError(
                        f"Blocked {type(obj).__name__}.replace length {est_len} exceeding limit {_MAX_ALLOC_LEN}"
                    )
        out = getattr(obj, attr)(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.replace length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "expandtabs" and isinstance(obj, (str, bytes, bytearray)):
        if len(args) <= 1 and set(kwargs) <= {"tabsize"} and not (args and "tabsize" in kwargs):
            tabsize = args[0] if args else kwargs.get("tabsize", 8)
            if isinstance(tabsize, int) and tabsize > 0:
                if len(obj) + len(obj) * (tabsize - 1) > _MAX_ALLOC_LEN:
                    tab_tok: str | bytes = "\t" if isinstance(obj, str) else b"\t"
                    tab_count = obj.count(tab_tok)
                    upper_len = len(obj) + tab_count * (tabsize - 1)
                    if upper_len > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked {type(obj).__name__}.expandtabs length {upper_len} exceeding limit {_MAX_ALLOC_LEN}"
                        )
        out = getattr(obj, attr)(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.expandtabs length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "translate" and isinstance(obj, (str, bytes, bytearray)):
        if isinstance(obj, str) and len(args) == 1 and not kwargs:
            table = args[0]
            if isinstance(table, dict):
                expanded: list[tuple[int, int]] = []
                for idx, (k, v) in enumerate(table.items()):
                    if idx & 255 == 0:
                        _call_active_tick()
                    if isinstance(k, int) and 0 <= k <= 0x10FFFF and isinstance(v, str) and len(v) > 1:
                        expanded.append((k, len(v)))
                if expanded:
                    max_rep = max(vlen for _, vlen in expanded)
                    if len(obj) * max_rep > _MAX_ALLOC_LEN:
                        if len(expanded) <= 64:
                            est_len = len(obj)
                            for k, vlen in expanded:
                                _call_active_tick()
                                est_len += obj.count(chr(k)) * (vlen - 1)
                                if est_len > _MAX_ALLOC_LEN:
                                    raise SandboxSecurityError(
                                        f"Blocked str.translate length {est_len} exceeding limit {_MAX_ALLOC_LEN}"
                                    )
                        else:
                            map_lens = dict(expanded)
                            est_len = 0
                            for idx, ch in enumerate(obj):
                                if idx & 255 == 0:
                                    _call_active_tick()
                                est_len += map_lens.get(ord(ch), 1)
                                if est_len > _MAX_ALLOC_LEN:
                                    raise SandboxSecurityError(
                                        f"Blocked str.translate length {est_len} exceeding limit {_MAX_ALLOC_LEN}"
                                    )
            elif isinstance(table, (list, tuple)):
                max_rep = 1
                for idx, v in enumerate(table):
                    if idx & 255 == 0:
                        _call_active_tick()
                    if isinstance(v, str) and len(v) > max_rep:
                        max_rep = len(v)
                if len(obj) * max_rep > _MAX_ALLOC_LEN:
                    est_len = 0
                    for idx, ch in enumerate(obj):
                        if idx & 255 == 0:
                            _call_active_tick()
                        code = ord(ch)
                        rep = table[code] if code < len(table) else 1
                        est_len += len(rep) if isinstance(rep, str) else (0 if rep is None else 1)
                        if est_len > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked str.translate length {est_len} exceeding limit {_MAX_ALLOC_LEN}"
                            )
        out = getattr(obj, attr)(*args, **kwargs)
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.translate length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr in {"upper", "lower", "casefold", "swapcase", "title", "capitalize"} and isinstance(
        obj, (str, bytes, bytearray)
    ):
        if args or kwargs or (isinstance(obj, (bytes, bytearray)) and attr == "casefold"):
            return getattr(obj, attr)(*args, **kwargs)
        if len(obj) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.{attr} input length {len(obj)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        if isinstance(obj, str) and len(obj) > _MAX_ALLOC_LEN // 3 and not obj.isascii():
            total_len = 0
            if attr == "capitalize":
                if obj:
                    total_len = len(obj[:1].capitalize())
                    for start in range(1, len(obj), 65_536):
                        _call_active_tick()
                        total_len += len(obj[start : start + 65_536].lower())
                        if total_len > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked str.capitalize output length ({total_len}) exceeding limit {_MAX_ALLOC_LEN}"
                            )
            elif attr == "title":
                prev_cased = False
                for start in range(0, len(obj), 65_536):
                    _call_active_tick()
                    chunk = obj[start : start + 65_536]
                    if prev_cased:
                        total_len += len(("A" + chunk).title()) - 1
                    else:
                        total_len += len(chunk.title())
                    if total_len > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked str.title output length ({total_len}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
                    last_ch = chunk[-1]
                    prev_cased = last_ch.islower() or last_ch.isupper() or last_ch.istitle()
            else:
                for start in range(0, len(obj), 65_536):
                    _call_active_tick()
                    total_len += len(getattr(obj[start : start + 65_536], attr)())
                    if total_len > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked str.{attr} output length ({total_len}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
        out = getattr(obj, attr)()
        if len(out) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.{attr} output length {len(out)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr == "splitlines" and isinstance(obj, (str, bytes, bytearray)):
        valid_sig = (
            len(args) <= 1
            and set(kwargs) <= {"keepends"}
            and not (args and "keepends" in kwargs)
        )
        if not valid_sig:
            return obj.splitlines(*args, **kwargs)
        keepends = args[0] if args else kwargs.get("keepends", False)
        if not isinstance(keepends, int):
            return obj.splitlines(*args, **kwargs)
        if len(obj) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.splitlines input length {len(obj)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        if len(obj) >= _MAX_ALLOC_LEN // 5:
            break_count = 0
            prev_cr = False
            if isinstance(obj, str):
                ascii_breaks = ("\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e")
                nonascii_breaks = ("\x85", "\u2028", "\u2029")
                for start in range(0, len(obj), 65_536):
                    _call_active_tick()
                    chunk = obj[start : start + 65_536]
                    if prev_cr and chunk.startswith("\n"):
                        break_count -= 1
                    for brk in ascii_breaks:
                        if brk in chunk:
                            break_count += chunk.count(brk)
                    if "\r\n" in chunk:
                        break_count -= chunk.count("\r\n")
                    if not chunk.isascii():
                        for brk in nonascii_breaks:
                            if brk in chunk:
                                break_count += chunk.count(brk)
                    prev_cr = chunk.endswith("\r")
                    est_size = 4 * break_count + len(obj)
                    if est_size > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked str.splitlines output size (~{est_size}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
            else:
                for start in range(0, len(obj), 65_536):
                    _call_active_tick()
                    chunk_b = obj[start : start + 65_536]
                    if prev_cr and chunk_b.startswith(b"\n"):
                        break_count -= 1
                    break_count += (
                        chunk_b.count(b"\n") + chunk_b.count(b"\r") - chunk_b.count(b"\r\n")
                    )
                    prev_cr = chunk_b.endswith(b"\r")
                    est_size = 4 * break_count + len(obj)
                    if est_size > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked {type(obj).__name__}.splitlines output size (~{est_size}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
        out = obj.splitlines(*args, **kwargs)
        est_size = 4 * max(0, len(out) - 1) + len(obj)
        if est_size > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.splitlines output size ({est_size}) exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    if attr in {"split", "rsplit"} and isinstance(obj, (str, bytes, bytearray)):
        valid_sig = (
            len(args) <= 2
            and set(kwargs) <= {"sep", "maxsplit"}
            and not (args and "sep" in kwargs)
            and not (len(args) >= 2 and "maxsplit" in kwargs)
        )
        if not valid_sig:
            return getattr(obj, attr)(*args, **kwargs)
        sep = args[0] if args else kwargs.get("sep", None)
        maxsplit = args[1] if len(args) >= 2 else kwargs.get("maxsplit", -1)
        if not isinstance(maxsplit, int):
            return getattr(obj, attr)(*args, **kwargs)
        if sep is not None:
            if isinstance(obj, str):
                if not isinstance(sep, str) or len(sep) == 0:
                    return getattr(obj, attr)(*args, **kwargs)
            elif not isinstance(sep, (bytes, bytearray)) or len(sep) == 0:
                return getattr(obj, attr)(*args, **kwargs)
        if len(obj) > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.{attr} input length {len(obj)} exceeding limit {_MAX_ALLOC_LEN}"
            )
        sep_step = len(sep) if sep is not None else 2
        max_possible_items = (len(obj) // sep_step) + 1
        bounded_items = min(max_possible_items, maxsplit + 1) if maxsplit >= 0 else max_possible_items
        if 4 * bounded_items + len(obj) > _MAX_ALLOC_LEN:
            if sep is not None:
                if len(sep) == 1:
                    hits = 0
                    for start in range(0, len(obj), 65_536):
                        _call_active_tick()
                        hits += obj[start : start + 65_536].count(sep)
                        cur_items = min(hits, maxsplit) + 1 if maxsplit >= 0 else hits + 1
                        est_size = 4 * max(0, cur_items - 1) + len(obj)
                        if est_size > _MAX_ALLOC_LEN:
                            raise SandboxSecurityError(
                                f"Blocked {type(obj).__name__}.{attr} output size (~{est_size}) exceeding limit {_MAX_ALLOC_LEN}"
                            )
                else:
                    hits = obj.count(sep)
                    cur_items = min(hits, maxsplit) + 1 if maxsplit >= 0 else hits + 1
                    est_size = 4 * max(0, cur_items - 1) + len(obj)
                    if est_size > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked {type(obj).__name__}.{attr} output size (~{est_size}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
            else:
                total_tokens = 0
                chunk_count = 0
                for start in range(0, len(obj), 65_536):
                    _call_active_tick()
                    chunk = obj[start : start + 65_536]
                    total_tokens += len(chunk.split())
                    chunk_count += 1
                    min_tokens = max(0, total_tokens - (chunk_count - 1))
                    cur_items = min(min_tokens, maxsplit + 1) if maxsplit >= 0 else min_tokens
                    est_size = 4 * max(0, cur_items - 1) + len(obj)
                    if est_size > _MAX_ALLOC_LEN:
                        raise SandboxSecurityError(
                            f"Blocked {type(obj).__name__}.{attr} output size (~{est_size}) exceeding limit {_MAX_ALLOC_LEN}"
                        )
        out = getattr(obj, attr)(*args, **kwargs)
        est_size = 4 * max(0, len(out) - 1) + len(obj)
        if est_size > _MAX_ALLOC_LEN:
            raise SandboxSecurityError(
                f"Blocked {type(obj).__name__}.{attr} output size ({est_size}) exceeding limit {_MAX_ALLOC_LEN}"
            )
        return out

    return getattr(obj, attr)(*args, **kwargs)


def _rlm_get_method(obj: Any, attr: str) -> _SandboxCallableProxy:
    """Return an opaque guarded proxy when a guarded sequence or `int`/`str`/`bytes` method is accessed."""
    if obj is _SAFE_INT_PROXY:
        obj = int
    elif obj is _SAFE_STR_PROXY:
        obj = str
    elif obj is _SAFE_BYTES_PROXY:
        obj = bytes
    _ = getattr(obj, attr)
    type_label = obj.__name__ if isinstance(obj, type) else type(obj).__name__
    return _SandboxCallableProxy(
        f"{type_label}.{attr}",
        lambda *args, **kwargs: _rlm_method_call(obj, attr, *args, **kwargs),
    )


_SAFE_INT_PROXY = _SandboxCallableProxy("int", _safe_int)
_SAFE_STR_PROXY = _SandboxCallableProxy("str", _safe_str)
_SAFE_BYTES_PROXY = _SandboxCallableProxy("bytes", _safe_bytes)
_SAFE_DIVMOD_PROXY = _SandboxCallableProxy("divmod", _safe_divmod)
_SAFE_REPR_PROXY = _SandboxCallableProxy("repr", _safe_repr)
_SAFE_ASCII_PROXY = _SandboxCallableProxy("ascii", _safe_ascii)
_SAFE_ISINSTANCE_PROXY = _SandboxCallableProxy("isinstance", _safe_isinstance)


SAFE_BUILTINS: dict[str, Any] = {
    "bool": bool,
    "int": _SAFE_INT_PROXY,
    "float": float,
    "str": _SAFE_STR_PROXY,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "frozenset": frozenset,
    "bytes": _SAFE_BYTES_PROXY,
    "complex": complex,
    "len": len,
    "range": _SandboxCallableProxy("range", _bounded_range),
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "reversed": reversed,
    "sorted": sorted,
    "any": any,
    "all": all,
    "iter": _SandboxCallableProxy("iter", _safe_iter),
    "next": next,
    "slice": slice,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": _SandboxCallableProxy("sum", _safe_sum),
    "round": round,
    "pow": _SandboxCallableProxy("pow", _safe_pow),
    "divmod": _SAFE_DIVMOD_PROXY,
    "chr": chr,
    "ord": ord,
    "repr": _SAFE_REPR_PROXY,
    "ascii": _SAFE_ASCII_PROXY,
    "format": _SandboxCallableProxy("format", _safe_format),
    "isinstance": _SAFE_ISINSTANCE_PROXY,
    "callable": callable,
    "hash": hash,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "RuntimeError": RuntimeError,
    "ZeroDivisionError": ZeroDivisionError,
    "StopIteration": StopIteration,
    "__import__": _SandboxCallableProxy("__import__", _safe_import),
}


def _validate_bound_ident(ident: str | None, kind: str) -> None:
    """Validate that a bound identifier does not shadow internal, forbidden, or `_`-prefixed names."""
    if not ident:
        return
    if ident in FORBIDDEN_NAMES or ident.startswith("_"):
        raise SandboxSecurityError(f"Blocked forbidden {kind} identifier: {ident!r}")


def validate_ast_safety(code: str, *, max_ast_nodes: int = 2000) -> ast.Module:
    """Parse and strictly validate Python source code against the RLM AST whitelist."""
    if not isinstance(code, str):
        raise SandboxSecurityError("REPL code must be a string")
    if isinstance(max_ast_nodes, bool) or not isinstance(max_ast_nodes, int) or max_ast_nodes <= 0:
        raise ValueError("max_ast_nodes must be a positive integer")

    tree = ast.parse(code, mode="exec")
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > max_ast_nodes:
            raise SandboxSecurityError(f"Blocked AST node limit exceeded ({node_count} > {max_ast_nodes})")
        if type(node) not in ALLOWED_AST_NODES:
            raise SandboxSecurityError(f"Blocked forbidden AST construct: {type(node).__name__}")

        if isinstance(node, ast.Import):
            for alias in node.names:
                mod_name = alias.name
                root_mod = mod_name.split(".")[0]
                if mod_name == "*" or mod_name not in SAFE_MODULES or root_mod in FORBIDDEN_MODULES:
                    raise SandboxSecurityError(f"Blocked forbidden import: {mod_name!r}")
                _validate_bound_ident(alias.asname, "import alias")

        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                raise SandboxSecurityError("Blocked relative import in sandbox")
            mod_name = node.module or ""
            root_mod = mod_name.split(".")[0]
            if mod_name not in SAFE_MODULES or root_mod in FORBIDDEN_MODULES:
                raise SandboxSecurityError(f"Blocked forbidden import-from module: {mod_name!r}")
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    raise SandboxSecurityError(f"Blocked forbidden import member: {alias.name!r}")
                _validate_bound_ident(alias.asname, "import alias")

        elif isinstance(node, ast.FunctionDef):
            _validate_bound_ident(node.name, "function")
            all_args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg_node in all_args:
                _validate_bound_ident(arg_node.arg, "argument")

        elif isinstance(node, ast.arg):
            _validate_bound_ident(node.arg, "argument")

        elif isinstance(node, ast.keyword):
            if node.arg is not None and (node.arg in FORBIDDEN_NAMES or node.arg.startswith("__")):
                raise SandboxSecurityError(f"Blocked forbidden keyword argument: {node.arg!r}")

        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                raise SandboxSecurityError("Blocked bare 'except:' handler in sandbox")
            _validate_bound_ident(node.name, "except target")

        elif isinstance(node, ast.Attribute):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise SandboxSecurityError("Attribute mutation is blocked in sandbox")
            if node.attr in FORBIDDEN_ATTRS or node.attr.startswith("_"):
                raise SandboxSecurityError(f"Blocked forbidden attribute access: {node.attr!r}")

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise SandboxSecurityError(f"Blocked forbidden name reference: {node.id!r}")

        elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Pow, ast.LShift, ast.Mult)):
            if not isinstance(node.target, ast.Name):
                raise SandboxSecurityError(
                    f"Blocked augmented {type(node.op).__name__} on non-variable target in sandbox"
                )

        elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Add, ast.Sub, ast.FloorDiv, ast.Mod)):
            if not isinstance(node.target, (ast.Name, ast.Subscript)):
                raise SandboxSecurityError(
                    f"Blocked augmented {type(node.op).__name__} on unsupported target in sandbox"
                )

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if not isinstance(node.right.value, bool) and abs(node.right.value) > _MAX_EXPONENT:
                    raise SandboxSecurityError(
                        f"Blocked exponent {node.right.value} exceeding sandbox limit {_MAX_EXPONENT}"
                    )

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                if not isinstance(node.right.value, bool) and (node.right.value < 0 or node.right.value > _MAX_LSHIFT):
                    raise SandboxSecurityError(
                        f"Blocked shift width {node.right.value} exceeding sandbox limit {_MAX_LSHIFT}"
                    )

    return tree


class _LoopGuardTransformer(ast.NodeTransformer):
    """Inject `__rlm_tick__()` checkpoints and rewrite bounded binary operators."""

    @staticmethod
    def _tick_stmt() -> ast.Expr:
        """Build an AST expression statement calling `__rlm_tick__()`."""
        return ast.Expr(value=ast.Call(func=ast.Name(id="__rlm_tick__", ctx=ast.Load()), args=[], keywords=[]))

    @staticmethod
    def _tick_filter() -> ast.Compare:
        """Build a comprehension filter expression calling `__rlm_tick__()`."""
        return ast.Compare(
            left=ast.Call(func=ast.Name(id="__rlm_tick__", ctx=ast.Load()), args=[], keywords=[]),
            ops=[ast.Is()],
            comparators=[ast.Constant(value=None)],
        )

    def visit_For(self, node: ast.For) -> ast.AST:
        """Instrument `for` loop body with a step/timeout tick."""
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        """Instrument `while` loop body with a step/timeout tick."""
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        """Instrument user-defined function entry with a step/timeout tick."""
        self.generic_visit(node)
        node.body.insert(0, self._tick_stmt())
        return node

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        """Instrument lambda evaluation with a step/timeout tick."""
        self.generic_visit(node)
        node.body = ast.BoolOp(
            op=ast.Or(),
            values=[
                ast.Call(func=ast.Name(id="__rlm_tick__", ctx=ast.Load()), args=[], keywords=[]),
                node.body,
            ],
        )
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        """Instrument comprehension iteration with a step/timeout tick."""
        self.generic_visit(node)
        node.ifs.insert(0, self._tick_filter())
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Rewrite `**`, `<<`, `*`, `+`, `-`, `//`, and `%` operations to runtime-bounded helper calls."""
        self.generic_visit(node)
        helper_name: str | None = None
        if isinstance(node.op, ast.Pow):
            helper_name = "__rlm_pow__"
        elif isinstance(node.op, ast.LShift):
            helper_name = "__rlm_lshift__"
        elif isinstance(node.op, ast.Mult):
            helper_name = "__rlm_mul__"
        elif isinstance(node.op, ast.Add):
            helper_name = "__rlm_add__"
        elif isinstance(node.op, ast.Sub):
            helper_name = "__rlm_sub__"
        elif isinstance(node.op, ast.FloorDiv):
            helper_name = "__rlm_floordiv__"
        elif isinstance(node.op, ast.Mod):
            helper_name = "__rlm_mod__"
        if helper_name is not None:
            return ast.Call(
                func=ast.Name(id=helper_name, ctx=ast.Load()),
                args=[node.left, node.right],
                keywords=[],
            )
        return node

    @classmethod
    def _slice_to_expr(cls, sl: ast.AST) -> ast.expr:
        """Convert an AST slice node (or tuple containing slices) into a runtime `slice(...)` expression."""
        if isinstance(sl, ast.Slice):
            return ast.Call(
                func=ast.Name(id="slice", ctx=ast.Load()),
                args=[
                    sl.lower if sl.lower is not None else ast.Constant(value=None),
                    sl.upper if sl.upper is not None else ast.Constant(value=None),
                    sl.step if sl.step is not None else ast.Constant(value=None),
                ],
                keywords=[],
            )
        if isinstance(sl, ast.Tuple):
            return ast.Tuple(elts=[cls._slice_to_expr(elt) for elt in sl.elts], ctx=ast.Load())
        return sl  # type: ignore[return-value]

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        """Wrap subscript assignment targets with `__rlm_target__` to bound `list`/`bytearray` slice growth."""
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Store):
            node.value = ast.Call(
                func=ast.Name(id="__rlm_target__", ctx=ast.Load()),
                args=[node.value],
                keywords=[],
            )
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        """Rewrite `**=`, `<<=`, `*=`, `+=`, `-=`, `//=`, and `%=` assignments to runtime-bounded helper calls."""
        aug_helpers: dict[type[ast.operator], tuple[str, str]] = {
            ast.Add: ("__rlm_iadd__", "__rlm_sub_add__"),
            ast.Sub: ("__rlm_isub__", "__rlm_sub_sub__"),
            ast.FloorDiv: ("__rlm_ifloordiv__", "__rlm_sub_floordiv__"),
            ast.Mod: ("__rlm_imod__", "__rlm_sub_mod__"),
        }
        op_type = type(node.op)
        if op_type in aug_helpers and isinstance(node.target, ast.Subscript):
            _, sub_helper = aug_helpers[op_type]
            target_container = self.visit(node.target.value)
            target_slice = self.visit(node.target.slice)
            rhs_val = self.visit(node.value)
            return ast.Expr(
                value=ast.Call(
                    func=ast.Name(id=sub_helper, ctx=ast.Load()),
                    args=[target_container, self._slice_to_expr(target_slice), rhs_val],
                    keywords=[],
                )
            )
        self.generic_visit(node)
        if op_type in aug_helpers:
            name_helper, _ = aug_helpers[op_type]
            if isinstance(node.target, ast.Name):
                load_target = ast.Name(id=node.target.id, ctx=ast.Load())
                return ast.Assign(
                    targets=[node.target],
                    value=ast.Call(
                        func=ast.Name(id=name_helper, ctx=ast.Load()),
                        args=[load_target, node.value],
                        keywords=[],
                    ),
                )
            return node

        helper_name: str | None = None
        if isinstance(node.op, ast.Pow):
            helper_name = "__rlm_pow__"
        elif isinstance(node.op, ast.LShift):
            helper_name = "__rlm_lshift__"
        elif isinstance(node.op, ast.Mult):
            helper_name = "__rlm_mul__"
        if helper_name is not None and isinstance(node.target, ast.Name):
            load_target = ast.Name(id=node.target.id, ctx=ast.Load())
            return ast.Assign(
                targets=[node.target],
                value=ast.Call(
                    func=ast.Name(id=helper_name, ctx=ast.Load()),
                    args=[load_target, node.value],
                    keywords=[],
                ),
            )
        return node

    def _rewrite_starred_seq(
        self,
        kind: str,
        node: ast.List | ast.Tuple | ast.Set,
    ) -> ast.AST:
        """Rewrite sequence literals containing `*` unpacking into bounded `__rlm_build_seq__` calls."""
        self.generic_visit(node)
        if not any(isinstance(elt, ast.Starred) for elt in node.elts):
            return node
        item_pairs: list[ast.expr] = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                item_pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value="star"), elt.value],
                        ctx=ast.Load(),
                    )
                )
            else:
                item_pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value="single"), elt],
                        ctx=ast.Load(),
                    )
                )
        return ast.Call(
            func=ast.Name(id="__rlm_build_seq__", ctx=ast.Load()),
            args=[ast.Constant(value=kind), ast.List(elts=item_pairs, ctx=ast.Load())],
            keywords=[],
        )

    def visit_List(self, node: ast.List) -> ast.AST:
        """Guard list literals containing `*` starred unpacking in Load context."""
        if isinstance(node.ctx, ast.Load):
            return self._rewrite_starred_seq("list", node)
        return self.generic_visit(node)

    def visit_Tuple(self, node: ast.Tuple) -> ast.AST:
        """Guard tuple literals containing `*` starred unpacking in Load context."""
        if isinstance(node.ctx, ast.Load):
            return self._rewrite_starred_seq("tuple", node)
        return self.generic_visit(node)

    def visit_Set(self, node: ast.Set) -> ast.AST:
        """Guard set literals containing `*` starred unpacking."""
        return self._rewrite_starred_seq("set", node)

    @staticmethod
    def _wrap_starred_call_args(args: list[ast.expr]) -> list[ast.expr]:
        """Wrap positional call arguments containing `*` unpacking in a bounded `__rlm_build_seq__` tuple."""
        if not any(isinstance(arg, ast.Starred) for arg in args):
            return args
        item_pairs: list[ast.expr] = []
        for arg in args:
            if isinstance(arg, ast.Starred):
                item_pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value="star"), arg.value],
                        ctx=ast.Load(),
                    )
                )
            else:
                item_pairs.append(
                    ast.Tuple(
                        elts=[ast.Constant(value="single"), arg],
                        ctx=ast.Load(),
                    )
                )
        seq_call = ast.Call(
            func=ast.Name(id="__rlm_build_seq__", ctx=ast.Load()),
            args=[ast.Constant(value="tuple"), ast.List(elts=item_pairs, ctx=ast.Load())],
            keywords=[],
        )
        return [ast.Starred(value=seq_call, ctx=ast.Load())]

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Intercept guarded method calls and bound `*` starred positional call arguments."""
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.ctx, ast.Load)
            and node.func.attr in _GUARDED_METHODS
        ):
            target_obj = self.visit(node.func.value)
            args = self._wrap_starred_call_args([self.visit(arg) for arg in node.args])
            keywords = [self.visit(kw) for kw in node.keywords]
            return ast.Call(
                func=ast.Name(id="__rlm_method_call__", ctx=ast.Load()),
                args=[target_obj, ast.Constant(value=node.func.attr), *args],
                keywords=keywords,
            )
        self.generic_visit(node)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            node.args = self._wrap_starred_call_args(node.args)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """Wrap non-call loads of guarded sequence methods (`join`, `extend`, padding) via `__rlm_get_method__`."""
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load) and node.attr in _GUARDED_METHODS:
            return ast.Call(
                func=ast.Name(id="__rlm_get_method__", ctx=ast.Load()),
                args=[node.value, ast.Constant(value=node.attr)],
                keywords=[],
            )
        return node

    def visit_JoinedStr(self, node: ast.JoinedStr) -> ast.AST:
        """Rewrite f-strings to enforce bounded formatting and total length `<= _MAX_ALLOC_LEN`."""
        self.generic_visit(node)
        if not node.values:
            return ast.Constant(value="")
        parts: list[ast.expr] = []
        for item in node.values:
            if isinstance(item, ast.FormattedValue):
                expr = item.value
                if item.conversion == 114:
                    expr = ast.Call(func=ast.Name(id="repr", ctx=ast.Load()), args=[expr], keywords=[])
                elif item.conversion == 115:
                    expr = ast.Call(func=ast.Name(id="str", ctx=ast.Load()), args=[expr], keywords=[])
                elif item.conversion == 97:
                    expr = ast.Call(func=ast.Name(id="ascii", ctx=ast.Load()), args=[expr], keywords=[])
                spec_expr: ast.expr = (
                    item.format_spec if item.format_spec is not None else ast.Constant(value="")
                )
                parts.append(
                    ast.Call(
                        func=ast.Name(id="__rlm_format__", ctx=ast.Load()),
                        args=[expr, spec_expr],
                        keywords=[],
                    )
                )
            else:
                parts.append(item)
        return ast.Call(
            func=ast.Name(id="__rlm_fstr__", ctx=ast.Load()),
            args=parts,
            keywords=[],
        )


def _safe_measure_str(
    obj: Any,
    *,
    _seen: set[int] | None = None,
    _depth: int = 0,
    max_depth: int = 32,
) -> str:
    """Safely stringify arbitrary objects with cycle detection, depth cap, and `__str__` error guard."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return str(obj)
    if _depth >= max_depth:
        return "[max_depth]"
    if isinstance(obj, (list, tuple, dict, set, frozenset)):
        if _seen is None:
            _seen = set()
        obj_id = id(obj)
        if obj_id in _seen:
            return "[cyclic]"
        _seen.add(obj_id)
        try:
            if isinstance(obj, dict):
                parts = [
                    f"{_safe_measure_str(k, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)}: "
                    f"{_safe_measure_str(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)}"
                    for k, v in obj.items()
                ]
                return "{" + ", ".join(parts) + "}"
            if isinstance(obj, list):
                parts = [
                    _safe_measure_str(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)
                    for v in obj
                ]
                return "[" + ", ".join(parts) + "]"
            if isinstance(obj, tuple):
                parts = [
                    _safe_measure_str(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)
                    for v in obj
                ]
                return "(" + ", ".join(parts) + ")"
            parts = [
                _safe_measure_str(v, _seen=_seen, _depth=_depth + 1, max_depth=max_depth)
                for v in obj
            ]
            return "{" + ", ".join(parts) + "}"
        finally:
            _seen.remove(obj_id)
    try:
        return str(obj)
    except Exception:
        return f"<{type(obj).__name__}>"


def build_context_metadata(
    context: Any,
    *,
    segment_size: int = 4000,
    max_depth: int = 32,
) -> dict[str, Any]:
    """Compute compact structural metadata for an offloaded context without embedding raw payload."""
    if isinstance(segment_size, bool) or not isinstance(segment_size, int) or segment_size <= 0:
        raise ValueError("segment_size must be a positive integer")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth <= 0:
        raise ValueError("max_depth must be a positive integer")

    if isinstance(context, str):
        total_len = len(context)
        lines = context.splitlines()
        line_count = len(lines)
        if total_len == 0:
            raw_lengths: list[int] = []
        else:
            raw_lengths = [min(segment_size, total_len - start) for start in range(0, total_len, segment_size)]
    elif isinstance(context, (list, tuple)):
        seen: set[int] = {id(context)}
        serialized = [_safe_measure_str(item, _seen=seen, _depth=1, max_depth=max_depth) for item in context]
        raw_lengths = [len(item) for item in serialized]
        total_len = sum(raw_lengths)
        line_count = len(serialized)
    elif isinstance(context, dict):
        seen = {id(context)}
        raw_lengths = [
            len(
                f"{_safe_measure_str(k, _seen=seen, _depth=1, max_depth=max_depth)}: "
                f"{_safe_measure_str(v, _seen=seen, _depth=1, max_depth=max_depth)}"
            )
            for k, v in context.items()
        ]
        total_len = sum(raw_lengths)
        line_count = len(context)
    else:
        text = _safe_measure_str(context, max_depth=max_depth)
        total_len = len(text)
        line_count = len(text.splitlines())
        raw_lengths = [min(segment_size, total_len - start) for start in range(0, total_len, segment_size)] if total_len else []

    segment_count = len(raw_lengths)
    truncated = segment_count > 20
    display_lengths = raw_lengths[:10] + raw_lengths[-5:] if truncated else raw_lengths

    return {
        "context_type": type(context).__name__,
        "context_total_length": int(total_len),
        "line_count": int(line_count),
        "segment_count": int(segment_count),
        "segment_lengths": display_lengths,
        "segment_lengths_truncated": truncated,
        "available_helpers": ["re", "json", "math", "statistics", "llm_query", "llm_query_batch"],
    }


def format_metadata_header(meta: dict[str, Any]) -> str:
    """Format a compact metadata summary header for the root prompt without raw context text."""
    return (
        f"Context metadata: type={meta['context_type']}, "
        f"total_length={meta['context_total_length']}, "
        f"line_count={meta['line_count']}, "
        f"segment_count={meta['segment_count']}, "
        f"segment_lengths={meta['segment_lengths']}, "
        f"helpers={meta['available_helpers']}"
    )


class REPLSandbox:
    """Persistent AST-restricted Python REPL holding an offloaded `context` variable."""

    def __init__(
        self,
        context: Any,
        *,
        llm_query: Callable[[str], str] | None = None,
        llm_query_batch: Callable[[Sequence[str]], list[str]] | None = None,
        max_stdout_chars: int = 4000,
        timeout_s: float = 10.0,
        max_ast_nodes: int = 2000,
        max_loop_steps: int = 100_000,
    ) -> None:
        """Initialize the persistent REPL namespace and resource caps."""
        if isinstance(max_stdout_chars, bool) or not isinstance(max_stdout_chars, int) or max_stdout_chars <= 0:
            raise ValueError("max_stdout_chars must be a positive integer")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
            or float(timeout_s) > 3600.0
        ):
            raise ValueError("timeout_s must be in (0.0, 3600.0]")
        if isinstance(max_ast_nodes, bool) or not isinstance(max_ast_nodes, int) or max_ast_nodes <= 0:
            raise ValueError("max_ast_nodes must be a positive integer")
        if isinstance(max_loop_steps, bool) or not isinstance(max_loop_steps, int) or max_loop_steps <= 0:
            raise ValueError("max_loop_steps must be a positive integer")

        self.max_stdout_chars = max_stdout_chars
        self.timeout_s = float(timeout_s)
        self.max_ast_nodes = max_ast_nodes
        self.max_loop_steps = max_loop_steps

        def _default_llm_query(prompt: str) -> str:
            """Raise `RuntimeError` when `llm_query` is invoked without a bound backend."""
            raise RuntimeError(f"llm_query is unavailable in standalone sandbox (prompt len={len(str(prompt))})")

        def _default_llm_query_batch(prompts: Sequence[str]) -> list[str]:
            """Raise `RuntimeError` when `llm_query_batch` is invoked without a bound backend."""
            raise RuntimeError(f"llm_query_batch is unavailable in standalone sandbox (count={len(prompts)})")

        query_fn = llm_query or _default_llm_query
        batch_fn = llm_query_batch or _default_llm_query_batch
        wrapped_query = (
            query_fn
            if isinstance(query_fn, _SandboxCallableProxy)
            else _SandboxCallableProxy("llm_query", query_fn)
        )
        wrapped_batch = (
            batch_fn
            if isinstance(batch_fn, _SandboxCallableProxy)
            else _SandboxCallableProxy("llm_query_batch", batch_fn)
        )

        self.namespace: dict[str, Any] = {
            "context": context,
            "re": _SAFE_MODULE_MAP["re"],
            "json": _SAFE_MODULE_MAP["json"],
            "math": _SAFE_MODULE_MAP["math"],
            "statistics": _SAFE_MODULE_MAP["statistics"],
            "llm_query": wrapped_query,
            "llm_query_batch": wrapped_batch,
        }

    def _truncate_stdout(self, raw_stdout: str) -> tuple[str, bool]:
        """Truncate stdout strictly to `self.max_stdout_chars` without mutating REPL state."""
        if len(raw_stdout) <= self.max_stdout_chars:
            return raw_stdout, False
        suffix = "\n...[truncated]"
        if self.max_stdout_chars >= len(suffix) + 1:
            return raw_stdout[: self.max_stdout_chars - len(suffix)] + suffix, True
        return raw_stdout[: self.max_stdout_chars], True

    def user_variables(self) -> list[str]:
        """Return sorted names of user-defined variables currently in the REPL namespace."""
        return sorted(k for k in self.namespace if k not in _INTERNAL_NAMESPACE_KEYS)

    def get_var(self, name: str) -> tuple[bool, Any]:
        """Look up a variable in the persistent REPL namespace, returning `(found, value)`."""
        if not name or name in FORBIDDEN_NAMES or name.startswith("__") or name not in self.namespace:
            return False, None
        return True, self.namespace[name]

    def execute(self, code: str) -> ExecutionResult:
        """Validate, instrument, and execute a Python snippet inside the persistent REPL."""
        started = time.monotonic()
        stdout_buf = io.StringIO()
        stdout_buf_len = 0
        total_stdout_chars = 0
        buf_cap = self.max_stdout_chars + 64

        def _sandbox_print(*args: Any, sep: str | None = " ", end: str | None = "\n", file: Any = None, flush: bool = False) -> None:
            """Capture bounded sandboxed `print` output while enforcing `_MAX_ALLOC_LEN` cumulative limit."""
            nonlocal stdout_buf_len, total_stdout_chars
            del file, flush
            sep_str = " " if sep is None else sep
            end_str = "\n" if end is None else end
            if not isinstance(sep_str, str):
                raise TypeError(f"sep must be None or a string, not {type(sep_str).__name__}")
            if not isinstance(end_str, str):
                raise TypeError(f"end must be None or a string, not {type(end_str).__name__}")
            if len(end_str) > _MAX_ALLOC_LEN or len(sep_str) * max(0, len(args) - 1) > _MAX_ALLOC_LEN:
                raise SandboxSecurityError("Blocked print output exceeding allocation limit")

            pieces: list[str] = []
            pieces_len = 0
            for idx, arg in enumerate(args):
                if idx & 255 == 0 and idx > 0:
                    _call_active_tick()
                text = _safe_str(arg)
                pieces_len += len(text)
                if pieces_len > _MAX_ALLOC_LEN:
                    raise SandboxSecurityError("Blocked print output exceeding allocation limit")
                pieces.append(text)

            chunk_len = pieces_len + len(sep_str) * max(0, len(pieces) - 1) + len(end_str)
            if chunk_len > _MAX_ALLOC_LEN or total_stdout_chars + chunk_len > _MAX_ALLOC_LEN:
                raise SandboxSecurityError("Blocked print output exceeding allocation limit")
            total_stdout_chars += chunk_len

            if stdout_buf_len < buf_cap:
                chunk = sep_str.join(pieces) + end_str
                remaining = buf_cap - stdout_buf_len
                if len(chunk) > remaining:
                    stdout_buf.write(chunk[:remaining])
                    stdout_buf_len += remaining
                else:
                    stdout_buf.write(chunk)
                    stdout_buf_len += len(chunk)

        exec_builtins = dict(SAFE_BUILTINS)
        exec_builtins["print"] = _SandboxCallableProxy("print", _sandbox_print)

        steps = 0
        deadline = started + self.timeout_s
        abort_exc: _SandboxAbort | None = None

        def _rlm_tick() -> None:
            """Enforce loop-step and wall-clock limits using an uncatchable `_SandboxAbort`."""
            nonlocal steps, abort_exc
            if abort_exc is not None:
                raise abort_exc
            steps += 1
            if steps > self.max_loop_steps:
                abort_exc = _SandboxAbort(
                    SandboxSecurityError(f"Blocked loop step limit exceeded ({self.max_loop_steps})")
                )
                raise abort_exc
            if time.monotonic() > deadline:
                abort_exc = _SandboxAbort(
                    TimeoutError(f"REPL execution exceeded timeout_s={self.timeout_s}")
                )
                raise abort_exc

        try:
            tree = validate_ast_safety(code, max_ast_nodes=self.max_ast_nodes)
            instrumented = ast.fix_missing_locations(_LoopGuardTransformer().visit(tree))
            compiled = compile(instrumented, "<rlm-repl>", "exec")
        except (SandboxSecurityError, SyntaxError, ValueError) as exc:
            elapsed = time.monotonic() - started
            return ExecutionResult(
                ok=False,
                stdout="",
                truncated=False,
                error=f"Blocked ({type(exc).__name__}): {exc}",
                elapsed_s=elapsed,
                variables=self.user_variables(),
            )

        prev_tick = getattr(_ACTIVE_TICK_LOCAL, "tick", None)
        _ACTIVE_TICK_LOCAL.tick = _rlm_tick
        self.namespace["__builtins__"] = exec_builtins
        self.namespace["__rlm_tick__"] = _rlm_tick
        self.namespace["__rlm_pow__"] = _rlm_pow
        self.namespace["__rlm_lshift__"] = _rlm_lshift
        self.namespace["__rlm_mul__"] = _rlm_mul
        self.namespace["__rlm_add__"] = _rlm_add
        self.namespace["__rlm_iadd__"] = _rlm_iadd
        self.namespace["__rlm_sub_add__"] = _rlm_sub_add
        self.namespace["__rlm_sub__"] = _rlm_sub
        self.namespace["__rlm_isub__"] = _rlm_isub
        self.namespace["__rlm_sub_sub__"] = _rlm_sub_sub
        self.namespace["__rlm_floordiv__"] = _rlm_floordiv
        self.namespace["__rlm_ifloordiv__"] = _rlm_ifloordiv
        self.namespace["__rlm_sub_floordiv__"] = _rlm_sub_floordiv
        self.namespace["__rlm_method_call__"] = _rlm_method_call
        self.namespace["__rlm_get_method__"] = _rlm_get_method
        self.namespace["__rlm_fstr__"] = _rlm_fstr
        self.namespace["__rlm_format__"] = _safe_format
        self.namespace["__rlm_mod__"] = _rlm_mod
        self.namespace["__rlm_imod__"] = _rlm_imod
        self.namespace["__rlm_sub_mod__"] = _rlm_sub_mod
        self.namespace["__rlm_build_seq__"] = _rlm_build_seq
        self.namespace["__rlm_target__"] = _rlm_target
        try:
            exec(compiled, self.namespace, self.namespace)
            if abort_exc is not None:
                raise abort_exc
        except _SandboxAbort as abort:
            stdout, truncated = self._truncate_stdout(stdout_buf.getvalue())
            elapsed = time.monotonic() - started
            pub = abort.public_exc
            return ExecutionResult(
                ok=False,
                stdout=stdout,
                truncated=truncated,
                error=f"Blocked/Error ({type(pub).__name__}): {pub}",
                elapsed_s=elapsed,
                variables=self.user_variables(),
            )
        except Exception as exc:
            pub_exc = abort_exc.public_exc if abort_exc is not None else exc
            stdout, truncated = self._truncate_stdout(stdout_buf.getvalue())
            elapsed = time.monotonic() - started
            return ExecutionResult(
                ok=False,
                stdout=stdout,
                truncated=truncated,
                error=f"Blocked/Error ({type(pub_exc).__name__}): {pub_exc}",
                elapsed_s=elapsed,
                variables=self.user_variables(),
            )
        finally:
            _ACTIVE_TICK_LOCAL.tick = prev_tick
            self.namespace.pop("__rlm_target__", None)
            self.namespace.pop("__rlm_build_seq__", None)
            self.namespace.pop("__rlm_sub_mod__", None)
            self.namespace.pop("__rlm_imod__", None)
            self.namespace.pop("__rlm_mod__", None)
            self.namespace.pop("__rlm_format__", None)
            self.namespace.pop("__rlm_fstr__", None)
            self.namespace.pop("__rlm_get_method__", None)
            self.namespace.pop("__rlm_method_call__", None)
            self.namespace.pop("__rlm_sub_floordiv__", None)
            self.namespace.pop("__rlm_ifloordiv__", None)
            self.namespace.pop("__rlm_floordiv__", None)
            self.namespace.pop("__rlm_sub_sub__", None)
            self.namespace.pop("__rlm_isub__", None)
            self.namespace.pop("__rlm_sub__", None)
            self.namespace.pop("__rlm_sub_add__", None)
            self.namespace.pop("__rlm_iadd__", None)
            self.namespace.pop("__rlm_add__", None)
            self.namespace.pop("__rlm_mul__", None)
            self.namespace.pop("__rlm_lshift__", None)
            self.namespace.pop("__rlm_pow__", None)
            self.namespace.pop("__rlm_tick__", None)
            self.namespace.pop("__builtins__", None)

        stdout, truncated = self._truncate_stdout(stdout_buf.getvalue())
        elapsed = time.monotonic() - started
        return ExecutionResult(
            ok=True,
            stdout=stdout,
            truncated=truncated,
            error=None,
            elapsed_s=elapsed,
            variables=self.user_variables(),
        )


__all__ = [
    "ALLOWED_AST_NODES",
    "ExecutionResult",
    "FORBIDDEN_ATTRS",
    "FORBIDDEN_MODULES",
    "FORBIDDEN_NAMES",
    "REPLSandbox",
    "SAFE_BUILTINS",
    "SAFE_MODULES",
    "SandboxSecurityError",
    "build_context_metadata",
    "format_metadata_header",
    "validate_ast_safety",
]
