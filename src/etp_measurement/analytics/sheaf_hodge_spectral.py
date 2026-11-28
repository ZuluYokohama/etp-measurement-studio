"""Sheaf resolvents, 1-Hodge decomposition, spectral clustering, Diffusion Maps, GNN, DEC, and strict finite JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def _reject_constant(token: str) -> Any:
    """Reject non-finite JSON numeric tokens (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}.")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a dict from JSON key-value pairs while rejecting duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key rejected: {key!r}.")
        result[key] = value
    return result


def _validate_strict_json_keys(obj: Any, path: str = "root") -> None:
    """Recursively validate that dict keys are strings and all float values are finite."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}.")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"Strict JSON requires str dict keys, got {type(key).__name__} at {path}.")
            _validate_strict_json_keys(val, f"{path}.{key}")
    elif isinstance(obj, (list, tuple)):
        for idx, val in enumerate(obj):
            _validate_strict_json_keys(val, f"{path}[{idx}]")


def to_strict_json_native(obj: Any, path: str = "root") -> Any:
    """Convert NumPy scalars/arrays and containers to strict finite native JSON types."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float at {path}: {val!r}.")
        return val
    if isinstance(obj, np.ndarray):
        return [to_strict_json_native(item, f"{path}[{idx}]") for idx, item in enumerate(obj.tolist())]
    if isinstance(obj, (list, tuple)):
        return [to_strict_json_native(item, f"{path}[{idx}]") for idx, item in enumerate(obj)]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, val in obj.items():
            if not isinstance(key, str):
                raise TypeError(f"Strict JSON requires str dict keys, got {type(key).__name__} at {path}.")
            out[key] = to_strict_json_native(val, f"{path}.{key}")
        return out
    raise TypeError(f"Unsupported type for strict JSON conversion at {path}: {type(obj).__name__}.")


def serialize_strict_json(payload: Any, *, indent: int | None = 2, sort_keys: bool = True) -> str:
    """Serialize payload to strict finite JSON rejecting NaN, Inf, and non-str keys."""
    native = to_strict_json_native(payload)
    _validate_strict_json_keys(native)
    return json.dumps(native, allow_nan=False, ensure_ascii=False, indent=indent, sort_keys=sort_keys)


def loads_strict_json(text: str) -> Any:
    """Parse JSON text while rejecting duplicate keys and non-finite constants."""
    if not isinstance(text, str):
        raise TypeError("loads_strict_json expects a str.")
    parsed = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    _validate_strict_json_keys(parsed)
    return parsed


def read_strict_json(path: str | Path) -> Any:
    """Read and strictly parse a UTF-8 JSON file."""
    file_path = Path(path)
    return loads_strict_json(file_path.read_text(encoding="utf-8"))


def _validate_numeric_array(raw: Any, name: str, *, ndim: int | tuple[int, ...]) -> np.ndarray:
    """Convert raw nested sequence/array to finite float64 ndarray rejecting bools and None."""
    if raw is None:
        raise ValueError(f"{name} cannot be None.")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or raw.dtype == object or not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
            arr_obj = raw.tolist()
            return _validate_numeric_array(arr_obj, name, ndim=ndim)
        arr = np.asarray(raw, dtype=np.float64)
    else:
        if _contains_bool_or_invalid(raw):
            raise ValueError(f"{name} must contain real numeric values without bool or None.")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} could not be parsed as a numeric array: {exc}") from exc

    allowed_ndims = (ndim,) if isinstance(ndim, int) else tuple(ndim)
    if arr.ndim not in allowed_ndims:
        expected_str = f"{allowed_ndims[0]}D" if len(allowed_ndims) == 1 else " or ".join(f"{d}D" for d in allowed_ndims)
        raise ValueError(f"{name} must be {expected_str}, got {arr.ndim}D with shape {arr.shape}.")
    if arr.size == 0 and 1 in allowed_ndims and arr.ndim == 1:
        raise ValueError(f"{name} cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries.")
    return arr


def _contains_bool_or_invalid(obj: Any) -> bool:
    """Return True if nested structure contains bool, None, or non-numeric entries."""
    if isinstance(obj, (bool, np.bool_)) or obj is None:
        return True
    if isinstance(obj, (int, float, np.number)):
        return False
    if isinstance(obj, (list, tuple, np.ndarray)):
        seq = obj.tolist() if isinstance(obj, np.ndarray) else obj
        return any(_contains_bool_or_invalid(item) for item in seq)
    return True


def _extract_graph_from_b0(
    b0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int] | None]]:
    """Build weighted/binary vertex adjacency matrices and per-edge endpoints from B0 (E, V)."""
    edge_count, vertex_count = b0.shape
    w_mat = np.zeros((vertex_count, vertex_count), dtype=np.float64)
    a_bin = np.zeros((vertex_count, vertex_count), dtype=np.float64)
    endpoints: list[tuple[int, int] | None] = []

    for edge_idx in range(edge_count):
        row = b0[edge_idx]
        nz = np.flatnonzero(np.abs(row) > 1e-15)
        if len(nz) >= 2:
            if len(nz) > 2:
                order = np.argsort(np.abs(row[nz]))[::-1]
                u = int(nz[order[0]])
                v = int(nz[order[1]])
            else:
                u, v = int(nz[0]), int(nz[1])
            if u != v:
                weight = float(0.5 * (abs(row[u]) + abs(row[v])))
                w_mat[u, v] += weight
                w_mat[v, u] += weight
                a_bin[u, v] = 1.0
                a_bin[v, u] = 1.0
                endpoints.append((u, v))
            else:
                endpoints.append(None)
        else:
            endpoints.append(None)

    return w_mat, a_bin, endpoints


def sheaf_tikhonov_resolvent(
    delta_0: np.ndarray | sp.spmatrix,
    node_signals: Any,
    gamma: float | None = None,
) -> dict[str, Any]:
    """Solve (I + gamma * L_sheaf) z = x via Jacobi-preconditioned CG and verify Dirichlet energy identity."""
    if sp.issparse(delta_0):
        delta_csr = delta_0.tocsr().astype(np.float64)
        if not np.all(np.isfinite(delta_csr.data)):
            raise ValueError("delta_0 contains non-finite values.")
    else:
        b0_arr = _validate_numeric_array(delta_0, "delta_0", ndim=2)
        delta_csr = sp.csr_matrix(b0_arr)

    _, vertex_count = delta_csr.shape
    x_arr = _validate_numeric_array(node_signals, "node_signals", ndim=1)
    if x_arr.shape[0] != vertex_count:
        raise ValueError(f"node_signals length {x_arr.shape[0]} != V={vertex_count}.")

    l_sheaf = (delta_csr.T @ delta_csr).tocsr()
    if l_sheaf.nnz > 0 and not np.all(np.isfinite(l_sheaf.data)):
        raise ValueError("Sheaf Laplacian overflowed to non-finite value in sheaf_tikhonov_resolvent.")
    if gamma is None:
        if vertex_count <= 512:
            evals = np.sort(np.linalg.eigvalsh(l_sheaf.toarray()))
            pos = evals[evals > 1e-8]
        elif l_sheaf.nnz == 0:
            pos = np.empty(0, dtype=np.float64)
        else:
            n_comp, _ = sp.csgraph.connected_components(l_sheaf, directed=False)
            k_eigs = min(max(2, vertex_count - 2), max(6, n_comp + 2))
            pos = np.empty(0, dtype=np.float64)
            try:
                evals, _ = spla.eigsh(l_sheaf, k=k_eigs, sigma=-1e-6, which="LM")
                evals = np.sort(evals)
                pos = evals[evals > 1e-8]
                if len(pos) == 0 and k_eigs < vertex_count - 2:
                    k_eigs2 = min(vertex_count - 2, max(k_eigs * 2, 32))
                    evals, _ = spla.eigsh(l_sheaf, k=k_eigs2, sigma=-1e-6, which="LM")
                    evals = np.sort(evals)
                    pos = evals[evals > 1e-8]
            except Exception:
                evals = np.sort(np.linalg.eigvalsh(l_sheaf.toarray()))
                pos = evals[evals > 1e-8]
            if len(pos) == 0 and n_comp < vertex_count:
                evals = np.sort(np.linalg.eigvalsh(l_sheaf.toarray()))
                pos = evals[evals > 1e-8]
        gamma_val = float(1.0 / pos[0]) if len(pos) > 0 else 1.0
    else:
        if isinstance(gamma, bool) or not math.isfinite(float(gamma)) or float(gamma) <= 0.0:
            raise ValueError(f"gamma must be finite and > 0, got {gamma!r}.")
        gamma_val = float(gamma)

    a_mat = sp.eye(vertex_count, format="csr") + gamma_val * l_sheaf
    diag = np.maximum(a_mat.diagonal(), 1e-15)
    m_pre = sp.diags(1.0 / diag)

    with np.errstate(over="ignore", invalid="ignore"):
        z_vec, info = spla.cg(a_mat, x_arr, M=m_pre, rtol=1e-12, atol=1e-14)
        if info != 0:
            if vertex_count <= 512:
                z_vec = np.linalg.solve(a_mat.toarray(), x_arr)
            else:
                z_vec, _ = spla.cg(a_mat, x_arr, M=m_pre, rtol=1e-8, maxiter=2000)
    if not np.all(np.isfinite(z_vec)):
        raise ValueError("Resolvent solution z overflowed to non-finite value in sheaf_tikhonov_resolvent.")

    coexact_fluct = x_arr - z_vec
    if not np.all(np.isfinite(coexact_fluct)):
        raise ValueError("Coexact node fluctuation overflowed to non-finite value in sheaf_tikhonov_resolvent.")

    with np.errstate(over="ignore", invalid="ignore"):
        lhs_energy = float(x_arr @ (l_sheaf @ x_arr))
        rhs_energy = float(np.sum((delta_csr @ x_arr) ** 2))
        proj_energy = float(z_vec @ (l_sheaf @ z_vec))
    if not (math.isfinite(lhs_energy) and math.isfinite(rhs_energy) and math.isfinite(proj_energy)):
        raise ValueError("Dirichlet energy overflowed to non-finite value in sheaf_tikhonov_resolvent.")
    energy_identity_err = abs(lhs_energy - rhs_energy) / max(1.0, abs(lhs_energy), abs(rhs_energy))
    dirichlet_drop_pct = 100.0 * (1.0 - proj_energy / lhs_energy) if lhs_energy > 1e-15 else 0.0
    if not (math.isfinite(energy_identity_err) and math.isfinite(dirichlet_drop_pct)):
        raise ValueError("Energy identity check overflowed to non-finite value in sheaf_tikhonov_resolvent.")

    return {
        "z": z_vec,
        "coexact_node_fluct": coexact_fluct,
        "gamma_star": gamma_val,
        "energy_identity_err": float(energy_identity_err),
        "init_dirichlet": lhs_energy,
        "proj_dirichlet": proj_energy,
        "dirichlet_drop_pct": float(max(0.0, dirichlet_drop_pct)),
    }


def hodge_1_decomposition(
    b0: Any,
    edge_flows: Any,
    b1: Any = None,
    *,
    w0: Any = None,
    w1: Any = None,
    w2: Any = None,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Compute weighted 3-way 1-Hodge decomposition enforcing d1 @ d0 == 0 chain complex gate."""
    b0_arr = _validate_numeric_array(b0, "incidence_b0", ndim=2)
    edge_count, vertex_count = b0_arr.shape
    if edge_count == 0 or vertex_count == 0:
        raise ValueError("incidence_b0 must have positive shape (E, V).")

    flows_arr = _validate_numeric_array(edge_flows, "edge_flows", ndim=1)
    if flows_arr.shape[0] != edge_count:
        raise ValueError(f"edge_flows length {flows_arr.shape[0]} != E={edge_count}.")

    if b1 is None:
        b1_arr = np.zeros((0, edge_count), dtype=np.float64)
    else:
        b1_arr = _validate_numeric_array(b1, "incidence_b1", ndim=2)
        if b1_arr.shape[1] != edge_count:
            raise ValueError(f"incidence_b1 second dim {b1_arr.shape[1]} != E={edge_count}.")
    face_count = b1_arr.shape[0]

    w0_arr = np.ones(vertex_count, dtype=np.float64) if w0 is None else _validate_numeric_array(w0, "w0", ndim=1)
    w1_arr = np.ones(edge_count, dtype=np.float64) if w1 is None else _validate_numeric_array(w1, "w1", ndim=1)
    w2_arr = np.ones(face_count, dtype=np.float64) if (w2 is None or face_count == 0) else _validate_numeric_array(w2, "w2", ndim=1)

    if w0_arr.shape[0] != vertex_count or np.any(w0_arr <= 0.0):
        raise ValueError("w0 must have length V with strictly positive entries.")
    if w1_arr.shape[0] != edge_count or np.any(w1_arr <= 0.0):
        raise ValueError("w1 must have length E with strictly positive entries.")
    if face_count > 0 and (w2_arr.shape[0] != face_count or np.any(w2_arr <= 0.0)):
        raise ValueError("w2 must have length F with strictly positive entries.")

    sqrt_w0 = np.sqrt(w0_arr)
    sqrt_w1 = np.sqrt(w1_arr)
    d0 = (sqrt_w1[:, None] * b0_arr) / sqrt_w0[None, :]
    w_tilde = sqrt_w1 * flows_arr

    if face_count > 0:
        sqrt_w2 = np.sqrt(w2_arr)
        d1 = (sqrt_w2[:, None] * b1_arr) / sqrt_w1[None, :]
        prod = d1 @ d0
        denom = max(1.0, float(np.linalg.norm(d1, "fro") * np.linalg.norm(d0, "fro")))
        chain_rel_err = float(np.linalg.norm(prod, "fro") / denom)
        if chain_rel_err > tol:
            raise ValueError(
                f"Topological chain complex violation: ||d1 @ d0||_F / max(1, ||d1||*||d0||) = {chain_rel_err:.3e} > {tol:.3e}."
            )
    else:
        d1 = np.zeros((0, edge_count), dtype=np.float64)
        chain_rel_err = 0.0

    # Rank-safe orthogonal projection onto im(d0) (supports multigraphs & rank-deficient incidence)
    if max(edge_count, vertex_count) <= 512:
        phi, _, _, _ = np.linalg.lstsq(d0, w_tilde, rcond=1e-12)
    else:
        phi = spla.lsqr(sp.csr_matrix(d0), w_tilde, atol=1e-12, btol=1e-12)[0]
    exact = d0 @ phi
    remainder = w_tilde - exact

    if face_count > 0:
        if max(edge_count, face_count) <= 512:
            psi, _, _, _ = np.linalg.lstsq(d1.T, remainder, rcond=1e-12)
        else:
            psi = spla.lsqr(sp.csr_matrix(d1.T), remainder, atol=1e-12, btol=1e-12)[0]
        coexact = d1.T @ psi
    else:
        coexact = np.zeros_like(w_tilde)

    harmonic = remainder - coexact

    e_ex = float(np.dot(exact, exact))
    e_co = float(np.dot(coexact, coexact))
    e_h1 = float(np.dot(harmonic, harmonic))
    e_total = float(np.dot(w_tilde, w_tilde))

    if e_total > 1e-30:
        h0_share = e_ex / e_total
        coexact_share = e_co / e_total
        h1_share = e_h1 / e_total
    else:
        h0_share = 0.0
        coexact_share = 0.0
        h1_share = 0.0

    scale = max(1.0, e_total)
    hodge_energy_err = abs(e_total - (e_ex + e_co + e_h1)) / scale
    orthogonality_err = max(
        abs(float(np.dot(exact, coexact))),
        abs(float(np.dot(exact, harmonic))),
        abs(float(np.dot(coexact, harmonic))),
    ) / scale

    return {
        "exact": exact,
        "coexact": coexact,
        "harmonic": harmonic,
        "h0_share": float(h0_share),
        "coexact_share": float(coexact_share),
        "h1_share": float(h1_share),
        "hodge_energy_err": float(hodge_energy_err),
        "orthogonality_err": float(orthogonality_err),
        "chain_rel_err": float(chain_rel_err),
    }


def ollivier_ricci_edge_curvatures(b0: Any) -> list[float]:
    """Compute discrete Ollivier-Ricci curvature proxy kappa_uv for each edge row of B0 (E, V)."""
    b0_arr = _validate_numeric_array(b0, "incidence_b0", ndim=2)
    _, a_bin, endpoints = _extract_graph_from_b0(b0_arr)
    deg = np.sum(a_bin, axis=1)
    shared_mat = a_bin @ a_bin

    curvatures: list[float] = []
    for pair in endpoints:
        if pair is None:
            curvatures.append(0.0)
            continue
        u, v = pair
        sh = float(shared_mat[u, v])
        du = float(max(deg[u], 1.0))
        dv = float(max(deg[v], 1.0))
        d_max = max(du, dv)
        d_min = min(du, dv)
        kappa = (sh / d_max) - 0.35 * max(0.0, 1.0 - (1.0 / du) - (1.0 / dv) - (sh / d_min))
        curvatures.append(float(kappa))
    return curvatures


def normalized_laplacian_and_ncut(weight_matrix: Any) -> dict[str, Any]:
    """Compute symmetric normalized Laplacian L_G = D^{-1/2}(D-W)D^{-1/2}, Fiedler vector, and Cheeger Ncut."""
    w_arr = _validate_numeric_array(weight_matrix, "weight_matrix", ndim=2)
    vertex_count = w_arr.shape[0]
    if vertex_count < 1 or w_arr.shape[1] != vertex_count:
        raise ValueError("weight_matrix must be non-empty square (V, V) with V >= 1.")
    if np.any(w_arr < 0.0):
        raise ValueError("weight_matrix entries must be non-negative.")
    with np.errstate(over="ignore", invalid="ignore"):
        w_sym = 0.5 * (w_arr + w_arr.T)
    if not np.all(np.isfinite(w_sym)):
        raise ValueError("Symmetrized weight_matrix overflowed to non-finite value in normalized_laplacian_and_ncut.")
    np.fill_diagonal(w_sym, 0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        deg = np.sum(w_sym, axis=1)
    if not np.all(np.isfinite(deg)):
        raise ValueError("Node degrees overflowed to non-finite value in normalized_laplacian_and_ncut.")
    inv_sqrt_d = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    l_unnorm = np.diag(deg) - w_sym
    with np.errstate(over="ignore", invalid="ignore"):
        l_norm = (l_unnorm * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
        l_norm = 0.5 * (l_norm + l_norm.T)
    if not np.all(np.isfinite(l_norm)):
        raise ValueError("Normalized Laplacian overflowed to non-finite value in normalized_laplacian_and_ncut.")

    evals, evecs = np.linalg.eigh(l_norm)
    if not (np.all(np.isfinite(evals)) and np.all(np.isfinite(evecs))):
        raise ValueError("Laplacian eigendecomposition produced non-finite values in normalized_laplacian_and_ncut.")
    if vertex_count < 2 or float(np.sum(deg)) <= 1e-15:
        return {
            "L_norm": l_norm,
            "fiedler_value": 0.0,
            "fiedler_vector": np.zeros(vertex_count, dtype=np.float64),
            "cheeger_ncut": 0.0,
        }

    fiedler_val = float(max(0.0, evals[1]))
    v2 = evecs[:, 1]
    phi_2 = inv_sqrt_d * v2
    if not np.all(np.isfinite(phi_2)):
        raise ValueError("Fiedler vector overflowed to non-finite value in normalized_laplacian_and_ncut.")
    max_idx = int(np.argmax(np.abs(phi_2)))
    if phi_2[max_idx] < 0.0:
        phi_2 = -phi_2

    order = np.argsort(phi_2)
    best_ncut = math.inf
    total_vol = float(np.sum(deg))
    if not math.isfinite(total_vol):
        raise ValueError("Total graph volume overflowed to non-finite value in normalized_laplacian_and_ncut.")
    for split in range(1, vertex_count):
        left_nodes = order[:split]
        right_nodes = order[split:]
        vol_s = float(np.sum(deg[left_nodes]))
        vol_sc = total_vol - vol_s
        if vol_s <= 1e-15 or vol_sc <= 1e-15:
            continue
        cut_val = float(np.sum(w_sym[np.ix_(left_nodes, right_nodes)]))
        if not (math.isfinite(cut_val) and math.isfinite(vol_s) and math.isfinite(vol_sc)):
            raise ValueError("Cut or volume statistics overflowed in normalized_laplacian_and_ncut.")
        ncut = cut_val * (1.0 / vol_s + 1.0 / vol_sc)
        if math.isfinite(ncut) and ncut < best_ncut:
            best_ncut = ncut

    if not math.isfinite(best_ncut):
        best_ncut = 0.0
    if not math.isfinite(fiedler_val):
        raise ValueError("Fiedler eigenvalue became non-finite in normalized_laplacian_and_ncut.")

    return {
        "L_norm": l_norm,
        "fiedler_value": fiedler_val,
        "fiedler_vector": phi_2,
        "cheeger_ncut": float(best_ncut),
    }


def diffusion_maps_embedding(
    weight_matrix: Any,
    t_diff: int = 2,
    n_components: int = 4,
) -> list[list[float]]:
    """Compute truncated Diffusion Maps embedding phi_t^(p) following Petersen Ch. 20.3."""
    if isinstance(t_diff, bool) or not isinstance(t_diff, int) or t_diff < 1:
        raise ValueError("t_diff must be a positive integer.")
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
        raise ValueError("n_components must be a positive integer.")

    w_arr = _validate_numeric_array(weight_matrix, "weight_matrix", ndim=2)
    vertex_count = w_arr.shape[0]
    if vertex_count < 1 or w_arr.shape[1] != vertex_count:
        raise ValueError("weight_matrix must be non-empty square (V, V) with V >= 1.")
    if np.any(w_arr < 0.0):
        raise ValueError("weight_matrix entries must be non-negative.")

    w_sym = 0.5 * (w_arr + w_arr.T)
    np.fill_diagonal(w_sym, 0.0)

    deg = np.sum(w_sym, axis=1)
    inv_sqrt_d = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    s_sym = (w_sym * inv_sqrt_d[:, None]) * inv_sqrt_d[None, :]
    s_sym = 0.5 * (s_sym + s_sym.T)

    evals, evecs = np.linalg.eigh(s_sym)
    idx_desc = np.argsort(evals)[::-1]
    evals = evals[idx_desc]
    evecs = evecs[:, idx_desc]

    coords = np.zeros((vertex_count, n_components), dtype=np.float64)
    usable = min(n_components, max(0, vertex_count - 1))
    for k in range(1, usable + 1):
        vec = evecs[:, k].copy()
        dom = int(np.argmax(np.abs(vec)))
        if vec[dom] < 0.0:
            vec = -vec
        lam_k = float(np.clip(evals[k], -1.0, 1.0))
        phi_k = inv_sqrt_d * vec
        coords[:, k - 1] = (lam_k ** t_diff) * phi_k

    return coords.tolist()


def sheaf_gnn_message_passing(
    b0: Any,
    node_features: Any,
    *,
    edge_flows: Any = None,
    hidden_dim: int = 8,
    num_layers: int = 2,
    gamma_gnn: float = 0.35,
    seed: int = 42,
) -> list[list[float]]:
    """Run a deterministic fixed-seed Padé(1,1) sheaf-neural GNN message-passing layer."""
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        raise ValueError("hidden_dim must be a positive integer.")
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("num_layers must be a positive integer.")
    if isinstance(gamma_gnn, bool) or not math.isfinite(float(gamma_gnn)) or not (0.0 < float(gamma_gnn) <= 0.5):
        raise ValueError("gamma_gnn must lie in (0, 0.5].")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a non-bool integer.")

    b0_arr = _validate_numeric_array(b0, "incidence_b0", ndim=2)
    edge_count, vertex_count = b0_arr.shape

    feat_arr = _validate_numeric_array(node_features, "node_features", ndim=(1, 2))
    if feat_arr.ndim == 2:
        if feat_arr.shape[0] != vertex_count:
            raise ValueError(f"node_features row count {feat_arr.shape[0]} != V={vertex_count}.")
        if feat_arr.shape[1] < 1:
            raise ValueError("node_features must have at least 1 feature column.")
        h_state = feat_arr
    else:
        node_vec = feat_arr
        if node_vec.shape[0] != vertex_count:
            raise ValueError(f"node_features length {node_vec.shape[0]} != V={vertex_count}.")
        w_mat, _, _ = _extract_graph_from_b0(b0_arr)
        deg = np.sum(w_mat, axis=1)
        deg_norm = deg / max(float(np.max(deg)), 1.0)
        if edge_flows is not None:
            flows_arr = _validate_numeric_array(edge_flows, "edge_flows", ndim=1)
            if flows_arr.shape[0] != edge_count:
                raise ValueError(f"edge_flows length {flows_arr.shape[0]} != E={edge_count}.")
            div = b0_arr.T @ flows_arr
            div_norm = div / max(float(np.max(np.abs(div))), 1.0)
        else:
            div_norm = np.zeros(vertex_count, dtype=np.float64)
        sig_norm = node_vec / max(float(np.max(np.abs(node_vec))), 1.0)
        h_state = np.column_stack([sig_norm, deg_norm, div_norm])

    w_mat, _, _ = _extract_graph_from_b0(b0_arr)
    spec = normalized_laplacian_and_ncut(w_mat)
    p_prop = np.eye(vertex_count, dtype=np.float64) - float(gamma_gnn) * spec["L_norm"]

    rng = np.random.default_rng(seed)
    for _ in range(num_layers):
        in_dim = h_state.shape[1]
        weight = rng.normal(0.0, 1.0 / math.sqrt(in_dim), size=(in_dim, hidden_dim))
        u_mat = p_prop @ (h_state @ weight)
        msq = u_mat * u_mat
        h_state = u_mat * ((3.0 + msq) / (1.0 + 3.0 * msq))

    return h_state.tolist()


def run_dec_1d_convergence(
    grid_sizes: tuple[int, ...] = (128, 256, 512),
) -> dict[str, Any]:
    """Verify O(h^2) 1D Discrete Exterior Calculus convergence on S^1 = [0, 2*pi)."""
    if len(grid_sizes) < 2:
        raise ValueError("grid_sizes must contain at least 2 distinct sizes.")
    parsed_sizes: list[int] = []
    for n in grid_sizes:
        if isinstance(n, bool) or not isinstance(n, int) or n < 4:
            raise ValueError(f"Each grid size must be an integer >= 4, got {n!r}.")
        parsed_sizes.append(n)
    if len(set(parsed_sizes)) < 2:
        raise ValueError("grid_sizes must contain at least 2 distinct grid sizes.")

    err_inf: list[float] = []
    err_l2: list[float] = []

    for n in parsed_sizes:
        h = 2.0 * math.pi / float(n)
        x = np.arange(n, dtype=np.float64) * h
        u = np.sin(2.0 * x) + 0.5 * np.cos(3.0 * x)
        f_exact = 4.0 * np.sin(2.0 * x) + 4.5 * np.cos(3.0 * x)

        rows = np.repeat(np.arange(n), 2)
        cols = np.column_stack([np.arange(n), (np.arange(n) + 1) % n]).ravel()
        vals = np.tile([-1.0, 1.0], n)
        b0 = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
        w1 = sp.diags(np.full(n, 1.0 / (h * h)))
        l_dec = (b0.T @ w1 @ b0).tocsr()

        residual = (l_dec @ u) - f_exact
        err_inf.append(float(np.max(np.abs(residual))))
        err_l2.append(float(math.sqrt(h) * np.linalg.norm(residual, ord=2)))

    log_n = np.log(np.asarray(parsed_sizes, dtype=np.float64))
    order_inf = float(-np.polyfit(log_n, np.log(np.maximum(err_inf, 1e-30)), 1)[0])
    order_l2 = float(-np.polyfit(log_n, np.log(np.maximum(err_l2, 1e-30)), 1)[0])
    passed = 1.7 <= order_inf <= 2.3 and 1.7 <= order_l2 <= 2.3

    return {
        "grid_sizes": parsed_sizes,
        "err_inf": err_inf,
        "err_l2": err_l2,
        "observed_order_inf": order_inf,
        "observed_order_l2": order_l2,
        "observed_order": order_inf,
        "passed": bool(passed),
    }


def analyze_network_sheaf_hodge(
    incidence_b0: Any,
    edge_flows: Any,
    node_signals: Any,
    incidence_b1: Any = None,
) -> dict[str, Any]:
    """Run unified sheaf resolvent, 1-Hodge split, Ollivier-Ricci, Ncut, Diffusion Maps, and GNN analysis."""
    b0_arr = _validate_numeric_array(incidence_b0, "incidence_b0", ndim=2)
    hodge = hodge_1_decomposition(b0_arr, edge_flows, b1=incidence_b1)
    resolvent = sheaf_tikhonov_resolvent(b0_arr, node_signals)

    w_mat, _, _ = _extract_graph_from_b0(b0_arr)
    ricci = ollivier_ricci_edge_curvatures(b0_arr)
    spec = normalized_laplacian_and_ncut(w_mat)
    diff_coords = diffusion_maps_embedding(w_mat, t_diff=2, n_components=4)
    gnn_emb = sheaf_gnn_message_passing(b0_arr, node_signals, edge_flows=edge_flows)

    energy_err = max(hodge["hodge_energy_err"], resolvent["energy_identity_err"])
    result = {
        "h0_share": hodge["h0_share"],
        "coexact_share": hodge["coexact_share"],
        "h1_share": hodge["h1_share"],
        "energy_identity_err": float(energy_err),
        "orthogonality_err": hodge["orthogonality_err"],
        "chain_rel_err": hodge["chain_rel_err"],
        "dirichlet_drop_pct": resolvent["dirichlet_drop_pct"],
        "ricci_curvatures": ricci,
        "fiedler_value": spec["fiedler_value"],
        "cheeger_ncut": spec["cheeger_ncut"],
        "diffusion_coords": diff_coords,
        "gnn_embedded": gnn_emb,
    }
    return to_strict_json_native(result)


__all__ = [
    "analyze_network_sheaf_hodge",
    "diffusion_maps_embedding",
    "hodge_1_decomposition",
    "loads_strict_json",
    "normalized_laplacian_and_ncut",
    "ollivier_ricci_edge_curvatures",
    "read_strict_json",
    "run_dec_1d_convergence",
    "serialize_strict_json",
    "sheaf_gnn_message_passing",
    "sheaf_tikhonov_resolvent",
    "to_strict_json_native",
]
