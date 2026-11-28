"""Pure-NumPy/SciPy persistent and zigzag topological data analysis over Takens VR and kNN-VR complexes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance

from etp_measurement.analytics.sheaf_hodge_spectral import (
    _contains_bool_or_invalid,
    to_strict_json_native,
)


def _insert_f2_pivot(pivots: dict[int, int], vec: int) -> bool:
    """Reduce bitset vec over F_2 against pivots; insert and return True iff linearly independent."""
    while vec:
        top = vec.bit_length() - 1
        piv = pivots.get(top)
        if piv is None:
            pivots[top] = vec
            return True
        vec ^= piv
    return False


def _validate_point_cloud(points: Any, idx: int) -> np.ndarray:
    """Validate a single 2D point cloud array of finite floats with >= 2 points."""
    if points is None:
        raise ValueError(f"point_clouds[{idx}] cannot be None.")
    if isinstance(points, np.ndarray):
        if points.dtype == np.bool_ or points.dtype == object:
            return _validate_point_cloud(points.tolist(), idx)
        arr = np.asarray(points, dtype=np.float64)
    else:
        if _contains_bool_or_invalid(points):
            raise ValueError(f"point_clouds[{idx}] contains bool, None, or non-numeric entries.")
        try:
            arr = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"point_clouds[{idx}] must be a 2D numeric array: {exc}") from exc

    if arr.ndim != 2:
        raise ValueError(f"point_clouds[{idx}] must be 2D, got {arr.ndim}D.")
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(f"point_clouds[{idx}] must have at least 2 points and >= 1 feature, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"point_clouds[{idx}] contains non-finite (NaN/Inf) coordinates.")
    return arr


def _expand_cliques(edges: list[tuple[int, int]], n_vertices: int, max_dim: int) -> dict[int, list[tuple[int, ...]]]:
    """Expand an undirected 1-skeleton into sorted cliques up to dimension max_dim."""
    simplices: dict[int, list[tuple[int, ...]]] = {p: [] for p in range(max_dim + 1)}
    simplices[0] = [(v,) for v in range(n_vertices)]
    sorted_edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    simplices[1] = sorted_edges
    if max_dim < 2 or not sorted_edges:
        return simplices

    adj_gt: list[set[int]] = [set() for _ in range(n_vertices)]
    for u, v in sorted_edges:
        adj_gt[u].add(v)

    def _recurse(prefix: tuple[int, ...], candidates: set[int]) -> None:
        """Recursively collect higher-dimensional cliques in lexicographic order."""
        dim = len(prefix) - 1
        if dim >= 2:
            simplices[dim].append(prefix)
        if dim >= max_dim or not candidates:
            return
        for nxt in sorted(candidates):
            _recurse((*prefix, nxt), candidates & adj_gt[nxt])

    for u, v in sorted_edges:
        _recurse((u, v), adj_gt[u] & adj_gt[v])

    for p in range(2, max_dim + 1):
        simplices[p].sort()
    return simplices


def build_knn_vr_complex(
    points: Any,
    k_nn: int,
    r_cutoff: float | None = None,
    *,
    max_dim: int = 4,
    vr_mode: str = "upper",
) -> dict[str, Any]:
    """Construct a symmetrized kNN or kNN-VR simplicial complex via clique expansion up to max_dim."""
    arr = _validate_point_cloud(points, 0)
    n_pts = arr.shape[0]
    if isinstance(k_nn, bool) or not isinstance(k_nn, int) or k_nn < 1 or k_nn >= n_pts:
        raise ValueError(f"k_nn must be an int in [1, N-1], got k_nn={k_nn!r} for N={n_pts}.")
    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim < 1:
        raise ValueError(f"max_dim must be an int >= 1, got {max_dim!r}.")
    if vr_mode not in {"upper", "exclude_short"}:
        raise ValueError(f"vr_mode must be 'upper' or 'exclude_short', got {vr_mode!r}.")

    r_val: float | None = None
    if r_cutoff is not None:
        if isinstance(r_cutoff, bool) or not isinstance(r_cutoff, (int, float)):
            raise ValueError(f"r_cutoff must be a real number or None, got {r_cutoff!r}.")
        r_val = float(r_cutoff)
        if not math.isfinite(r_val) or r_val <= 0.0:
            raise ValueError(f"r_cutoff must be finite and > 0.0, got {r_cutoff!r}.")

    dist = np.linalg.norm(arr[:, None, :] - arr[None, :, :], axis=-1)
    edge_set: set[tuple[int, int]] = set()
    for i in range(n_pts):
        row = dist[i].copy()
        row[i] = math.inf
        nbrs = np.argsort(row, kind="mergesort")[:k_nn]
        for j_raw in nbrs:
            j = int(j_raw)
            u, v = (i, j) if i < j else (j, i)
            if r_val is not None:
                d_uv = float(dist[u, v])
                if vr_mode == "upper" and d_uv > r_val:
                    continue
                if vr_mode == "exclude_short" and d_uv <= r_val:
                    continue
            edge_set.add((u, v))

    simplices = _expand_cliques(sorted(edge_set), n_pts, max_dim=max_dim)
    triu_dists = np.sort(dist[np.triu_indices(n_pts, k=1)])
    return {
        "n_vertices": n_pts,
        "edges": simplices[1],
        "simplices": simplices,
        "pairwise_triu": triu_dists,
    }


def _intersect_complexes(c_a: dict[str, Any], c_b: dict[str, Any], max_dim: int) -> dict[str, Any]:
    """Compute simplex-wise intersection K_a cap K_b."""
    n_v = min(int(c_a["n_vertices"]), int(c_b["n_vertices"]))
    simplices: dict[int, list[tuple[int, ...]]] = {0: [(v,) for v in range(n_v)]}
    for p in range(1, max_dim + 1):
        set_b = set(c_b["simplices"].get(p, ()))
        simplices[p] = sorted(s for s in c_a["simplices"].get(p, ()) if s in set_b and max(s) < n_v)
    return {"n_vertices": n_v, "edges": simplices[1], "simplices": simplices}


def _compute_h0_state(n_v: int, edges: list[tuple[int, int]]) -> dict[str, Any]:
    """Compute exact H_0 component representatives and vertex-to-component mapping."""
    parent = list(range(n_v))

    def _find(x: int) -> int:
        """Find Union-Find root with path compression."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv

    root_to_comp: dict[int, int] = {}
    reps: list[int] = []
    v_to_comp = [0] * n_v
    for v in range(n_v):
        rt = _find(v)
        comp = root_to_comp.get(rt)
        if comp is None:
            comp = len(reps)
            root_to_comp[rt] = comp
            reps.append(v)
        v_to_comp[v] = comp

    return {"dim": len(reps), "reps": reps, "v_to_comp": v_to_comp}


def _compute_hp_state(
    simplices: dict[int, list[tuple[int, ...]]],
    p: int,
) -> dict[str, Any]:
    """Compute exact F_2 homology basis and boundary/cycle pivot table for H_p (p >= 1)."""
    s_prev = simplices.get(p - 1, [])
    s_cur = simplices.get(p, [])
    s_next = simplices.get(p + 1, [])
    if not s_cur:
        return {"dim": 0, "gens": [], "idx_p": {}, "all_pivots": {}, "s_cur": s_cur}

    idx_prev = {s: i for i, s in enumerate(s_prev)}
    idx_p = {s: i for i, s in enumerate(s_cur)}

    d_pivots: dict[int, tuple[int, int]] = {}
    cycle_basis: list[int] = []
    for col_idx, simplex in enumerate(s_cur):
        bnd = 0
        for k in range(p + 1):
            face = simplex[:k] + simplex[k + 1 :]
            bnd ^= 1 << idx_prev[face]
        chain = 1 << col_idx
        vec = bnd
        while vec:
            top = vec.bit_length() - 1
            piv = d_pivots.get(top)
            if piv is None:
                d_pivots[top] = (vec, chain)
                break
            vec ^= piv[0]
            chain ^= piv[1]
        else:
            cycle_basis.append(chain)

    all_pivots: dict[int, tuple[int, int]] = {}
    for simplex in s_next:
        bnd = 0
        for k in range(p + 2):
            face = simplex[:k] + simplex[k + 1 :]
            bnd ^= 1 << idx_p[face]
        vec = bnd
        while vec:
            top = vec.bit_length() - 1
            piv = all_pivots.get(top)
            if piv is None:
                all_pivots[top] = (vec, 0)
                break
            vec ^= piv[0]

    gens: list[int] = []
    for cyc in cycle_basis:
        vec = cyc
        while vec:
            top = vec.bit_length() - 1
            piv = all_pivots.get(top)
            if piv is None:
                gen_idx = len(gens)
                gens.append(vec)
                all_pivots[top] = (vec, 1 << gen_idx)
                break
            vec ^= piv[0]

    return {
        "dim": len(gens),
        "gens": gens,
        "idx_p": idx_p,
        "all_pivots": all_pivots,
        "s_cur": s_cur,
    }


def _induced_map_hp(
    state_sub: dict[str, Any],
    state_sup: dict[str, Any],
    p: int,
) -> list[int]:
    """Compute F_2 matrix columns for H_p(subcomplex) -> H_p(supercomplex) induced by inclusion."""
    if state_sub["dim"] == 0 or state_sup["dim"] == 0:
        return [0] * state_sub["dim"]

    if p == 0:
        v_to_comp_sup = state_sup["v_to_comp"]
        return [1 << v_to_comp_sup[rep_v] for rep_v in state_sub["reps"]]

    s_sub = state_sub["s_cur"]
    idx_sup = state_sup["idx_p"]
    pivots_sup = state_sup["all_pivots"]
    cols: list[int] = []

    for gen_sub in state_sub["gens"]:
        c_sup = 0
        tmp = gen_sub
        while tmp:
            lsb = tmp & -tmp
            bit_idx = lsb.bit_length() - 1
            c_sup ^= 1 << idx_sup[s_sub[bit_idx]]
            tmp ^= lsb

        coord = 0
        vec = c_sup
        while vec:
            top = vec.bit_length() - 1
            piv = pivots_sup.get(top)
            if piv is None:
                raise RuntimeError("Included cycle failed to reduce in supercomplex H_p basis.")
            vec ^= piv[0]
            coord ^= piv[1]
        cols.append(coord)

    return cols


def _generalized_rank_f2(
    dims: list[int],
    maps: list[list[int]],
    i: int,
    j: int,
) -> int:
    """Compute exact generalized rank dim im(lim_[i,j] H_p -> colim_[i,j] H_p) over F_2."""
    if i == j:
        return dims[i]
    for t in range(i, j + 1):
        if dims[t] == 0:
            return 0

    offsets: list[int] = []
    acc = 0
    for t in range(i, j + 1):
        offsets.append(acc)
        acc += dims[t]
    total_dim = acc

    cols_lim = [0] * total_dim
    row_off = 0
    for t in range(i, j):
        o_cur = offsets[t - i]
        o_nxt = offsets[t + 1 - i]
        if t % 2 == 0:
            for r in range(dims[t]):
                cols_lim[o_cur + r] |= 1 << (row_off + r)
            for c, mask in enumerate(maps[t]):
                if mask:
                    cols_lim[o_nxt + c] |= mask << row_off
            row_off += dims[t]
        else:
            for c, mask in enumerate(maps[t]):
                if mask:
                    cols_lim[o_cur + c] |= mask << row_off
            for r in range(dims[t + 1]):
                cols_lim[o_nxt + r] |= 1 << (row_off + r)
            row_off += dims[t + 1]

    pivots_lim: dict[int, tuple[int, int]] = {}
    ker_lim: list[int] = []
    for col_idx, col_vec in enumerate(cols_lim):
        id_vec = 1 << col_idx
        vec = col_vec
        while vec:
            top = vec.bit_length() - 1
            piv = pivots_lim.get(top)
            if piv is None:
                pivots_lim[top] = (vec, id_vec)
                break
            vec ^= piv[0]
            id_vec ^= piv[1]
        else:
            ker_lim.append(id_vec)

    if not ker_lim:
        return 0

    pivots_colim: dict[int, int] = {}
    for t in range(i, j):
        o_cur = offsets[t - i]
        o_nxt = offsets[t + 1 - i]
        if t % 2 == 0:
            for c, mask in enumerate(maps[t]):
                rel = (1 << (o_nxt + c)) ^ (mask << o_cur)
                _insert_f2_pivot(pivots_colim, rel)
        else:
            for c, mask in enumerate(maps[t]):
                rel = (1 << (o_cur + c)) ^ (mask << o_nxt)
                _insert_f2_pivot(pivots_colim, rel)

    mask_i = (1 << dims[i]) - 1
    rank_im = 0
    for k_vec in ker_lim:
        slot_i = k_vec & mask_i
        if _insert_f2_pivot(pivots_colim, slot_i):
            rank_im += 1
    return rank_im


def _compute_zigzag_persistence(
    complexes: list[dict[str, Any]],
    p: int,
    max_dim: int,
) -> dict[str, Any]:
    """Compute exact zigzag persistence barcode and effective persistence image for degree p."""
    num_layers = len(complexes)
    steps: list[dict[str, Any]] = []
    for idx in range(num_layers):
        steps.append(complexes[idx])
        if idx + 1 < num_layers:
            steps.append(_intersect_complexes(complexes[idx], complexes[idx + 1], max_dim=max_dim))

    m_steps = len(steps)
    states = [
        _compute_h0_state(st["n_vertices"], st["edges"]) if p == 0 else _compute_hp_state(st["simplices"], p)
        for st in steps
    ]
    dims = [st["dim"] for st in states]
    betti_layers = [dims[2 * l_idx] for l_idx in range(num_layers)]

    maps: list[list[int]] = []
    for t in range(m_steps - 1):
        if t % 2 == 0:
            # Backward arrow X_t <- X_{t+1}
            maps.append(_induced_map_hp(states[t + 1], states[t], p))
        else:
            # Forward arrow X_t -> X_{t+1}
            maps.append(_induced_map_hp(states[t], states[t + 1], p))

    rk = [[0] * m_steps for _ in range(m_steps)]
    for i in range(m_steps):
        for j in range(i, m_steps):
            val = _generalized_rank_f2(dims, maps, i, j)
            rk[i][j] = val
            if val == 0:
                break

    pi_hat = [[0] * (num_layers + 1) for _ in range(num_layers)]
    barcode: list[tuple[int, int, int]] = []
    for b in range(m_steps):
        for d in range(b, m_steps):
            r_bd = rk[b][d]
            r_b1d = rk[b - 1][d] if b > 0 else 0
            r_bd1 = rk[b][d + 1] if d + 1 < m_steps else 0
            r_b1d1 = rk[b - 1][d + 1] if (b > 0 and d + 1 < m_steps) else 0
            mult = r_bd - r_b1d - r_bd1 + r_b1d1
            if mult > 0:
                barcode.append((b, d, mult))
                l_b = (b + (b % 2)) // 2
                l_d = num_layers if d == m_steps - 1 else (d // 2 + 1)
                pi_hat[l_b][l_d] += mult

    return {
        "betti_layers": betti_layers,
        "barcode": barcode,
        "pi_hat": pi_hat,
    }


def _compute_births_rel_freq(pi_hat: list[list[int]], num_layers: int, alpha: float) -> list[float]:
    """Compute Births Relative Frequency B_p(l) across layers with distance weight |l - l_j|^alpha."""
    raw = [0.0] * num_layers
    for l_idx in range(num_layers):
        acc = 0.0
        for l_j in range(num_layers + 1):
            count = pi_hat[l_idx][l_j]
            if count <= 0 or l_j == l_idx:
                continue
            acc += (abs(l_idx - l_j) ** alpha) * float(count)
        raw[l_idx] = acc
    total = sum(raw)
    if total <= 0.0:
        return [0.0] * num_layers
    return [val / total for val in raw]


def _compute_inter_layer_persistence(
    pi_hat: list[list[int]],
    betti_layers: list[int],
    num_layers: int,
    alpha: float,
) -> tuple[list[list[float]], list[float]]:
    """Compute Z_p(l1, l2) matrix and weighted layer persistence summary Z_bar_p(l)."""
    z_mat = [[0.0] * num_layers for _ in range(num_layers)]
    for l1 in range(num_layers):
        if betti_layers[l1] <= 0:
            continue
        for l2 in range(num_layers):
            if betti_layers[l2] <= 0:
                continue
            m1 = min(l1, l2)
            m2 = max(l1, l2)
            alive = 0
            for l_i in range(m1 + 1):
                for l_j in range(m2 + 1, num_layers + 1):
                    alive += pi_hat[l_i][l_j]
            z_mat[l1][l2] = float(alive) / float(betti_layers[l1])

    if num_layers < 2:
        return z_mat, [0.0] * num_layers

    z_bar: list[float] = []
    for l_idx in range(num_layers):
        w_sum = 0.0
        wz_sum = 0.0
        for l_i in range(num_layers):
            if l_i == l_idx:
                continue
            w = abs(l_idx - l_i) ** alpha
            w_sum += w
            wz_sum += w * z_mat[l_idx][l_i]
        z_bar.append(wz_sum / w_sum if w_sum > 0.0 else 0.0)
    return z_mat, z_bar


def degree_preserving_null_graph(
    edges: list[tuple[int, int]],
    n_vertices: int,
    *,
    seed: int = 42,
    swaps_per_edge: int = 4,
) -> list[tuple[int, int]]:
    """Generate a deterministic degree-preserving null graph via Maslov-Sneppen edge swaps."""
    if isinstance(n_vertices, bool) or not isinstance(n_vertices, int) or n_vertices < 2:
        raise ValueError("n_vertices must be an integer >= 2.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a non-bool integer.")
    if isinstance(swaps_per_edge, bool) or not isinstance(swaps_per_edge, int) or swaps_per_edge < 0:
        raise ValueError("swaps_per_edge must be a non-negative integer.")
    validated_edges: set[tuple[int, int]] = set()
    for idx, edge in enumerate(edges):
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise ValueError(f"edges[{idx}] must be a 2-tuple (u, v).")
        u_raw, v_raw = edge
        if (
            isinstance(u_raw, bool)
            or isinstance(v_raw, bool)
            or not isinstance(u_raw, (int, np.integer))
            or not isinstance(v_raw, (int, np.integer))
        ):
            raise ValueError(f"edges[{idx}] endpoints must be non-bool integers.")
        u, v = int(u_raw), int(v_raw)
        if not (0 <= u < n_vertices) or not (0 <= v < n_vertices):
            raise ValueError(
                f"edges[{idx}]=({u}, {v}) contains vertex index out of bounds [0, {n_vertices - 1}]."
            )
        if u != v:
            validated_edges.add((min(u, v), max(u, v)))
    clean_edges = sorted(validated_edges)
    num_edges = len(clean_edges)
    if num_edges < 2 or n_vertices < 4:
        return clean_edges

    edge_list = list(clean_edges)
    edge_set = set(clean_edges)
    rng = np.random.default_rng(seed)
    n_attempts = max(1, swaps_per_edge * num_edges)

    for _ in range(n_attempts):
        idx1 = int(rng.integers(0, num_edges))
        idx2 = int(rng.integers(0, num_edges))
        if idx1 == idx2:
            continue
        u, v = edge_list[idx1]
        x, y = edge_list[idx2]
        if u == x or u == y or v == x or v == y:
            continue
        if int(rng.integers(0, 2)) == 0:
            e1 = (u, y) if u < y else (y, u)
            e2 = (x, v) if x < v else (v, x)
        else:
            e1 = (u, x) if u < x else (x, u)
            e2 = (v, y) if v < y else (y, v)
        if e1 == e2 or e1 in edge_set or e2 in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add(e1)
        edge_set.add(e2)
        edge_list[idx1] = e1
        edge_list[idx2] = e2

    return sorted(edge_set)


def compute_takens_vr_betti(values: Any, tau: int = 1, m: int = 3) -> dict[str, Any]:
    """op_18: Compute Takens delay-embedding VR Betti barcode (beta_0, beta_1) and W_1 drift."""
    if isinstance(tau, bool) or not isinstance(tau, int) or tau < 1:
        raise ValueError("tau must be an int >= 1.")
    if isinstance(m, bool) or not isinstance(m, int) or m < 1:
        raise ValueError("m must be an int >= 1.")
    if _contains_bool_or_invalid(values):
        raise ValueError("values must contain finite real numbers without bool or None.")
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) < 4 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1D sequence with length >= 4.")

    n_emb = len(x) - (m - 1) * tau
    if n_emb < 4:
        raise ValueError("Takens embedding length N - (m - 1)*tau must be >= 4.")

    emb = np.column_stack([x[i * tau : i * tau + n_emb] for i in range(m)])
    dist = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
    triu = dist[np.triu_indices(n_emb, k=1)]
    quantiles = [0.03, 0.06, 0.10, 0.15, 0.22, 0.30]
    radii = np.quantile(triu, quantiles)

    barcode: list[dict[str, Any]] = []
    for q_val, r_eps in zip(quantiles, radii, strict=True):
        a_e = ((dist <= r_eps) & (dist > 0.0)).astype(np.int32)
        u_arr, v_arr = np.where(np.triu(a_e, 1) > 0)
        edges = [(int(u), int(v)) for u, v in zip(u_arr, v_arr, strict=True)]
        simplices = _expand_cliques(edges, n_emb, max_dim=2)
        h0 = _compute_h0_state(n_emb, edges)
        h1 = _compute_hp_state(simplices, p=1)
        barcode.append(
            {
                "quantile": float(q_val),
                "eps": float(r_eps),
                "beta_0_components": int(h0["dim"]),
                "beta_1_loops": int(h1["dim"]),
                "triangles_2cells": int(len(simplices[2])),
            }
        )

    half = n_emb // 2
    if half >= 2:
        d_first = dist[:half, :half][np.triu_indices(half, k=1)]
        d_second = dist[half : 2 * half, half : 2 * half][np.triu_indices(half, k=1)]
        w1_drift = float(wasserstein_distance(d_first, d_second))
    else:
        w1_drift = 0.0

    return to_strict_json_native(
        {
            "filtration_betti_barcode": barcode,
            "w1_drift": w1_drift,
            "peak_persistent_beta1_loops": max(b["beta_1_loops"] for b in barcode),
        }
    )


def analyze_tda_zigzag(
    point_clouds: Any,
    k_nn: int = 5,
    r_cutoff: float | None = None,
    *,
    max_dim: int = 4,
    vr_mode: str = "upper",
    seed: int = 42,
) -> dict[str, Any]:
    """Analyze a sequence of point clouds via kNN/kNN-VR zigzag persistence, B_p, Z_p, Alg 2 pruning, and null control."""
    if point_clouds is None or isinstance(point_clouds, (str, bytes)):
        raise ValueError("point_clouds must be a non-empty sequence of 2D point clouds.")
    clouds_raw = list(point_clouds)
    if len(clouds_raw) == 0:
        raise ValueError("point_clouds cannot be empty.")

    if isinstance(k_nn, bool) or not isinstance(k_nn, int) or k_nn < 1:
        raise ValueError(f"k_nn must be an integer >= 1, got {k_nn!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a non-boolean integer, got {seed!r}.")

    clouds = [_validate_point_cloud(c, idx) for idx, c in enumerate(clouds_raw)]
    for idx, arr in enumerate(clouds):
        if arr.shape[0] <= k_nn:
            raise ValueError(f"point_clouds[{idx}] has {arr.shape[0]} points, which must be > k_nn={k_nn}.")

    complexes = [
        build_knn_vr_complex(arr, k_nn=k_nn, r_cutoff=r_cutoff, max_dim=max_dim, vr_mode=vr_mode)
        for arr in clouds
    ]
    num_layers = len(complexes)

    zz0 = _compute_zigzag_persistence(complexes, p=0, max_dim=max_dim)
    zz1 = _compute_zigzag_persistence(complexes, p=1, max_dim=max_dim)

    b1_neg = _compute_births_rel_freq(zz1["pi_hat"], num_layers, alpha=-1.0)
    b1_pos = _compute_births_rel_freq(zz1["pi_hat"], num_layers, alpha=2.0)

    z1_mat_neg, z1_bar_neg = _compute_inter_layer_persistence(zz1["pi_hat"], zz1["betti_layers"], num_layers, alpha=-1.0)
    _, z1_bar_pos = _compute_inter_layer_persistence(zz1["pi_hat"], zz1["betti_layers"], num_layers, alpha=2.0)

    max_z = max(z1_bar_neg) if z1_bar_neg else 0.0
    pruned_layers = [l_idx for l_idx, val in enumerate(z1_bar_neg) if max_z > 0.0 and val > 0.90 * max_z]

    if num_layers >= 2:
        null_complexes = []
        for l_idx, comp in enumerate(complexes):
            null_edges = degree_preserving_null_graph(comp["edges"], comp["n_vertices"], seed=seed + l_idx)
            null_simplices = _expand_cliques(null_edges, comp["n_vertices"], max_dim=max_dim)
            null_complexes.append(
                {
                    "n_vertices": comp["n_vertices"],
                    "edges": null_simplices[1],
                    "simplices": null_simplices,
                }
            )
        zz1_null = _compute_zigzag_persistence(null_complexes, p=1, max_dim=max_dim)
        _, z1_bar_null = _compute_inter_layer_persistence(
            zz1_null["pi_hat"],
            zz1_null["betti_layers"],
            num_layers,
            alpha=-1.0,
        )
        null_control_delta = float(np.mean(z1_bar_neg) - np.mean(z1_bar_null))
    else:
        null_control_delta = 0.0

    if num_layers >= 2:
        w1_steps = [
            float(wasserstein_distance(complexes[l_idx]["pairwise_triu"], complexes[l_idx + 1]["pairwise_triu"]))
            for l_idx in range(num_layers - 1)
        ]
        w1_drift = float(np.mean(w1_steps))
    else:
        w1_drift = 0.0

    payload = {
        "betti_0": zz0["betti_layers"],
        "betti_1": zz1["betti_layers"],
        "w1_drift": w1_drift,
        "births_rel_freq": {
            "alpha_neg": b1_neg,
            "alpha_pos": b1_pos,
        },
        "inter_layer_persistence": {
            "z_bar_1_neg": z1_bar_neg,
            "z_bar_1_pos": z1_bar_pos,
            "z_matrix_1": z1_mat_neg,
        },
        "effective_persistence_image_1": zz1["pi_hat"],
        "pruned_layers": pruned_layers,
        "null_control_delta": null_control_delta,
    }
    return to_strict_json_native(payload)


__all__ = [
    "analyze_tda_zigzag",
    "build_knn_vr_complex",
    "compute_takens_vr_betti",
    "degree_preserving_null_graph",
]
