"""Universal kernel time-series operators (op_01..op_08, op_17) and telemetry analysis entry point."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import ks_2samp, spearmanr

from etp_measurement.analytics.dimensional import MAX_TICK_ABS, PLANCK_TIME_S, get_unit
from etp_measurement.analytics.sheaf_hodge_spectral import (
    sheaf_tikhonov_resolvent,
    to_strict_json_native,
)


def _validate_1d_series(raw: Any, name: str) -> np.ndarray:
    """Validate and convert a 1D numeric sequence/array to float64, rejecting bools and non-finite values."""
    if raw is None:
        raise ValueError(f"{name} cannot be None.")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or raw.dtype == object:
            return _validate_1d_series(raw.tolist(), name)
        arr = np.asarray(raw, dtype=np.float64)
    else:
        if not isinstance(raw, (list, tuple)) and not hasattr(raw, "__iter__"):
            raise ValueError(f"{name} must be a 1D iterable of real numbers.")
        items = list(raw)
        for idx, item in enumerate(items):
            if isinstance(item, (bool, np.bool_)) or item is None or not isinstance(item, (int, float, np.number)):
                raise ValueError(f"{name}[{idx}] must be a real number, got {item!r}.")
        arr = np.asarray(items, dtype=np.float64)

    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {arr.ndim}D.")
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite (NaN/Inf) entries.")
    return arr


def ingest_and_clock_sync(
    timestamps: Any,
    values: Any,
    unit_symbol: str = "BBL",
    *,
    offset_s: float = 0.0,
    rate: float = 1.0,
) -> dict[str, Any]:
    """op_01: Validate telemetry stream, apply affine clock sync, enforce Planck floor, and lock arrays read-only."""
    t_arr = _validate_1d_series(timestamps, "timestamps")
    val_arr = _validate_1d_series(values, "values")
    if len(t_arr) != len(val_arr):
        raise ValueError(f"timestamps length ({len(t_arr)}) != values length ({len(val_arr)}).")
    if len(t_arr) < 4:
        raise ValueError(f"Telemetry series requires at least 4 samples, got {len(t_arr)}.")

    if isinstance(offset_s, (bool, np.bool_)) or not isinstance(offset_s, (int, float, np.integer, np.floating)):
        raise ValueError(f"offset_s must be finite non-bool real number, got {offset_s!r}.")
    offset_val = float(offset_s)
    if not math.isfinite(offset_val):
        raise ValueError(f"offset_s must be finite non-bool, got {offset_s!r}.")
    if isinstance(rate, (bool, np.bool_)) or not isinstance(rate, (int, float, np.integer, np.floating)):
        raise ValueError(f"rate must be finite non-bool real number > 0, got {rate!r}.")
    rate_val = float(rate)
    if not math.isfinite(rate_val) or rate_val <= 0.0:
        raise ValueError(f"rate must be finite > 0, got {rate!r}.")

    unit = get_unit(unit_symbol)
    t_sync = offset_val + rate_val * t_arr
    dt = np.diff(t_sync)
    min_dt = float(np.min(dt))
    if not np.all(np.isfinite(dt)) or min_dt <= PLANCK_TIME_S:
        raise ValueError(
            f"Timestamps must be strictly increasing with min_dt > PLANCK_TIME_S ({PLANCK_TIME_S:.3e}s), got min_dt={min_dt:.3e}s."
        )

    x_out = val_arr.copy()
    t_sync.setflags(write=False)
    x_out.setflags(write=False)
    return {
        "t": t_sync,
        "x": x_out,
        "unit": unit,
        "min_dt": min_dt,
    }


def solve_endogenous_scales(t: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """op_02: Solve tau*, m*, MAD noise sigma_hat, SNR, W*, flat_tol*, and tick_s* from signal geometry."""
    n = len(x)
    max_abs = float(np.max(np.abs(x)))
    scale = max_abs if max_abs > 0.0 else 1.0
    x_unit = x / scale
    x_mean_unit = float(np.mean(x_unit))
    xc_unit = x_unit - x_mean_unit
    v0_unit = float(np.dot(xc_unit, xc_unit))
    if not (math.isfinite(x_mean_unit) and math.isfinite(v0_unit)):
        raise ValueError("Signal scale statistics overflowed to non-finite value.")

    tau_star = 1
    max_lag = min(32, max(2, n // 4))
    for lag in range(1, max_lag):
        if n - 2 * lag < 3:
            break
        if float(np.dot(xc_unit[:-lag], xc_unit[lag:])) <= v0_unit / math.e:
            tau_star = lag
            break

    m_star = 2
    fnn_final = 0.0
    min_emb = 20 if n >= 32 else 6
    emb_scale = scale if scale > 1e100 else 1.0
    x_emb = x / emb_scale
    for m in range(2, 7):
        n_m = n - m * tau_star
        if n_m < min_emb:
            break
        emb = np.column_stack([x_emb[i * tau_star : i * tau_star + n_m] for i in range(m)])
        dist = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
        np.fill_diagonal(dist, np.inf)
        nn = np.argmin(dist, axis=1)
        d_base = dist[np.arange(n_m), nn]
        d_next = np.abs(x_emb[m * tau_star : m * tau_star + n_m] - x_emb[nn + m * tau_star])
        fnn_rate = float(np.mean((d_next / np.maximum(d_base, 1e-12)) > 10.0))
        m_star = m
        fnn_final = fnn_rate
        if fnn_rate <= 0.05:
            break

    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    if not np.all(np.isfinite(d2)):
        raise ValueError("Second-difference d2 overflowed to non-finite value.")
    sigma_hat = float(1.4826 * np.median(np.abs(d2)) / math.sqrt(6.0))
    std_x = float(np.std(xc_unit) * scale)
    if not (math.isfinite(sigma_hat) and math.isfinite(std_x)):
        raise ValueError("Signal dispersion statistics overflowed to non-finite value.")
    snr = float(std_x / max(sigma_hat, 1e-12))
    if not math.isfinite(snr):
        raise ValueError("Signal-to-noise ratio overflowed to non-finite value.")
    lo_w = min(8, max(2, n // 2))
    hi_w = max(lo_w, n // 2)
    w_star = int(np.clip(round(12.0 * math.sqrt(max(snr, 0.0))), lo_w, hi_w))
    flat_tol_star = float(0.15 * sigma_hat)
    tick_s_star = float(np.median(np.diff(t)) / 1000.0)
    if not (math.isfinite(flat_tol_star) and math.isfinite(tick_s_star)):
        raise ValueError("Endogenous tolerance or tick scale overflowed to non-finite value.")

    return {
        "tau_star": int(tau_star),
        "m_star": int(m_star),
        "fnn_residual": float(fnn_final),
        "sigma_mad": float(sigma_hat),
        "snr": float(snr),
        "W_star": int(w_star),
        "flat_tol_star": float(flat_tol_star),
        "tick_s_star": float(tick_s_star),
    }


def selected_index_pullback(t: np.ndarray, x: np.ndarray, flat_tol: float) -> dict[str, Any]:
    """op_03: Excise fold singularities and extract strictly monotone carrier branch sheets."""
    ds = np.diff(x)
    classes = np.where(np.abs(ds) <= flat_tol, 0, np.where(ds > flat_tol, 1, -1))

    spans: list[dict[str, Any]] = []
    i0 = 0
    for i in range(1, len(classes) + 1):
        if i == len(classes) or classes[i] != classes[i0]:
            knd = int(classes[i0])
            if knd != 0 and (i - i0) >= 2:
                s_seg = x[i0 : i + 1]
                t_seg = t[i0 : i + 1]
                if knd < 0:
                    s_seg = s_seg[::-1]
                    t_seg = t_seg[::-1]
                spans.append(
                    {
                        "branch_id": len(spans),
                        "direction": knd,
                        "i0": i0,
                        "i1": i,
                        "s_min": float(s_seg[0]),
                        "s_max": float(s_seg[-1]),
                        "dt_span": float(abs(t_seg[-1] - t_seg[0])),
                        "strictly_monotone": bool(np.all(np.diff(s_seg) > 0.0)),
                    }
                )
            i0 = i

    return {
        "num_carrier_sheets": len(spans),
        "excised_fold_singularities": int(np.sum(classes == 0)),
        "all_monotone": all(sp_item["strictly_monotone"] for sp_item in spans),
        "sample_branches": spans[:4],
    }


def quantize_crossing_events(t: np.ndarray, x: np.ndarray, tick_s: float) -> dict[str, Any]:
    """op_04: Quantize median-level crossings to integer ticks bounded by MAX_TICK_ABS and deduplicate interval pairs."""
    if isinstance(tick_s, (bool, np.bool_)) or not isinstance(tick_s, (int, float, np.integer, np.floating)):
        raise ValueError(f"tick_s must be a positive finite real number, got {tick_s!r}.")
    tick_val = float(tick_s)
    if tick_val <= 0.0 or not math.isfinite(tick_val):
        raise ValueError(f"tick_s must be positive and finite, got {tick_s!r}.")

    t_arr = _validate_1d_series(t, "t")
    x_arr = _validate_1d_series(x, "x")
    if len(t_arr) != len(x_arr):
        raise ValueError(f"t length ({len(t_arr)}) != x length ({len(x_arr)}).")
    if len(x_arr) < 2:
        raise ValueError(f"quantize_crossing_events requires at least 2 samples, got {len(x_arr)}.")

    max_abs = float(np.max(np.abs(x_arr)))
    scale = max_abs if max_abs > 0.0 else 1.0
    x_u = x_arr / scale
    lvl_u = float(np.median(x_u))
    cross_idx = np.where(np.sign(x_u[:-1] - lvl_u) * np.sign(x_u[1:] - lvl_u) < 0.0)[0]
    if len(cross_idx) == 0:
        return {
            "num_crossing_events": 0,
            "window_ticks": 0,
            "deduplicated_symmetric_pairs": 0,
            "overflow_safe": True,
            "monotone_ticks": True,
        }

    denom = x_u[cross_idx + 1] - x_u[cross_idx]
    denom = np.where(np.abs(denom) < 1e-15, 1e-15, denom)
    alpha = np.clip((lvl_u - x_u[cross_idx]) / denom, 0.0, 1.0)
    t_events = t_arr[cross_idx] + alpha * (t_arr[cross_idx + 1] - t_arr[cross_idx])
    if not np.all(np.isfinite(t_events)):
        raise ValueError("Crossing event timestamps overflowed to non-finite value.")

    with np.errstate(over="ignore", invalid="ignore"):
        raw_ticks = np.rint(t_events / tick_val)
    if not np.all(np.isfinite(raw_ticks)):
        raise ValueError("Quantized event ticks overflowed to non-finite value.")
    if float(np.max(np.abs(raw_ticks))) > float(MAX_TICK_ABS):
        raise ValueError("Quantized event ticks exceed MAX_TICK_ABS (2^62).")

    q_ticks = raw_ticks.astype(np.int64)
    monotone_ticks = bool(np.all(np.diff(q_ticks) >= 0))
    isi_median = float(np.median(np.diff(q_ticks))) if len(q_ticks) > 1 else 100.0
    w_ticks = int(round(2.5 * max(isi_median, 1.0)))

    left_idx = np.searchsorted(q_ticks, q_ticks - w_ticks, side="left")
    right_idx = np.searchsorted(q_ticks, q_ticks + w_ticks, side="right")
    dedup_pairs = sum(max(0, int(right_idx[i]) - max(i + 1, int(left_idx[i]))) for i in range(len(q_ticks)))

    return {
        "num_crossing_events": int(len(q_ticks)),
        "window_ticks": w_ticks,
        "deduplicated_symmetric_pairs": int(dedup_pairs),
        "overflow_safe": True,
        "monotone_ticks": monotone_ticks,
    }


def recurrence_and_visibility_graphs(
    x: np.ndarray,
    tau_star: int,
    m_star: int,
) -> dict[str, Any]:
    """op_05: Build percolation Recurrence Network (lambda_2 > 0) and directed HVG KS irreversibility test."""
    n = len(x)
    m_use = m_star
    tau_use = tau_star
    while n - (m_use - 1) * tau_use < 3 and m_use > 2:
        m_use -= 1
    while n - (m_use - 1) * tau_use < 3 and tau_use > 1:
        tau_use -= 1

    n_emb = n - (m_use - 1) * tau_use
    max_abs = float(np.max(np.abs(x)))
    rn_scale = max_abs if max_abs > 1e100 else 1.0
    x_rn = x / rn_scale
    emb = np.column_stack([x_rn[i * tau_use : i * tau_use + n_emb] for i in range(m_use)])
    dist = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
    if not np.all(np.isfinite(dist)):
        raise ValueError("Recurrence distance matrix overflowed to non-finite value.")
    triu = dist[np.triu_indices(n_emb, k=1)]

    lo, hi = 0.02, 0.35
    for candidate_hi in (0.35, 0.55, 0.80, 1.0):
        eps_hi = float(np.quantile(triu, candidate_hi))
        a_hi = sp.csr_matrix(((dist <= eps_hi) & (dist > 0.0)).astype(np.float64))
        n_comp, _ = sp.csgraph.connected_components(a_hi, directed=False)
        hi = candidate_hi
        if n_comp == 1:
            break

    for _ in range(10):
        mid = 0.5 * (lo + hi)
        eps_c = float(np.quantile(triu, mid))
        a_c = sp.csr_matrix(((dist <= eps_c) & (dist > 0.0)).astype(np.float64))
        n_comp, _ = sp.csgraph.connected_components(a_c, directed=False)
        if n_comp == 1:
            hi = mid
        else:
            lo = mid

    eps_star = float(np.quantile(triu, hi)) * rn_scale
    if not math.isfinite(eps_star):
        raise ValueError("Percolation radius eps_star overflowed to non-finite value.")
    a_rn = ((dist <= float(np.quantile(triu, hi))) & (dist > 0.0)).astype(np.float64)
    deg = np.sum(a_rn, axis=1)
    l_rn = np.diag(deg) - a_rn

    if n_emb <= 512:
        evals = np.sort(np.linalg.eigvalsh(l_rn))
        lam2_rn = float(max(0.0, evals[1])) if len(evals) > 1 else 0.0
    else:
        l_rn_sparse = sp.csr_matrix(l_rn)
        try:
            evals, _ = spla.eigsh(l_rn_sparse, k=2, sigma=-1e-6, which="LM")
            evals = np.sort(evals)
            lam2_rn = float(max(0.0, evals[1])) if len(evals) > 1 else 0.0
        except Exception:
            n_comp_final, _ = sp.csgraph.connected_components(sp.csr_matrix(a_rn), directed=False)
            if n_comp_final > 1:
                lam2_rn = 0.0
            else:
                evals_dense = np.sort(np.linalg.eigvalsh(l_rn))
                lam2_rn = float(max(0.0, evals_dense[1])) if len(evals_dense) > 1 else 0.0

    a2 = a_rn @ a_rn
    transitivity = float(np.sum(a2 * a_rn) / max(float(np.sum(deg * (deg - 1.0))), 1e-12))

    k_ret = np.zeros(n, dtype=np.float64)
    k_adv = np.zeros(n, dtype=np.float64)
    for i in range(n - 1):
        mx = -math.inf
        for j in range(i + 1, n):
            if x[j] > mx and x[i] > mx:
                k_adv[i] += 1.0
                k_ret[j] += 1.0
            if x[j] > mx:
                mx = float(x[j])
            if mx >= x[i]:
                break

    has_ties = len(np.unique(np.concatenate([k_ret, k_adv]))) < (len(k_ret) + len(k_adv))
    ks_res = ks_2samp(k_ret, k_adv, method="asymp" if has_ties else "auto")
    ks_stat = float(ks_res.statistic)
    ks_pval = float(np.clip(ks_res.pvalue, 0.0, 1.0))

    return {
        "percolation_epsilon_star": eps_star,
        "rn_fiedler_lambda2": lam2_rn,
        "rn_transitivity": transitivity,
        "hvg_ks_stat": ks_stat,
        "hvg_ks_p": ks_pval,
        "A_rn_sparse": sp.csr_matrix(a_rn),
    }


def _build_3channel_state(x: np.ndarray) -> np.ndarray:
    """Build deterministic 3-channel standardized trajectory from a non-constant 1D series."""
    max_abs = float(np.max(np.abs(x)))
    scale = max_abs if max_abs > 1e100 else 1.0
    x_s = x / scale
    mean_x = float(np.mean(x_s))
    raw_std = float(np.std(x_s - mean_x))
    if not (math.isfinite(mean_x) and math.isfinite(raw_std)):
        raise ValueError("Telemetry values overflowed during 3-channel standardization.")
    std_x = max(raw_std, 1e-12)
    x_glob = (x_s - mean_x) / std_x

    g1 = np.gradient(x_glob)
    if float(np.std(g1)) <= 1e-12:
        g1 = np.roll(x_glob, 1)
    g1_z = (g1 - float(np.mean(g1))) / max(float(np.std(g1)), 1e-12)

    g2 = np.gradient(g1_z)
    if float(np.std(g2)) <= 1e-12:
        g2 = np.roll(x_glob, 2)
    g2_z = (g2 - float(np.mean(g2))) / max(float(np.std(g2)), 1e-12)

    return np.column_stack([x_glob, g1_z, g2_z])


def _telemetry_sheaf_resolvent(multi_x: np.ndarray) -> dict[str, Any]:
    """op_06 integration: Run CSR coboundary and Jacobi-CG Tikhonov sheaf resolvent across telemetry channels."""
    n_steps, m_streams = multi_x.shape
    edges = [(u, v) for u in range(m_streams) for v in range(u + 1, m_streams)]
    e_cnt = len(edges)
    rows = np.repeat(np.arange(e_cnt), 2)
    cols = np.array(edges, dtype=np.int64).ravel()
    vals = np.tile([-1.0, 1.0], e_cnt)
    delta = sp.csr_matrix((vals, (rows, cols)), shape=(e_cnt, m_streams))
    l_sheaf = (delta.T @ delta).tocsr()

    evals = np.linalg.eigvalsh(l_sheaf.toarray())
    pos = evals[evals > 1e-8]
    gamma_star = float(1.0 / pos[0]) if len(pos) > 0 else 1.0

    h0_global = np.zeros((n_steps, m_streams), dtype=np.float64)
    h1_frust = np.zeros(n_steps, dtype=np.float64)
    max_energy_err = 0.0

    for t in range(n_steps):
        res = sheaf_tikhonov_resolvent(delta, multi_x[t], gamma=gamma_star)
        z_t = res["z"]
        h0_global[t] = z_t
        max_energy_err = max(max_energy_err, res["energy_identity_err"])
        b_cycle = np.array([0.25 * (multi_x[t, u] * multi_x[t, v]) for (u, v) in edges], dtype=np.float64)
        rem = (delta @ z_t) - b_cycle
        h1_frust[t] = float(np.dot(rem, rem))

    return {
        "L_sheaf": l_sheaf,
        "gamma_star": gamma_star,
        "h0_global": h0_global,
        "h1_frustration_series": h1_frust,
        "energy_identity_err": max_energy_err,
    }


def linegraph_and_prefix_dynamics(
    a_rn: sp.spmatrix,
    multi_x: np.ndarray,
    x_glob: np.ndarray,
    w_star: int,
) -> dict[str, Any]:
    """op_07: Verify line-graph handshaking identity, compute O(1) prefix OLS slopes, and dyadic Haar scaling alpha."""
    a_coo = a_rn.tocoo()
    mask_ut = a_coo.row < a_coo.col
    u_edges, v_edges = a_coo.row[mask_ut], a_coo.col[mask_ut]
    v_cnt = a_coo.shape[0]
    deg_g = np.bincount(np.concatenate([u_edges, v_edges]), minlength=v_cnt)
    deg_lg = deg_g[u_edges] + deg_g[v_edges] - 2
    exact_handshaking = int(np.sum(deg_g * (deg_g - 1)))
    lg_discrepancy = int(abs(int(np.sum(deg_lg)) - exact_handshaking))

    x_s = multi_x[:, 0]
    y_s = multi_x[:, 1]
    n = len(x_s)
    w_use = min(max(2, int(w_star)), n)

    p1 = np.arange(n + 1, dtype=np.float64)
    px = np.concatenate([[0.0], np.cumsum(x_s)])
    py = np.concatenate([[0.0], np.cumsum(y_s)])
    pxx = np.concatenate([[0.0], np.cumsum(x_s * x_s)])
    pxy = np.concatenate([[0.0], np.cumsum(x_s * y_s)])

    st = np.arange(0, n - w_use + 1)
    en = st + w_use
    nw = p1[en] - p1[st]
    cov = (pxy[en] - pxy[st]) - (px[en] - px[st]) * (py[en] - py[st]) / nw
    var = (pxx[en] - pxx[st]) - ((px[en] - px[st]) ** 2) / nw
    ols_slopes = cov / np.maximum(var, 1e-12)

    scales = [1, 2, 4, 8]
    haar_vars: list[float] = []
    haar_vars_2x: list[float] = []
    used_scales: list[int] = []
    for sc in scales:
        n_blocks = n // (2 * sc)
        if n_blocks < 2:
            break
        used_scales.append(sc)
        for mult, target_list in ((1.0, haar_vars), (2.0, haar_vars_2x)):
            c_sum = np.concatenate([[0.0], np.cumsum(mult * x_glob)])
            idx = np.arange(2 * n_blocks + 1) * sc
            blk_means = (c_sum[idx[1:]] - c_sum[idx[:-1]]) / float(sc)
            diffs = blk_means[1::2] - blk_means[0::2]
            target_list.append(float(np.var(diffs)))

    if haar_vars and haar_vars[0] > 1e-15:
        quad_ratio = float(haar_vars_2x[0] / haar_vars[0])
    else:
        quad_ratio = 4.0

    if len(haar_vars) >= 2:
        haar_alpha = float(
            np.polyfit(
                np.log2(np.asarray(used_scales, dtype=np.float64)),
                np.log2(np.maximum(np.asarray(haar_vars, dtype=np.float64), 1e-15)),
                1,
            )[0]
        )
    else:
        haar_alpha = 0.0

    return {
        "linegraph_degree_sum": exact_handshaking,
        "linegraph_discrepancy": lg_discrepancy,
        "mean_window_ols_slope": float(np.mean(ols_slopes)) if len(ols_slopes) > 0 else 0.0,
        "haar_scaling_alpha": haar_alpha,
        "haar_quad_ratio": quad_ratio,
    }


def _qmul(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Multiply quaternion arrays along last axis."""
    pw, px, py, pz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            pw * qw - px * qx - py * qy - pz * qz,
            pw * qx + px * qw + py * qz - pz * qy,
            pw * qy - px * qz + py * qw + pz * qx,
            pw * qz + px * qy - py * qx + pz * qw,
        ],
        axis=-1,
    )


def _qconj(q: np.ndarray) -> np.ndarray:
    """Conjugate quaternion arrays along last axis."""
    return np.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], axis=-1)


def _octmul(a_oct: np.ndarray, b_oct: np.ndarray) -> np.ndarray:
    """Multiply 8D octonion arrays via Cayley-Dickson construction."""
    a, b = a_oct[..., :4], a_oct[..., 4:]
    c, d = b_oct[..., :4], b_oct[..., 4:]
    return np.concatenate(
        [
            _qmul(a, c) - _qmul(_qconj(d), b),
            _qmul(d, a) + _qmul(b, _qconj(c)),
        ],
        axis=-1,
    )


def manifold_scan_and_so4_rotor(
    multi_x: np.ndarray,
    h0_series: np.ndarray,
    h1_series: np.ndarray,
    gamma_sh: float,
    objective: np.ndarray,
) -> dict[str, Any]:
    """op_08: Execute S^3 Hillis-Steele scan, quaternionic Julia Lie commutator, SO(4) rotor, and 8D octonion associator."""
    n = multi_x.shape[0]
    rot_vecs = 0.05 * multi_x[:, :3]
    theta = np.linalg.norm(rot_vecs, axis=1, keepdims=True)
    k_tay = np.where(theta <= 1e-12, 0.5 - (theta ** 2) / 48.0, np.sin(0.5 * theta) / np.maximum(theta, 1e-15))
    q_steps = np.hstack([np.cos(0.5 * theta), k_tay * rot_vecs])

    q_scan = q_steps.copy()
    stride = 1
    while stride < n:
        q_scan[stride:] = _qmul(q_scan[:-stride], q_scan[stride:])
        stride <<= 1
    adj_dots = np.sum(q_scan[1:] * q_scan[:-1], axis=1)
    hem_signs = np.cumprod(np.where(adj_dots < 0.0, -1.0, 1.0))
    q_scan[1:] *= hem_signs[:, None]
    max_norm_err = float(np.max(np.abs(np.linalg.norm(q_scan, axis=1) - 1.0)))

    h0_sec = np.mean(h0_series, axis=1)
    h1_z = (h1_series - float(np.mean(h1_series))) / max(float(np.std(h1_series)), 1e-8)
    c_h = np.column_stack([h0_sec, multi_x[:, 0], multi_x[:, 1], h1_z]) * 0.35
    q_julia = c_h.copy()
    for _ in range(4):
        lie_br = _qmul(q_julia, c_h) - _qmul(c_h, q_julia)
        q_next = _qmul(q_julia, q_julia) + c_h + gamma_sh * lie_br
        msq = np.mean(q_next ** 2, axis=-1, keepdims=True)
        q_julia = q_next * ((3.0 + msq) / (1.0 + 3.0 * msq))

    target_centered = objective - float(np.mean(objective))
    cov_weighted = (q_julia.T * target_centered) @ q_julia / float(n)
    _, evecs_r = np.linalg.eigh(cov_weighted)
    optimal_rotor_basis = evecs_r[:, -2:]
    rotor_signal = np.linalg.norm(q_julia @ optimal_rotor_basis, axis=1)

    ic_val, _ = spearmanr(rotor_signal, objective)
    ic_rotor = float(abs(ic_val)) if math.isfinite(float(ic_val)) else 0.0

    o1 = np.zeros((n, 8), dtype=np.float64)
    o1[:, :2] = c_h[:, :2]
    o1[:, 4] = 0.5 * c_h[:, 1]
    o2 = np.zeros((n, 8), dtype=np.float64)
    o2[:, 2] = c_h[:, 2]
    o2[:, 5:7] = c_h[:, 1:3]
    o3 = np.zeros((n, 8), dtype=np.float64)
    o3[:, 3] = c_h[:, 3]
    o3[:, 6:8] = c_h[:, 2:4]
    oct_assoc = np.linalg.norm(_octmul(_octmul(o1, o2), o3) - _octmul(o1, _octmul(o2, o3)), axis=-1)

    return {
        "s3_scan_norm_error": max_norm_err,
        "adaptive_so4_eigenrotor_rank_ic": ic_rotor,
        "mean_octonion_associator": float(np.mean(oct_assoc)),
    }


def cayley_pade_koopman_propagator(
    multi_x: np.ndarray,
    l_sheaf: np.ndarray | sp.spmatrix,
    gamma_sh: float,
    horizons: tuple[float, ...] = (1.0, 5.0, 25.0),
) -> dict[str, Any]:
    """op_17: Compile dissipative-advective Koopman-Sheaf generator and Cayley-Padé(1,1) propagator."""
    l_dense = l_sheaf.toarray() if sp.issparse(l_sheaf) else np.asarray(l_sheaf, dtype=np.float64)
    m = multi_x.shape[1]
    dx = np.diff(multi_x, axis=0)
    x_mid = 0.5 * (multi_x[:-1] + multi_x[1:])
    c_vel = (x_mid.T @ dx) / max(float(len(dx)), 1.0)
    j_skew = 0.5 * (c_vel - c_vel.T)
    g_gen = -float(gamma_sh) * l_dense + j_skew
    i_m = np.eye(m, dtype=np.float64)

    if horizons is None or isinstance(horizons, (str, bytes)) or not hasattr(horizons, "__iter__"):
        raise ValueError("horizons must be a non-empty iterable of non-negative finite floats.")
    horizon_list = list(horizons)
    if len(horizon_list) == 0:
        raise ValueError("horizons must be non-empty.")

    parsed_horizons: list[float] = []
    for idx, dt in enumerate(horizon_list):
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer, np.floating)):
            raise ValueError(f"horizons[{idx}] must be a non-bool finite real number >= 0.0, got {dt!r}.")
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val < 0.0:
            raise ValueError(f"horizons[{idx}] must be finite and >= 0.0, got {dt!r}.")
        parsed_horizons.append(dt_val)

    spectral_norms: dict[str, float] = {}
    forecasts: dict[str, list[float]] = {}
    x_now = multi_x[-1]

    for dt_val in parsed_horizons:
        lhs = i_m - 0.5 * dt_val * g_gen
        rhs = i_m + 0.5 * dt_val * g_gen
        psi_dt = np.linalg.solve(lhs, rhs)
        op_norm = float(np.linalg.norm(psi_dt, ord=2))
        key = f"dt_{dt_val:g}"
        spectral_norms[key] = op_norm
        forecasts[key] = (psi_dt @ x_now).tolist()

    return {
        "generator_skew_symmetry_error": float(np.max(np.abs(j_skew + j_skew.T))),
        "spectral_norms": spectral_norms,
        "cayley_spectral_norm": float(max(spectral_norms.values())),
        "o1_multi_horizon_forecasts": forecasts,
    }


def analyze_telemetry_kernel(
    timestamps: Any,
    values: Any,
    unit_symbol: str = "BBL",
) -> dict[str, Any]:
    """Run the full op_01..op_08 + op_17 telemetry kernel pipeline and return deterministic finite JSON."""
    ingested = ingest_and_clock_sync(timestamps, values, unit_symbol=unit_symbol)
    t = ingested["t"]
    x = ingested["x"]
    unit = ingested["unit"]
    n = len(x)

    # Clean handling for constant/flat telemetry streams
    x_max_abs = float(np.max(np.abs(x)))
    x_scale_chk = x_max_abs if x_max_abs > 1e100 else 1.0
    x_chk = x / x_scale_chk
    ptp_val = float(np.ptp(x_chk))
    std_val = float(np.std(x_chk))
    if not (math.isfinite(ptp_val) and math.isfinite(std_val)):
        raise ValueError("Telemetry values overflowed during range/std calculation.")
    if ptp_val <= 1e-15 / x_scale_chk or std_val <= 1e-15 / x_scale_chk:
        w_flat = min(8, max(2, n // 2))
        return to_strict_json_native(
            {
                "unit_symbol": unit.symbol,
                "unit_scale": unit.scale,
                "n_samples": n,
                "is_flat": True,
                "tau_star": 1,
                "m_star": 2,
                "sigma_mad": 0.0,
                "snr": 0.0,
                "W_star": w_flat,
                "flat_tol_star": 0.0,
                "num_carrier_sheets": 0,
                "num_crossing_events": 0,
                "rn_fiedler_lambda2": 0.0,
                "rn_transitivity": 0.0,
                "hvg_ks_stat": 0.0,
                "hvg_ks_p": 1.0,
                "haar_scaling_alpha": 0.0,
                "haar_quad_ratio": 4.0,
                "linegraph_discrepancy": 0,
                "s3_scan_norm_error": 0.0,
                "cayley_spectral_norm": 1.0,
                "sheaf_energy_identity_err": 0.0,
            }
        )

    scales = solve_endogenous_scales(t, x)
    pullback = selected_index_pullback(t, x, scales["flat_tol_star"])
    events = quantize_crossing_events(t, x, scales["tick_s_star"])
    net = recurrence_and_visibility_graphs(x, scales["tau_star"], scales["m_star"])

    multi_x = _build_3channel_state(x)
    x_glob = multi_x[:, 0]
    sheaf = _telemetry_sheaf_resolvent(multi_x)
    dyn = linegraph_and_prefix_dynamics(net["A_rn_sparse"], multi_x, x_glob, scales["W_star"])
    rotor = manifold_scan_and_so4_rotor(
        multi_x,
        sheaf["h0_global"],
        sheaf["h1_frustration_series"],
        sheaf["gamma_star"],
        x_glob,
    )
    koopman = cayley_pade_koopman_propagator(multi_x, sheaf["L_sheaf"], sheaf["gamma_star"])

    payload = {
        "unit_symbol": unit.symbol,
        "unit_scale": unit.scale,
        "n_samples": n,
        "is_flat": False,
        "tau_star": scales["tau_star"],
        "m_star": scales["m_star"],
        "sigma_mad": scales["sigma_mad"],
        "snr": scales["snr"],
        "W_star": scales["W_star"],
        "flat_tol_star": scales["flat_tol_star"],
        "num_carrier_sheets": pullback["num_carrier_sheets"],
        "num_crossing_events": events["num_crossing_events"],
        "rn_fiedler_lambda2": net["rn_fiedler_lambda2"],
        "rn_transitivity": net["rn_transitivity"],
        "hvg_ks_stat": net["hvg_ks_stat"],
        "hvg_ks_p": net["hvg_ks_p"],
        "haar_scaling_alpha": dyn["haar_scaling_alpha"],
        "haar_quad_ratio": dyn["haar_quad_ratio"],
        "linegraph_discrepancy": dyn["linegraph_discrepancy"],
        "s3_scan_norm_error": rotor["s3_scan_norm_error"],
        "mean_octonion_associator": rotor["mean_octonion_associator"],
        "cayley_spectral_norm": koopman["cayley_spectral_norm"],
        "sheaf_energy_identity_err": sheaf["energy_identity_err"],
    }
    return to_strict_json_native(payload)


op_01 = ingest_and_clock_sync
op_02 = solve_endogenous_scales
op_03 = selected_index_pullback
op_04 = quantize_crossing_events
op_05 = recurrence_and_visibility_graphs
op_07 = linegraph_and_prefix_dynamics
op_08 = manifold_scan_and_so4_rotor
op_17 = cayley_pade_koopman_propagator

__all__ = [
    "analyze_telemetry_kernel",
    "cayley_pade_koopman_propagator",
    "ingest_and_clock_sync",
    "linegraph_and_prefix_dynamics",
    "manifold_scan_and_so4_rotor",
    "op_01",
    "op_02",
    "op_03",
    "op_04",
    "op_05",
    "op_07",
    "op_08",
    "op_17",
    "quantize_crossing_events",
    "recurrence_and_visibility_graphs",
    "selected_index_pullback",
    "solve_endogenous_scales",
]
