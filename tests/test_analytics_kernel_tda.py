"""Unit and mathematical-invariant tests for `etp_measurement.analytics` (M2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from etp_measurement.analytics import (
    BBL,
    DIMENSIONLESS,
    KG_M3,
    MAX_TICK_ABS,
    MCF,
    MMBTU,
    PLANCK_TIME_S,
    PSIA,
    PSIG,
    RANKINE,
    SECOND,
    QFraction,
    SIUnit,
    analyze_network_sheaf_hodge,
    analyze_tda_zigzag,
    analyze_telemetry_kernel,
    assert_unit,
    build_knn_vr_complex,
    cayley_pade_koopman_propagator,
    compute_takens_vr_betti,
    degree_preserving_null_graph,
    diffusion_maps_embedding,
    get_unit,
    hodge_1_decomposition,
    ingest_and_clock_sync,
    linegraph_and_prefix_dynamics,
    loads_strict_json,
    manifold_scan_and_so4_rotor,
    normalized_laplacian_and_ncut,
    ollivier_ricci_edge_curvatures,
    quantize_crossing_events,
    read_strict_json,
    recurrence_and_visibility_graphs,
    run_dec_1d_convergence,
    selected_index_pullback,
    serialize_strict_json,
    sheaf_gnn_message_passing,
    sheaf_tikhonov_resolvent,
    solve_endogenous_scales,
    to_strict_json_native,
    validate_energy_balance,
    validate_mass_balance,
    validate_physical_balance,
    validate_unit_sequence_homogeneity,
    validate_volume_balance,
)


def test_qfraction_exact_arithmetic_and_validation() -> None:
    assert QFraction(2, 4) == QFraction(1, 2)
    assert QFraction(2, -4) == QFraction(-1, 2)
    assert QFraction(1, 2) + QFraction(1, 3) == QFraction(5, 6)
    assert QFraction(3, 4) - QFraction(1, 4) == QFraction(1, 2)
    assert QFraction(2, 3) * QFraction(3, 4) == QFraction(1, 2)
    assert QFraction(2, 3) / QFraction(4, 3) == QFraction(1, 2)
    assert -QFraction(3, 5) == QFraction(-3, 5)
    assert hash(QFraction(2, 4)) == hash(QFraction(1, 2))
    assert QFraction(1, 4).to_float() == pytest.approx(0.25)

    with pytest.raises(ZeroDivisionError):
        QFraction(1, 0)
    with pytest.raises(ZeroDivisionError):
        _ = QFraction(1, 2) / QFraction(0, 1)
    with pytest.raises(ValueError):
        QFraction(True, 1)
    with pytest.raises(ValueError):
        QFraction(1, False)


def test_siunit_group_ops_metrology_units_and_balances() -> None:
    assert isinstance(BBL, SIUnit)
    assert BBL.same_dims(MCF)
    assert PSIA.same_dims(PSIG)
    assert ((BBL / SECOND) * SECOND).same_dims(BBL)
    assert (BBL ** 2).dims[0] == QFraction(6, 1)
    assert (BBL + MCF).same_dims(BBL)
    assert (BBL - MCF).same_dims(BBL)
    assert get_unit("bbl") == BBL
    assert get_unit("MMBtu") == MMBTU
    assert get_unit("rankine") == RANKINE
    assert get_unit("1") == DIMENSIONLESS

    assert_unit(BBL / SECOND, MCF / SECOND, label="flow")
    assert validate_physical_balance(BBL, MCF) is True
    assert validate_mass_balance(BBL, KG_M3).dims == (0, 1, 0, 0, 0, 0, 0)
    energy_per_vol = MMBTU / MCF
    assert validate_energy_balance(MCF, energy_per_vol, MMBTU).same_dims(MMBTU)
    assert validate_volume_balance(BBL / SECOND, SECOND, BBL).same_dims(BBL)
    assert validate_unit_sequence_homogeneity([BBL, MCF]).same_dims(BBL)

    with pytest.raises(ValueError):
        SIUnit((0, 0, 0, 0, 0, 0, 0), 0.0)
    with pytest.raises(ValueError):
        SIUnit((0, 0, 0, 0, 0, 0, 0), -1.0)
    with pytest.raises(ValueError):
        SIUnit((0, 0, 0, 0, 0, 0, 0), float("nan"))
    with pytest.raises(ValueError):
        SIUnit((0, 0, 0, 0, 0, 0, 0), True)
    with pytest.raises(ValueError):
        SIUnit((0, 0, 0), 1.0)
    with pytest.raises(ValueError):
        _ = BBL + SECOND
    with pytest.raises(TypeError):
        _ = BBL + 1.0
    with pytest.raises(ValueError):
        get_unit("NOT_A_UNIT")


def test_telemetry_kernel_pipeline_invariants_and_boundaries() -> None:
    n = 256
    t = [float(i) * 60.0 for i in range(n)]
    rng = np.random.default_rng(17)
    x_osc = 1000.0 + 12.0 * np.sin(2.0 * math.pi * 0.06 * np.arange(n)) + 0.05 * np.arange(n) + rng.normal(0.0, 0.05, n)

    ing = ingest_and_clock_sync(t, x_osc, unit_symbol="BBL")
    assert not ing["t"].flags.writeable
    assert not ing["x"].flags.writeable

    r1 = analyze_telemetry_kernel(t, x_osc, unit_symbol="BBL")
    r2 = analyze_telemetry_kernel(t, x_osc, unit_symbol="BBL")
    assert r1 == r2
    loads_strict_json(json.dumps(r1, allow_nan=False))
    assert r1["tau_star"] >= 1
    assert 2 <= r1["m_star"] <= 6
    assert r1["sigma_mad"] >= 0.0
    assert r1["snr"] >= 0.0
    assert 0.0 <= r1["hvg_ks_p"] <= 1.0
    assert abs(r1["haar_quad_ratio"] - 4.0) < 1e-10
    assert r1["linegraph_discrepancy"] == 0
    assert r1["s3_scan_norm_error"] < 1e-12
    assert r1["sheaf_energy_identity_err"] < 1e-12
    assert r1["cayley_spectral_norm"] <= 1.0 + 1e-9

    x_quad = 1000.0 + 0.05 * (np.arange(n) ** 2) + rng.normal(0.0, 0.001, n)
    x_hf = 1000.0 + 12.0 * np.sin(2.0 * math.pi * 0.25 * np.arange(n)) + rng.normal(0.0, 0.5, n)
    rq = analyze_telemetry_kernel(t, x_quad, unit_symbol="BBL")
    rs = analyze_telemetry_kernel(t, x_hf, unit_symbol="BBL")
    assert rq["haar_scaling_alpha"] > rs["haar_scaling_alpha"]

    r_flat = analyze_telemetry_kernel(t[:64], [42.0] * 64, unit_symbol="BBL")
    assert r_flat["is_flat"] is True
    assert r_flat["sigma_mad"] == 0.0
    assert r_flat["snr"] == 0.0

    # Short series & linear ramp
    r_short = analyze_telemetry_kernel([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert r_short["cayley_spectral_norm"] <= 1.0 + 1e-9

    assert MAX_TICK_ABS == (1 << 62)
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([], [])
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 1.0, 2.0, 3.0], [1.0, float("nan"), 3.0, 4.0])
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 1.0, 2.0, 3.0], [True, False, 3.0, 4.0])
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, 2.0, 1.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        analyze_telemetry_kernel([0.0, PLANCK_TIME_S * 0.5, PLANCK_TIME_S, PLANCK_TIME_S * 1.5], [1.0, 2.0, 3.0, 4.0])


def test_sheaf_hodge_spectral_gnn_dec_and_strict_json(tmp_path: Path) -> None:
    b0 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    b1 = [[1.0, 1.0, -1.0]]

    curl_res = analyze_network_sheaf_hodge(b0, [38.0, 38.0, -38.0], [100.0, 99.5, 99.0], incidence_b1=b1)
    assert curl_res["h0_share"] + curl_res["coexact_share"] + curl_res["h1_share"] == pytest.approx(1.0, abs=1e-9)
    assert curl_res["coexact_share"] > 0.99
    assert curl_res["energy_identity_err"] < 1e-12
    assert curl_res["orthogonality_err"] < 1e-12
    assert len(curl_res["ricci_curvatures"]) == 3
    assert curl_res["fiedler_value"] > 0.0
    assert len(curl_res["diffusion_coords"]) == 3
    assert len(curl_res["gnn_embedded"]) == 3

    # Multigraph with zero node signals (rank-deficient B0)
    b0_multi = [[-1.0, 1.0], [-1.0, 1.0]]
    res_good = analyze_network_sheaf_hodge(b0_multi, [1500.0, 1500.0], [0.0, 0.0])
    res_bad = analyze_network_sheaf_hodge(b0_multi, [1500.0, -1500.0], [0.0, 0.0])
    assert res_good["h0_share"] == pytest.approx(1.0, abs=1e-9)
    assert res_bad["h0_share"] == pytest.approx(0.0, abs=1e-9)
    assert res_good["energy_identity_err"] < 1e-12
    assert len(res_good["ricci_curvatures"]) == 2

    # Disconnected graph has fiedler_value == 0.0
    w_disc = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    disc_spec = normalized_laplacian_and_ncut(w_disc)
    assert disc_spec["fiedler_value"] == pytest.approx(0.0, abs=1e-12)
    diff_emb = diffusion_maps_embedding(w_disc, t_diff=2, n_components=3)
    assert len(diff_emb) == 4 and len(diff_emb[0]) == 3

    # Deterministic GNN & Tikhonov resolvent
    g1 = sheaf_gnn_message_passing(b0, [0.0, 0.0, 0.0], edge_flows=[1.0, 2.0, -1.0], seed=42)
    g2 = sheaf_gnn_message_passing(b0, [0.0, 0.0, 0.0], edge_flows=[1.0, 2.0, -1.0], seed=42)
    assert g1 == g2
    res_tik = sheaf_tikhonov_resolvent(np.asarray(b0), [10.0, -5.0, 2.0])
    assert res_tik["energy_identity_err"] < 1e-12
    assert res_tik["dirichlet_drop_pct"] > 50.0

    # Direct Ollivier-Ricci check on triangle (positive curvature) vs tree bridge
    ricci_tri = ollivier_ricci_edge_curvatures(b0)
    assert len(ricci_tri) == 3 and all(k > 0.0 for k in ricci_tri)

    # 1D DEC O(h^2) convergence
    dec = run_dec_1d_convergence((128, 256, 512))
    assert dec["passed"] is True
    assert 1.9 <= dec["observed_order"] <= 2.1

    # Chain gate violation
    with pytest.raises(ValueError, match="chain complex"):
        hodge_1_decomposition(b0, [1.0, 2.0, 3.0], b1=[[1.0, 1.0, 1.0]])

    # Strict finite JSON checks
    txt = serialize_strict_json({"ok": 1.0, "arr": [1, 2, 3]})
    json_path = tmp_path / "strict.json"
    json_path.write_text(txt, encoding="utf-8")
    assert read_strict_json(json_path) == {"arr": [1, 2, 3], "ok": 1.0}
    with pytest.raises(ValueError):
        serialize_strict_json({"bad": float("nan")})
    with pytest.raises(TypeError):
        serialize_strict_json({1: "non-str-key"})
    with pytest.raises(ValueError):
        loads_strict_json('{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        loads_strict_json('{"a": NaN}')


def test_tda_zigzag_betti_null_control_and_boundaries() -> None:
    # 1. Pure ring vs grid cluster Betti numbers
    ring = [[2.0 * math.cos(2.0 * math.pi * i / 16), 2.0 * math.sin(2.0 * math.pi * i / 16)] for i in range(16)]
    grid = [[0.2 * (i % 4), 0.2 * (i // 4)] for i in range(16)]

    c_ring = build_knn_vr_complex(ring, k_nn=2)
    assert len(c_ring["edges"]) == 16
    assert len(c_ring["simplices"][2]) == 0

    c_excl = build_knn_vr_complex(ring, k_nn=4, r_cutoff=0.5, vr_mode="exclude_short")
    assert len(c_excl["edges"]) <= len(build_knn_vr_complex(ring, k_nn=4)["edges"])

    # Repeated identical ring layers induce plateau redundancy -> Algorithm 2 prunes layers
    res_plateau = analyze_tda_zigzag([ring, ring, ring, ring], k_nn=2)
    loads_strict_json(json.dumps(res_plateau, allow_nan=False))
    assert res_plateau["betti_0"] == [1, 1, 1, 1]
    assert res_plateau["betti_1"] == [1, 1, 1, 1]
    assert res_plateau["w1_drift"] == pytest.approx(0.0, abs=1e-12)
    assert len(res_plateau["pruned_layers"]) >= 1
    assert sum(res_plateau["births_rel_freq"]["alpha_neg"]) == pytest.approx(1.0, abs=1e-9)

    # Verify exact Betti consistency: sum_{l_b <= l < l_d} PI_hat[l_b, l_d] == betti_1[l]
    pi_hat = res_plateau["effective_persistence_image_1"]
    for l_idx in range(4):
        alive_sum = sum(pi_hat[lb][ld] for lb in range(l_idx + 1) for ld in range(l_idx + 1, 5))
        assert alive_sum == res_plateau["betti_1"][l_idx]

    # Z_1 values bounded in [0, 1]
    for row in res_plateau["inter_layer_persistence"]["z_matrix_1"]:
        for val in row:
            assert 0.0 <= val <= 1.0

    # Shift from grid to ring produces positive W_1 drift
    res_shift = analyze_tda_zigzag([grid, ring], k_nn=4)
    assert res_shift["w1_drift"] > 0.0

    # Degree-preserving null graph preserves exact vertex degrees
    orig_edges = c_ring["edges"]
    rewired = degree_preserving_null_graph(orig_edges, 16, seed=42)
    deg_orig = np.zeros(16, dtype=int)
    deg_new = np.zeros(16, dtype=int)
    for u, v in orig_edges:
        deg_orig[u] += 1
        deg_orig[v] += 1
    for u, v in rewired:
        deg_new[u] += 1
        deg_new[v] += 1
    assert np.array_equal(deg_orig, deg_new)

    # Takens VR Betti (op_18)
    sin_wave = [math.sin(2.0 * math.pi * 0.08 * i) for i in range(64)]
    takens = compute_takens_vr_betti(sin_wave, tau=3, m=3)
    b0_curve = [row["beta_0_components"] for row in takens["filtration_betti_barcode"]]
    assert b0_curve[0] >= b0_curve[-1]
    assert takens["w1_drift"] >= 0.0

    # Boundary rejections
    with pytest.raises(ValueError):
        analyze_tda_zigzag([], k_nn=4)
    with pytest.raises(ValueError):
        analyze_tda_zigzag([[[0.0, 0.0]]], k_nn=1)
    with pytest.raises(ValueError):
        analyze_tda_zigzag([ring], k_nn=16)
    with pytest.raises(ValueError):
        analyze_tda_zigzag([[[0.0, 0.0], [float("nan"), 1.0], [1.0, 2.0]]], k_nn=1)
    with pytest.raises(ValueError):
        analyze_tda_zigzag([[[True, 0.0], [1.0, 1.0], [2.0, 2.0]]], k_nn=1)


def test_dimensional_rational_power_overflow_and_single_element_homogeneity() -> None:
    cube_root_bbl = BBL ** QFraction(1, 3)
    assert cube_root_bbl.dims[0] == QFraction(1, 1)
    assert cube_root_bbl.scale == pytest.approx(BBL.scale ** (1.0 / 3.0), rel=1e-12)

    # OverflowError during negative exponentiation of subnormal scale is wrapped as ValueError
    tiny_unit = SIUnit((1, 0, 0, 0, 0, 0, 0), scale=1e-320, symbol="tiny")
    with pytest.raises(ValueError):
        _ = tiny_unit ** -1

    # Single-element unit homogeneity validates element 0
    assert validate_unit_sequence_homogeneity([BBL]).same_dims(BBL)
    with pytest.raises(TypeError):
        validate_unit_sequence_homogeneity([123])  # type: ignore[list-item]


def test_kernel_operators_direct_invariants_and_remediation_regressions() -> None:
    # op_01: offset_s / rate scaling and validation
    ing = ingest_and_clock_sync([0.0, 1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0], offset_s=5.0, rate=2.0)
    assert np.allclose(ing["t"], [5.0, 7.0, 9.0, 11.0])
    sc_direct = solve_endogenous_scales(ing["t"], ing["x"])
    assert sc_direct["tau_star"] >= 1 and 2 <= sc_direct["m_star"] <= 6 and sc_direct["tick_s_star"] == pytest.approx(0.002)
    with pytest.raises(ValueError):
        ingest_and_clock_sync([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], offset_s=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ingest_and_clock_sync([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], rate=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ingest_and_clock_sync([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], offset_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ingest_and_clock_sync([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], rate=0.0)

    # op_03: fold excision and monotone carrier sheets (rising + falling reversed)
    t_pb = np.arange(12, dtype=np.float64)
    x_pb = np.array([0.0, 1.0, 2.0, 3.0, 3.0, 3.0, 2.0, 1.0, 0.0, 0.0, 1.0, 2.0])
    pb = selected_index_pullback(t_pb, x_pb, flat_tol=1e-6)
    assert pb["excised_fold_singularities"] == 3
    assert pb["num_carrier_sheets"] == 3
    assert pb["all_monotone"] is True

    # op_04: interval pair deduplication, MAX_TICK_ABS overflow, and bool tick_s rejection
    t_ev = np.arange(20, dtype=np.float64)
    x_ev = np.sin(0.8 * t_ev)
    ev = quantize_crossing_events(t_ev, x_ev, tick_s=0.01)
    assert ev["num_crossing_events"] >= 4
    assert ev["deduplicated_symmetric_pairs"] > 0
    assert ev["monotone_ticks"] is True
    with pytest.raises(ValueError, match="tick_s"):
        quantize_crossing_events(np.array([0.0, 1.0, 2.0, 3.0]), np.array([-1.0, 1.0, -1.0, 1.0]), True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="MAX_TICK_ABS"):
        quantize_crossing_events(
            np.array([0.0, 1e18, 2e18, 3e18]),
            np.array([-1.0, 1.0, -1.0, 1.0]),
            tick_s=1e-5,
        )

    # op_05: N=600 full-graph sparse shift-invert Fiedler parity (< 1e-4 vs full eigvalsh) + HVG asymmetry
    t600 = np.arange(600, dtype=np.float64)
    x600 = np.sin(0.07 * t600) + 0.1 * np.cos(0.23 * t600)
    rn600 = recurrence_and_visibility_graphs(x600, tau_star=2, m_star=3)
    a600 = rn600["A_rn_sparse"].toarray()
    lam2_true = float(np.sort(np.linalg.eigvalsh(np.diag(a600.sum(axis=1)) - a600))[1])
    assert rn600["rn_fiedler_lambda2"] > 0.0
    assert abs(rn600["rn_fiedler_lambda2"] - lam2_true) < 1e-4

    # Directed HVG asymmetry: symmetric cosine vs asymmetric sawtooth
    t_hvg = np.arange(128, dtype=np.float64)
    x_sym = np.cos(2.0 * math.pi * 0.08 * t_hvg)
    x_irrev = (t_hvg % 10.0) / 10.0 + 0.05 * np.sin(0.3 * t_hvg)
    hvg_sym = recurrence_and_visibility_graphs(x_sym, tau_star=1, m_star=2)
    hvg_irrev = recurrence_and_visibility_graphs(x_irrev, tau_star=1, m_star=2)
    assert hvg_irrev["hvg_ks_stat"] > hvg_sym["hvg_ks_stat"]

    # op_07: O(1) prefix OLS exactness vs np.polyfit
    n_ols = 40
    x_s = np.sin(0.2 * np.arange(n_ols)) + 0.1 * np.arange(n_ols)
    y_s = 2.5 * x_s + 0.3 * np.cos(0.5 * np.arange(n_ols))
    multi_x = np.column_stack([x_s, y_s, np.gradient(y_s)])
    a_small = recurrence_and_visibility_graphs(x_s, tau_star=1, m_star=2)["A_rn_sparse"]
    w_ols = 8
    dyn = linegraph_and_prefix_dynamics(a_small, multi_x, (x_s - x_s.mean()) / x_s.std(), w_ols)
    expected_slopes = [float(np.polyfit(x_s[i : i + w_ols], y_s[i : i + w_ols], 1)[0]) for i in range(n_ols - w_ols + 1)]
    assert dyn["mean_window_ols_slope"] == pytest.approx(float(np.mean(expected_slopes)), rel=1e-9, abs=1e-9)
    assert dyn["linegraph_discrepancy"] == 0

    # op_08: S^3 scan, SO(4) eigenrotor IC, and non-associative octonion associator > 0
    h0_ser = multi_x * 0.8
    h1_ser = np.sin(0.4 * np.arange(n_ols))
    rotor = manifold_scan_and_so4_rotor(multi_x, h0_ser, h1_ser, gamma_sh=0.5, objective=x_s)
    assert rotor["s3_scan_norm_error"] < 1e-12
    assert 0.0 <= rotor["adaptive_so4_eigenrotor_rank_ic"] <= 1.0
    assert rotor["adaptive_so4_eigenrotor_rank_ic"] > 0.0
    assert rotor["mean_octonion_associator"] > 0.0

    # op_17: multi-horizon contraction, skew symmetry, and horizons validation
    l_sh = np.array([[2.0, -1.0, -1.0], [-1.0, 2.0, -1.0], [-1.0, -1.0, 2.0]])
    koop = cayley_pade_koopman_propagator(multi_x, l_sh, gamma_sh=0.5, horizons=(1.0, 5.0, 25.0))
    assert koop["generator_skew_symmetry_error"] < 1e-12
    for key in ("dt_1", "dt_5", "dt_25"):
        assert koop["spectral_norms"][key] <= 1.0 + 1e-12
        assert len(koop["o1_multi_horizon_forecasts"][key]) == 3

    for bad_horizons in ((), (-1.0,), (True,), (float("nan"),), (float("inf"),)):
        with pytest.raises(ValueError):
            cayley_pade_koopman_propagator(multi_x, l_sh, 0.5, horizons=bad_horizons)  # type: ignore[arg-type]


def test_sheaf_hodge_spectral_gnn_weighted_large_barbell_and_json_scalars() -> None:
    # Weighted 1-Hodge (w0, w1, w2 != 1)
    b0_tri = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]])
    b1_tri = np.array([[1.0, 1.0, -1.0]])
    res_w = hodge_1_decomposition(
        b0_tri,
        [10.0, -4.0, 7.0],
        b1=b1_tri,
        w0=[2.0, 3.0, 5.0],
        w1=[1.5, 2.5, 4.0],
        w2=[3.0],
    )
    assert res_w["h0_share"] + res_w["coexact_share"] + res_w["h1_share"] == pytest.approx(1.0, abs=1e-12)
    assert res_w["hodge_energy_err"] < 1e-12
    assert res_w["orthogonality_err"] < 1e-12
    assert res_w["chain_rel_err"] < 1e-12

    # Large sparse branches: V=520 multi-component sheaf_tikhonov_resolvent & E=520 lsqr Hodge
    rows, cols, vals = [], [], []
    e_idx = 0
    for comp in range(10):
        base = comp * 52
        for i in range(51):
            rows.extend([e_idx, e_idx])
            cols.extend([base + i, base + i + 1])
            vals.extend([-1.0, 1.0])
            e_idx += 1
    d0_large = sp.csr_matrix((vals, (rows, cols)), shape=(e_idx, 520))
    l_large = (d0_large.T @ d0_large).toarray()
    evals_true = np.sort(np.linalg.eigvalsh(l_large))
    lam_pos_true = float(evals_true[evals_true > 1e-8][0])
    res_520 = sheaf_tikhonov_resolvent(d0_large, np.sin(np.arange(520, dtype=np.float64)))
    assert res_520["gamma_star"] == pytest.approx(1.0 / lam_pos_true, rel=1e-6)
    assert res_520["energy_identity_err"] < 1e-12

    # max(E, V) > 512 lsqr branch in hodge_1_decomposition (520-edge cycle graph)
    b0_cycle = np.zeros((520, 520), dtype=np.float64)
    for i in range(520):
        b0_cycle[i, i] = -1.0
        b0_cycle[i, (i + 1) % 520] = 1.0
    flows_cycle = np.sin(0.1 * np.arange(520, dtype=np.float64)) + 2.0
    h_large = hodge_1_decomposition(b0_cycle, flows_cycle)
    assert h_large["h0_share"] + h_large["coexact_share"] + h_large["h1_share"] == pytest.approx(1.0, abs=1e-8)
    assert h_large["hodge_energy_err"] < 1e-8
    assert h_large["orthogonality_err"] < 1e-8

    # Barbell graph: two K_3 triangles joined by bridge edge (index 3) -> negative bridge curvature & low Ncut
    barbell_edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (3, 5)]
    b0_barbell = np.zeros((len(barbell_edges), 6), dtype=np.float64)
    w_barbell = np.zeros((6, 6), dtype=np.float64)
    for idx, (u, v) in enumerate(barbell_edges):
        b0_barbell[idx, u] = -1.0
        b0_barbell[idx, v] = 1.0
        w_barbell[u, v] = 1.0
        w_barbell[v, u] = 1.0
    ricci_barbell = ollivier_ricci_edge_curvatures(b0_barbell)
    assert ricci_barbell[3] < 0.0
    assert all(ricci_barbell[i] > 0.0 for i in (0, 1, 2, 4, 5, 6))

    spec_barbell = normalized_laplacian_and_ncut(w_barbell)
    assert 0.0 < spec_barbell["cheeger_ncut"] < 0.5
    assert spec_barbell["fiedler_value"] <= spec_barbell["cheeger_ncut"] + 1e-12

    # Negative weight_matrix rejection in both spectral functions
    w_neg = [[0.0, -5.0, 1.0], [-5.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    with pytest.raises(ValueError, match="non-negative"):
        normalized_laplacian_and_ncut(w_neg)
    with pytest.raises(ValueError, match="non-negative"):
        diffusion_maps_embedding(w_neg)

    # 2D Python list & tuple node_features match 2D ndarray in sheaf_gnn_message_passing
    feat_2d_list = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    feat_2d_tuple = ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))
    feat_2d_arr = np.array(feat_2d_list, dtype=np.float64)
    gnn_list = sheaf_gnn_message_passing(b0_tri, feat_2d_list, seed=42)
    gnn_tuple = sheaf_gnn_message_passing(b0_tri, feat_2d_tuple, seed=42)
    gnn_arr = sheaf_gnn_message_passing(b0_tri, feat_2d_arr, seed=42)
    assert gnn_list == gnn_arr
    assert gnn_tuple == gnn_arr
    assert len(gnn_list) == 3 and len(gnn_list[0]) == 8

    for bad_feat in (
        [[1.0, 2.0], [3.0]],
        [[True, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[1.0, None], [3.0, 4.0], [5.0, 6.0]],
        [[1.0, float("nan")], [3.0, 4.0], [5.0, 6.0]],
        np.array([[1.0, 2.0], [3.0]], dtype=object),
    ):
        with pytest.raises(ValueError):
            sheaf_gnn_message_passing(b0_tri, bad_feat)

    # Strict JSON conversion of NumPy scalar types
    b_true = to_strict_json_native(np.bool_(True))
    b_false = to_strict_json_native(np.bool_(False))
    i_native = to_strict_json_native(np.int64(42))
    f_native = to_strict_json_native(np.float64(3.25))
    assert b_true is True and type(b_true) is bool
    assert b_false is False and type(b_false) is bool
    assert i_native == 42 and type(i_native) is int
    assert f_native == 3.25 and type(f_native) is float


def test_tda_higher_cliques_takens_loops_and_non_trivial_zigzag() -> None:
    # Dense 6-point cluster with k_nn=5 forms K_6 -> non-empty 2-, 3-, and 4-simplices
    dense_pts = [[0.01 * i, 0.02 * (i % 3), -0.01 * (i // 2)] for i in range(6)]
    c_max4 = build_knn_vr_complex(dense_pts, k_nn=5, max_dim=4)
    assert len(c_max4["simplices"][2]) == 20
    assert len(c_max4["simplices"][3]) == 15
    assert len(c_max4["simplices"][4]) == 6

    # vr_mode="upper" with r_cutoff trims long edges
    ring16 = [[2.0 * math.cos(2.0 * math.pi * i / 16), 2.0 * math.sin(2.0 * math.pi * i / 16)] for i in range(16)]
    c_all = build_knn_vr_complex(ring16, k_nn=6)
    c_upper = build_knn_vr_complex(ring16, k_nn=6, r_cutoff=0.9, vr_mode="upper")
    assert len(c_upper["edges"]) < len(c_all["edges"])

    # Takens VR Betti detects beta_1_loops > 0 on clean circle and w1_drift > 0 on regime shift
    sin_clean = [math.sin(2.0 * math.pi * 0.08 * i) for i in range(80)]
    takens_loop = compute_takens_vr_betti(sin_clean, tau=3, m=3)
    assert takens_loop["peak_persistent_beta1_loops"] > 0

    regime_shift = [math.sin(0.2 * i) for i in range(40)] + [8.0 * math.sin(0.7 * i) for i in range(40)]
    takens_shift = compute_takens_vr_betti(regime_shift, tau=2, m=3)
    assert takens_shift["w1_drift"] > 0.0

    for bad_tau, bad_m in ((0, 3), (True, 3), (1, 0), (1, True), (20, 4)):
        with pytest.raises(ValueError):
            compute_takens_vr_betti(sin_clean[:24], tau=bad_tau, m=bad_m)  # type: ignore[arg-type]

    # Non-trivial 0 -> 1 -> 0 birth/death zigzag filtration ([line, ring, ring, line])
    line16 = [[0.2 * i, 0.0] for i in range(16)]
    res_zz = analyze_tda_zigzag([line16, ring16, ring16, line16], k_nn=2)
    assert res_zz["betti_1"] == [0, 1, 1, 0]
    assert res_zz["effective_persistence_image_1"][1][3] == 1
    assert sum(res_zz["births_rel_freq"]["alpha_neg"]) == pytest.approx(1.0, abs=1e-9)

    # Single-layer cloud returns valid finite defaults
    res_single = analyze_tda_zigzag([ring16], k_nn=2)
    assert res_single["betti_0"] == [1]
    assert res_single["betti_1"] == [1]
    assert res_single["w1_drift"] == 0.0
    assert res_single["pruned_layers"] == []
    assert res_single["null_control_delta"] == 0.0

