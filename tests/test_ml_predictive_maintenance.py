"""Comprehensive unit tests for M3 predictive maintenance, Bayesian UQ, and learning diagnostics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from etp_measurement.ml import (
    LG_ROOT_CAUSE_CLASSES,
    MAINTENANCE_FEATURES,
    GaussianMixtureEM,
    GaussianProcessDriftRegressor,
    LogSumExpGaussianNB,
    MixtureOfExpertsEM,
    bayesian_reject_decision,
    beta_binomial_posterior,
    compute_bic_aic,
    dirichlet_multinomial_posterior,
    empirical_rademacher_complexity,
    fuse_scalar_sensors,
    generate_etp_maintenance_dataset,
    linear_gaussian_sensor_fusion,
    mutual_information_ranking,
    rho_margin_risk_and_bound,
    run_bayesian_uq_and_diagnostics,
    svm_loo_bound,
    tikhonov_stability_bound,
    train_and_evaluate_maintenance,
    verify_pipeline_leakage,
)


def test_maintenance_dataset_schema_mar_and_determinism() -> None:
    """Verify dataset generator produces 12 features, 4 L&G classes, MAR NaNs, and deterministic output."""
    ds1 = generate_etp_maintenance_dataset(seed=42, n_samples=400, imbalance_ratio=0.12)
    ds2 = generate_etp_maintenance_dataset(seed=42, n_samples=400, imbalance_ratio=0.12)

    assert len(MAINTENANCE_FEATURES) == 12
    assert len(LG_ROOT_CAUSE_CLASSES) == 4
    assert ds1["X"].shape == (400, 12)
    assert ds1["y_maint"].shape == (400,)
    assert ds1["y_lg"].shape == (400,)
    assert int(np.sum(ds1["y_maint"] == 1)) == int(round(400 * 0.12))
    assert set(np.unique(ds1["y_lg"]).tolist()) == {0, 1, 2, 3}
    assert int(np.sum(np.isnan(ds1["X"]))) >= 2
    assert np.array_equal(ds1["X"], ds2["X"], equal_nan=True)
    assert np.array_equal(ds1["y_lg"], ds2["y_lg"])


def test_train_and_evaluate_maintenance_leakage_free_and_deterministic() -> None:
    """Verify leakage-free pipeline, continuous ROC-AUC, L&G attribution, JSON finiteness, and determinism."""
    rep1 = train_and_evaluate_maintenance(seed=42, n_samples=600, imbalance_ratio=0.12)
    rep2 = train_and_evaluate_maintenance(seed=42, n_samples=600, imbalance_ratio=0.12)

    serialized = json.dumps(rep1, allow_nan=False)
    assert len(serialized) > 100

    assert rep1["leakage_verified"] is True
    assert all(rep1["leakage_checks"].values())
    assert rep1["roc_auc"] >= 0.80
    assert rep1["macro_f1"] >= 0.65
    assert rep1["weighted_f1"] >= 0.80
    assert rep1["pr_auc"] >= 0.55
    assert rep1["decision_tree_metrics"]["roc_auc"] >= 0.70
    assert rep1["lg_attribution_metrics"]["accuracy"] >= 0.75
    assert len(rep1["lg_attribution_metrics"]["confusion_matrix"]) == 4
    assert len(rep1["feature_importances"]) == 12
    assert math.isclose(sum(rep1["feature_importances"].values()), 1.0, rel_tol=1e-6, abs_tol=1e-6)

    # Exact reproducibility across repeated calls
    assert rep1["roc_auc"] == rep2["roc_auc"]
    assert rep1["macro_f1"] == rep2["macro_f1"]
    assert rep1["weighted_f1"] == rep2["weighted_f1"]
    assert rep1["confusion_matrix"] == rep2["confusion_matrix"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": True, "n_samples": 300, "imbalance_ratio": 0.12},
        {"seed": 42, "n_samples": 300.0, "imbalance_ratio": 0.12},
        {"seed": 42, "n_samples": 39, "imbalance_ratio": 0.15},
        {"seed": 42, "n_samples": 300, "imbalance_ratio": 0.0},
        {"seed": 42, "n_samples": 300, "imbalance_ratio": 0.95},
        {"seed": 42, "n_samples": 300, "imbalance_ratio": float("nan")},
        {"seed": 42, "n_samples": 300, "imbalance_ratio": True},
        {"seed": 42, "n_samples": 100, "imbalance_ratio": 0.03},  # n_pos=3 < 6
    ],
)
def test_maintenance_validation_rejects_invalid_inputs(kwargs: dict[str, object]) -> None:
    """Reject boolean, non-finite, out-of-range imbalance, or tiny sample counts."""
    with pytest.raises(ValueError):
        train_and_evaluate_maintenance(**kwargs)  # type: ignore[arg-type]


def test_maintenance_minimum_valid_sample_size_fallback() -> None:
    """Confirm minimum valid sample configuration (n_samples=40, n_pos=6) completes without CV crash."""
    rep = train_and_evaluate_maintenance(seed=7, n_samples=40, imbalance_ratio=0.15)
    json.dumps(rep, allow_nan=False)
    assert rep["leakage_verified"] is True
    assert 0.0 <= rep["roc_auc"] <= 1.0


def test_conjugate_beta_and_dirichlet_posteriors() -> None:
    """Verify Beta-Binomial sequential vs batch invariance, Laplace succession, and Dirichlet moments."""
    batch = beta_binomial_posterior(successes=8, trials=20, a=2.0, b=3.0)
    step1 = beta_binomial_posterior(successes=3, trials=8, a=2.0, b=3.0)
    step2 = beta_binomial_posterior(successes=5, trials=12, a=step1["a_post"], b=step1["b_post"])

    assert math.isclose(batch["a_post"], step2["a_post"])
    assert math.isclose(batch["b_post"], step2["b_post"])
    assert math.isclose(batch["posterior_mean"], step2["posterior_mean"])
    assert math.isclose(batch["laplace_succession"], 9.0 / 22.0)
    lo, hi = batch["credible_interval"]
    assert 0.0 < lo < batch["posterior_mean"] < hi < 1.0

    dm = dirichlet_multinomial_posterior(counts=[40, 5, 3, 2])
    assert math.isclose(sum(dm["posterior_mean"]), 1.0, abs_tol=1e-12)
    assert dm["posterior_mean"][0] > dm["posterior_mean"][1] > dm["posterior_mean"][3]
    assert math.isfinite(dm["log_marginal_likelihood"])


def test_logsumexp_nb_mar_constant_column_and_mi_ranking() -> None:
    """Verify 500-dim log-sum-exp stability, zero-variance guard, MAR marginalization, and MI ordering."""
    rng = np.random.default_rng(123)
    n = 80
    d = 500
    X = rng.normal(0.0, 1.0, size=(n, d))
    y = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    X[y == 1, 0] += 3.0
    X[:, 1] = 7.5  # Constant zero-variance column

    nb = LogSumExpGaussianNB().fit(X, y)
    X_test = np.array(
        [
            X[0],
            X[40],
        ],
        dtype=np.float64,
    )
    # Inject MAR NaN into test query
    X_test[0, 5:15] = np.nan
    X_test[1, 100:120] = np.nan
    probs = nb.predict_proba(X_test)
    assert np.all(np.isfinite(probs))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-10)
    assert probs[0, 0] > 0.7 and probs[1, 1] > 0.7

    mi = mutual_information_ranking(X[:, :5], y, feature_names=["signal", "const", "n2", "n3", "n4"])
    assert mi[0]["feature"] == "signal"
    assert mi[0]["mi_bits"] > 0.4
    const_entry = next(item for item in mi if item["feature"] == "const")
    assert const_entry["mi_bits"] == 0.0


def test_linear_gaussian_sensor_fusion_reduces_variance() -> None:
    """Verify inverse-variance scalar and MVN sensor fusion strictly reduces posterior variance."""
    scalar = fuse_scalar_sensors(readings=[78.10, 78.20], variances=[0.04, 0.01])
    # Precision = 25 + 100 = 125 => var = 0.008 < min(0.04, 0.01)
    assert math.isclose(scalar["fused_variance"], 1.0 / 125.0, abs_tol=1e-12)
    assert math.isclose(scalar["fused_mean"], (25 * 78.10 + 100 * 78.20) / 125.0, abs_tol=1e-10)
    assert scalar["fused_variance"] < 0.01

    mvn = linear_gaussian_sensor_fusion(
        observations=[[10.0, 20.0], [10.4, 19.6]],
        prior_mean=[0.0, 0.0],
        prior_cov=[[100.0, 0.0], [0.0, 100.0]],
        observation_matrices=[[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]],
        sensor_covs=[[[0.2, 0.0], [0.0, 0.2]], [[0.2, 0.0], [0.0, 0.2]]],
    )
    assert mvn["posterior_cov"][0][0] < 0.1
    assert abs(mvn["posterior_mean"][0] - 10.2) < 0.05


@pytest.mark.parametrize(
    "kernel,kwargs",
    [
        ("rbf", {}),
        ("matern", {"nu": 0.5}),
        ("matern", {"nu": 1.5}),
        ("matern", {"nu": 2.5}),
        ("matern", {"nu": 2.0}),
        ("ard", {"length_scale": [0.8, 1.5]}),
    ],
)
def test_gp_kernels_collocated_jitter_and_ood_uncertainty(kernel: str, kwargs: dict[str, object]) -> None:
    """Verify GP RBF/Matérn/ARD kernels handle collocated points and grow uncertainty far OOD."""
    X = np.array([[1.0, 1.0]] * 6 + [[-1.0, -1.0]] * 6, dtype=np.float64)
    y = np.array([1.0] * 6 + [0.0] * 6, dtype=np.float64)
    gp = GaussianProcessDriftRegressor(kernel=kernel, **kwargs).fit(X, y)  # type: ignore[arg-type]

    mean, std = gp.predict([[1.0, 1.0], [0.0, 0.0], [25.0, -25.0]])
    assert np.all(np.isfinite(mean))
    assert np.all(std > 0.0)
    assert std[2] > std[0]
    assert mean[0] > mean[1]


def test_gmm_and_moe_em_monotone_free_energy() -> None:
    """Verify variational free energy is strictly monotone non-decreasing for GMM EM and MoE EM."""
    rng = np.random.default_rng(19)
    X = np.vstack([rng.normal(-2.0, 0.4, size=(20, 3)), rng.normal(2.0, 0.4, size=(20, 3))])
    gmm = GaussianMixtureEM(n_components=2, max_iter=20, reg_covar=1e-2, seed=19).fit(X)
    trace = gmm.free_energy_trace_
    assert len(trace) >= 2
    assert all(trace[i + 1] >= trace[i] - 1e-10 for i in range(len(trace) - 1))

    # MoE regression test
    y_reg = np.where(X[:, 0] < 0, -1.5 * X[:, 0] + 1.0, 2.0 * X[:, 0] - 0.5)
    moe = MixtureOfExpertsEM(n_experts=2, max_iter=15, seed=19).fit(X, y_reg)
    moe_trace = moe.free_energy_trace_
    assert len(moe_trace) >= 2
    assert all(moe_trace[i + 1] >= moe_trace[i] - 1e-9 for i in range(len(moe_trace) - 1))
    pred_m, pred_v = moe.predict(X[:4])
    assert pred_m.shape == (4,) and np.all(pred_v > 0.0)


def test_chow_bayesian_reject_decision_rule() -> None:
    """Verify Chow's exact Bayes rule max_prob < 1.0 - reject_cost_ratio and domain errors."""
    probs = [[0.90, 0.10], [0.70, 0.30], [0.55, 0.45]]
    # At cost ratio 0.35, threshold = 0.65 => only index 2 (0.55 < 0.65) is rejected
    r35 = bayesian_reject_decision(probs, reject_cost_ratio=0.35)
    assert r35["rejected_indices"] == [2]
    assert math.isclose(r35["threshold"], 0.65)

    # At cost ratio 0.20, threshold = 0.80 => indices 1 and 2 are rejected (cheaper rejection)
    r20 = bayesian_reject_decision(probs, reject_cost_ratio=0.20)
    assert r20["rejected_indices"] == [1, 2]

    # At cost ratio 0.50 (maximum for binary), threshold = 0.50 => none rejected here
    r50 = bayesian_reject_decision(probs, reject_cost_ratio=0.50)
    assert r50["rejected_indices"] == []

    # At cost ratio 0.0 (free rejection), all uncertain points (< 1.0) are rejected
    r00 = bayesian_reject_decision(probs, reject_cost_ratio=0.0)
    assert r00["rejected_indices"] == [0, 1, 2]

    with pytest.raises(ValueError):
        bayesian_reject_decision(probs, reject_cost_ratio=-0.01)
    with pytest.raises(ValueError):
        bayesian_reject_decision(probs, reject_cost_ratio=0.51)
    with pytest.raises(ValueError):
        bayesian_reject_decision(probs, reject_cost_ratio=True)  # type: ignore[arg-type]


def test_statistical_learning_diagnostics_bounds() -> None:
    """Verify Rademacher <= trace bound, Tikhonov 1/m decay, SVM LOO, margin bound, and BIC/AIC."""
    rng = np.random.default_rng(303)
    X80 = np.vstack([rng.normal(-1.5, 0.4, size=(40, 4)), rng.normal(1.5, 0.4, size=(40, 4))])
    y80 = np.array([0] * 40 + [1] * 40, dtype=np.int64)

    rad = empirical_rademacher_complexity(X80, n_mc=256, weight_bound=1.0, bias_bound=0.0, seed=42)
    assert 0.0 < rad["rademacher_mc"] <= rad["analytical_trace_bound"] + 1e-12
    assert rad["analytical_trace_bound"] <= rad["analytical_norm_bound"] + 1e-12

    t80 = tikhonov_stability_bound(80, reg_lambda=0.05, lipschitz_rho=2.0)
    t240 = tikhonov_stability_bound(240, reg_lambda=0.05, lipschitz_rho=2.0)
    assert math.isclose(t80 / t240, 3.0, rel_tol=1e-12)

    svm_res = svm_loo_bound(X80, y80, C=1.0, kernel="rbf")
    assert 0.0 < svm_res["loo_bound"] <= 1.0

    margin = rho_margin_risk_and_bound(y80, np.where(y80 == 1, 1.5, -1.5), rad["rademacher_mc"], rho_c=1.0)
    assert margin["empirical_margin_risk"] == 0.0
    assert margin["margin_bound"] > margin["empirical_01_risk"]

    scores = compute_bic_aic(log_likelihood=-120.0, num_params=10, n_samples=100)
    assert scores["bic"] < scores["aic"]  # Stronger log(n)/2 penalty when n >= 8


def test_run_bayesian_uq_and_diagnostics_integrated_and_validation() -> None:
    """Verify integrated UQ/diagnostics output keys, JSON finiteness, OOD std growth, and input guards."""
    rng = np.random.default_rng(77)
    X = np.vstack([rng.normal(-2.0, 0.35, size=(30, 3)), rng.normal(2.0, 0.35, size=(30, 3))])
    y = [0] * 30 + [1] * 30
    queries = [[-2.0, -2.0, -2.0], [0.0, 0.0, 0.0], [30.0, -30.0, 30.0]]

    rep = run_bayesian_uq_and_diagnostics(X, y, query_points=queries, reject_cost_ratio=0.35)
    json.dumps(rep, allow_nan=False)
    assert rep["gp_std"][2] > rep["gp_std"][0]
    assert 1 in rep["rejected_indices"]
    assert rep["rademacher_complexity"] > 0.0
    assert rep["tikhonov_stability_bound"] > 0.0
    assert rep["margin_bound"] > 0.0
    assert rep["svm_loo_bound"] > 0.0

    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics([[1.0, float("nan")], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]], [0, 1, 0, 1])
    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [0, 1, 0])  # < 4 rows
    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics([[1.0, 2.0]] * 4, [0, 0, 0, 0])  # single class
    with pytest.raises(ValueError):
        run_bayesian_uq_and_diagnostics(X, y, query_points=[[1.0, 2.0]])  # dim mismatch


def test_moe_em_monotone_free_energy_small_n_and_ill_conditioned() -> None:
    """Verify MixtureOfExpertsEM monotone free energy across 50 small-n seeds, N(0,1), and n=4 edge cases."""
    for seed in range(50):
        rng = np.random.default_rng(seed + 100)
        X_small = rng.normal(size=(12, 2))
        y_small = np.where(X_small[:, 0] < 0, -1.5 * X_small[:, 0] + 1.0, 2.0 * X_small[:, 0] - 0.5)
        moe = MixtureOfExpertsEM(n_experts=3, max_iter=25, reg_alpha=1e-2, seed=seed).fit(X_small, y_small)
        t = moe.free_energy_trace_
        assert len(t) >= 2
        assert min(t[i + 1] - t[i] for i in range(len(t) - 1)) >= -1e-10

    rng_std = np.random.default_rng(42)
    X_std = rng_std.normal(size=(40, 3))
    y_std = np.where(X_std[:, 0] < 0, -1.5 * X_std[:, 0] + 1.0, 2.0 * X_std[:, 0] - 0.5)
    for seed in range(10):
        moe = MixtureOfExpertsEM(n_experts=2, max_iter=25, reg_alpha=1e-2, seed=seed).fit(X_std, y_std)
        t = moe.free_energy_trace_
        assert min(t[i + 1] - t[i] for i in range(len(t) - 1)) >= -1e-10

    edge_cases = [
        (np.array([[1.0, 2.0], [1.0, 2.0], [-1.0, -2.0], [-1.0, -2.0]]), np.array([1.0, 1.1, -1.0, -0.9])),
        (np.ones((4, 3)), np.array([2.0, 2.0, 2.0, 2.0])),
    ]
    for X_edge, y_edge in edge_cases:
        moe = MixtureOfExpertsEM(n_experts=2, max_iter=25, reg_alpha=1e-2, seed=1).fit(X_edge, y_edge)
        t = moe.free_energy_trace_
        assert min(t[i + 1] - t[i] for i in range(len(t) - 1)) >= -1e-10


def test_verify_pipeline_leakage_catches_smote_before_split_at_high_imbalance() -> None:
    """Verify leakage check catches SMOTE-before-split at imbalance_ratio=0.45 while passing honest splits."""
    ds = generate_etp_maintenance_dataset(seed=42, n_samples=400, imbalance_ratio=0.45)
    X_imp = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(ds["X"]))
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_imp, ds["y_maint"])
    idx = np.arange(len(X_res))
    tr_idx, te_idx = train_test_split(idx, test_size=0.25, stratify=y_res, random_state=42)
    pipe = ImbPipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=42)),
        ]
    ).fit(X_res[tr_idx], y_res[tr_idx])

    leaky = verify_pipeline_leakage(
        X_res,
        X_res[tr_idx],
        X_res[te_idx],
        y_res[tr_idx],
        y_res[te_idx],
        tr_idx,
        te_idx,
        pipe,
        expected_imbalance_ratio=0.45,
    )
    assert leaky["leakage_verified"] is False
    assert leaky["checks"]["imbalanced_test_prevalence"] is False

    for n in (40, 400):
        honest = train_and_evaluate_maintenance(seed=42, n_samples=n, imbalance_ratio=0.45)
        assert honest["leakage_verified"] is True


def test_empirical_rademacher_reports_mc_std_error() -> None:
    """Verify empirical_rademacher_complexity reports finite rademacher_mc_std_error across MC draws."""
    X_hi = np.random.default_rng(42).normal(size=(200, 100))
    rad = empirical_rademacher_complexity(X_hi, n_mc=256, seed=1)
    assert "rademacher_mc_std_error" in rad
    assert math.isfinite(rad["rademacher_mc_std_error"])
    assert rad["rademacher_mc_std_error"] > 0.0
    assert rad["rademacher_mc"] <= rad["analytical_trace_bound"] + 3.0 * rad["rademacher_mc_std_error"]

    rad_one = empirical_rademacher_complexity(X_hi[:10, :3], n_mc=1, seed=1)
    assert rad_one["rademacher_mc_std_error"] == 0.0


def test_validation_hardening_gp_reject_fusion_and_margin() -> None:
    """Verify hardened ValueError checks across GP kernels, reject probs, fusion covariances, and margin bools."""
    with pytest.raises(ValueError):
        GaussianProcessDriftRegressor(kernel="rbf", length_scale=[1.0, 2.0])
    with pytest.raises(ValueError):
        GaussianProcessDriftRegressor(kernel="matern", length_scale=np.array([0.5, 1.5]))

    with pytest.raises(ValueError):
        bayesian_reject_decision([[-0.2, 1.2]], reject_cost_ratio=0.35)
    with pytest.raises(ValueError):
        bayesian_reject_decision([[1.1, -0.1]], reject_cost_ratio=0.35)
    with pytest.raises(ValueError):
        bayesian_reject_decision([[0.6, 0.6]], reject_cost_ratio=0.35)

    with pytest.raises(ValueError):
        linear_gaussian_sensor_fusion(
            observations=[[1.0]],
            prior_mean=[0.0],
            prior_cov=[[0.0]],
            observation_matrices=[[[1.0]]],
            sensor_covs=[[[1.0]]],
        )
    with pytest.raises(ValueError):
        linear_gaussian_sensor_fusion(
            observations=[[1.0]],
            prior_mean=[0.0],
            prior_cov=[[1.0]],
            observation_matrices=[[[1.0]]],
            sensor_covs=[[[0.0]]],
        )

    with pytest.raises(ValueError):
        rho_margin_risk_and_bound([True, False], [1.0, -1.0], 0.1)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        rho_margin_risk_and_bound(np.array([True, False]), np.array([1.0, -1.0]), 0.1)
    with pytest.raises(ValueError):
        rho_margin_risk_and_bound([1, 0], [True, False], 0.1)  # type: ignore[list-item]

