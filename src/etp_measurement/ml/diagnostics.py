"""Statistical learning theory diagnostics and Bayesian UQ orchestration.

Implements the generalization and model-selection bounds from Philipp Christian
Petersen's *Mathematics of Machine Learning* and soulmachine's *Machine Learning
Cheat Sheet*:
- Empirical Rademacher complexity ``R_hat_S(H)`` + Proposition 14.1 trace bound
- Tikhonov regularization stability bound ``2 * rho^2 / (lambda * m)`` (Prop. 9.1)
- Support Vector Machine leave-one-out bound ``N_SV / (m + 1)`` (Thm. 11.2)
- ``rho_c``-margin empirical risk & generalization bound (Thm. 12.2 Eq. 60)
- BIC and AIC model-selection criteria (soulmachine Eq. 5.20-5.25)
- Integrated ``run_bayesian_uq_and_diagnostics`` pipeline
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.svm import SVC

from etp_measurement.ml.bayesian_uq import (
    GaussianMixtureEM,
    GaussianProcessDriftRegressor,
    LogSumExpGaussianNB,
    _standardize_with_guard,
    _validate_2d_array,
    _validate_int_no_bool,
    _validate_labels,
    _validate_real_no_bool,
    bayesian_reject_decision,
    beta_binomial_posterior,
    dirichlet_multinomial_posterior,
    fuse_scalar_sensors,
    mutual_information_ranking,
)


def _to_finite_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to native JSON-safe types while rejecting NaN/Inf."""
    if isinstance(obj, dict):
        return {str(k): _to_finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_finite_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_finite_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float encountered during JSON conversion: {val!r}")
        return val
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def empirical_rademacher_complexity(
    X: Sequence[Sequence[float]] | np.ndarray,
    n_mc: int = 1024,
    weight_bound: float = 1.0,
    bias_bound: float = 0.0,
    seed: int = 42,
) -> dict[str, float]:
    """Estimate empirical Rademacher complexity via Monte Carlo Rademacher signs.

    For bounded linear hypotheses ``H = {x -> <w, x> + b : ||w||_2 <= Lambda, |b| <= s}``
    over standardized samples ``X_std`` in ``R^{m x d}``, computes::

        R_hat_S(H) = E_sigma[ (Lambda / m) * ||X_std^T sigma||_2 + (s / m) * |sum_i sigma_i| ]

    alongside Petersen Proposition 14.1 analytical upper bounds ``(Lambda / m) * sqrt(Tr(K)) + s / sqrt(m)``
    and ``(r * Lambda + s) / sqrt(m)``, plus the Monte Carlo standard error ``rademacher_mc_std_error``.

    Note that ``analytical_trace_bound`` upper-bounds the exact expectation ``E_sigma[R_hat_S(H)]``
    via Jensen's inequality; because ``rademacher_mc`` is a finite-``n_mc`` Monte Carlo estimator
    with uncertainty ``rademacher_mc_std_error``, finite-sample MC draws at high dimension ``d``
    can exceed ``analytical_trace_bound`` within ~2 standard errors.
    """
    X_arr = _validate_2d_array(X, "X")
    n_mc_i = _validate_int_no_bool(n_mc, "n_mc")
    lam = _validate_real_no_bool(weight_bound, "weight_bound")
    bias_b = _validate_real_no_bool(bias_bound, "bias_bound")
    seed_i = _validate_int_no_bool(seed, "seed")
    if n_mc_i < 1 or lam <= 0.0 or bias_b < 0.0:
        raise ValueError("n_mc must be >= 1, weight_bound > 0, bias_bound >= 0")

    X_std, _, _ = _standardize_with_guard(X_arr)
    m = X_std.shape[0]
    rng = np.random.default_rng(seed_i)
    # Rademacher signs in {-1, +1} of shape (n_mc, m)
    signs = rng.choice([-1.0, 1.0], size=(n_mc_i, m))
    projected = signs @ X_std
    norms = np.linalg.norm(projected, axis=1)
    bias_terms = np.abs(np.sum(signs, axis=1))
    mc_vals = (lam / m) * norms + (bias_b / m) * bias_terms
    rademacher_mc = float(np.mean(mc_vals))
    rademacher_mc_std_error = float(np.std(mc_vals, ddof=1) / math.sqrt(n_mc_i)) if n_mc_i > 1 else 0.0

    trace_k = float(np.sum(X_std**2))
    analytical_trace_bound = float((lam / m) * math.sqrt(max(trace_k, 0.0)) + bias_b / math.sqrt(m))
    max_row_norm = float(np.max(np.linalg.norm(X_std, axis=1)))
    analytical_norm_bound = float((max_row_norm * lam + bias_b) / math.sqrt(m))

    return {
        "rademacher_mc": rademacher_mc,
        "rademacher_mc_std_error": rademacher_mc_std_error,
        "analytical_trace_bound": analytical_trace_bound,
        "analytical_norm_bound": analytical_norm_bound,
        "n_samples": float(m),
    }


def tikhonov_stability_bound(
    m: int,
    reg_lambda: float = 0.05,
    lipschitz_rho: float = 1.0,
) -> float:
    """Compute Petersen Proposition 9.1 Tikhonov on-average-replace-one stability bound ``2 * rho^2 / (lambda * m)``."""
    m_i = _validate_int_no_bool(m, "m")
    lam = _validate_real_no_bool(reg_lambda, "reg_lambda")
    rho = _validate_real_no_bool(lipschitz_rho, "lipschitz_rho")
    if m_i < 1 or lam <= 0.0 or rho <= 0.0:
        raise ValueError("Require m >= 1, reg_lambda > 0, lipschitz_rho > 0")
    return float((2.0 * (rho**2)) / (lam * float(m_i)))


def svm_loo_bound(
    X: Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    C: float = 1.0,
    kernel: str = "rbf",
) -> dict[str, Any]:
    """Compute Petersen Theorem 11.2 SVM leave-one-out error bound ``N_SV / (m + 1)``."""
    X_arr = _validate_2d_array(X, "X")
    y_arr = _validate_labels(y, X_arr.shape[0])
    c_val = _validate_real_no_bool(C, "C")
    if c_val <= 0.0:
        raise ValueError("C must be > 0")

    X_std, _, _ = _standardize_with_guard(X_arr)
    svc = SVC(C=c_val, kernel=kernel)
    svc.fit(X_std, y_arr)
    n_sv = int(np.sum(svc.n_support_))
    m = X_std.shape[0]
    return {
        "loo_bound": float(n_sv / float(m + 1)),
        "n_support_vectors": n_sv,
        "n_samples": int(m),
        "support_ratio": float(n_sv / float(m)),
    }


def _validate_1d_real_array_no_bool(data: Any, name: str) -> np.ndarray:
    """Validate and convert ``data`` into a finite non-empty 1D ``float64`` array, rejecting booleans."""
    if data is None or isinstance(data, (str, bytes, bool, np.bool_)):
        raise ValueError(f"{name} must be a non-empty 1D numeric sequence")
    if isinstance(data, np.ndarray):
        if data.dtype == np.bool_:
            raise ValueError(f"{name} must not have boolean dtype")
        arr = np.asarray(data, dtype=np.float64)
    else:
        items = list(data)
        if not items:
            raise ValueError(f"{name} must be non-empty")
        for item in items:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must contain real numeric values (got {type(item).__name__})")
        arr = np.asarray(items, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def rho_margin_risk_and_bound(
    y_true: Sequence[int] | np.ndarray,
    decision_scores: Sequence[float] | np.ndarray,
    rademacher_hat: float,
    rho_c: float = 1.0,
    delta: float = 0.05,
) -> dict[str, float]:
    """Compute empirical ``rho_c``-margin risk and Petersen Theorem 12.2 Eq. 60 generalization bound.

    Supports either binary labels in ``{-1, +1}`` / ``{0, 1}`` with signed decision scores
    ``f(x)``, or pre-signed multi-class margin values when ``y_true`` is passed as ``+1``
    for all samples. Computes ramp loss ``Phi_{rho_c}(z) = min(1, max(1 - z / rho_c, 0))``
    and the bound::

        R(h) <= R_hat_{S, rho_c}(h) + (2 / rho_c) * R_hat_S(H) + 3 * sqrt(ln(2 / delta) / (2 * m))
    """
    y_arr = _validate_1d_real_array_no_bool(y_true, "y_true")
    scores = _validate_1d_real_array_no_bool(decision_scores, "decision_scores")
    rad = _validate_real_no_bool(rademacher_hat, "rademacher_hat")
    rho = _validate_real_no_bool(rho_c, "rho_c")
    delta_f = _validate_real_no_bool(delta, "delta")

    if y_arr.shape[0] != scores.shape[0]:
        raise ValueError("y_true and decision_scores must be non-empty 1D arrays of equal length")
    if rad < 0.0 or rho <= 0.0 or not (0.0 < delta_f < 1.0):
        raise ValueError("Require rademacher_hat >= 0, rho_c > 0, 0 < delta < 1")

    uniq = set(np.unique(y_arr).tolist())
    if uniq == {0.0, 1.0} or uniq == {0.0}:
        y_signed = np.where(y_arr > 0.5, 1.0, -1.0)
    elif uniq.issubset({-1.0, 1.0}):
        y_signed = y_arr
    else:
        raise ValueError("y_true must be binary labels in {0, 1} or {-1, +1}")

    margins = y_signed * scores
    ramp_losses = np.minimum(1.0, np.maximum(1.0 - margins / rho, 0.0))
    emp_01 = float(np.mean(margins <= 0.0))
    emp_margin_risk = float(np.mean(ramp_losses))

    m = float(y_arr.shape[0])
    rad_term = (2.0 / rho) * rad
    conc_term = 3.0 * math.sqrt(math.log(2.0 / delta_f) / (2.0 * m))
    margin_bound = emp_margin_risk + rad_term + conc_term

    return {
        "empirical_01_risk": emp_01,
        "empirical_margin_risk": emp_margin_risk,
        "rademacher_penalty": float(rad_term),
        "concentration_penalty": float(conc_term),
        "margin_bound": float(margin_bound),
    }


def compute_bic_aic(
    log_likelihood: float,
    num_params: int,
    n_samples: int,
) -> dict[str, float]:
    """Compute soulmachine Eq. 5.20-5.25 BIC and AIC model-selection scores."""
    ll = _validate_real_no_bool(log_likelihood, "log_likelihood")
    k_params = _validate_int_no_bool(num_params, "num_params")
    n_i = _validate_int_no_bool(n_samples, "n_samples")
    if k_params < 0 or n_i < 1:
        raise ValueError("Require num_params >= 0 and n_samples >= 1")

    bic = ll - 0.5 * float(k_params) * math.log(float(n_i))
    aic = ll - float(k_params)
    return {
        "bic": float(bic),
        "aic": float(aic),
        "bic_cost": float(-2.0 * bic),
        "aic_cost": float(-2.0 * aic),
    }


def run_bayesian_uq_and_diagnostics(
    X: Sequence[Sequence[float]],
    y: Sequence[int],
    query_points: Sequence[Sequence[float]] | None = None,
    reject_cost_ratio: float = 0.35,
    kernel: str = "rbf",
    reg_lambda: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Run integrated Bayesian UQ, GP drift, EM mixture, Chow reject, and generalization diagnostics.

    Validates all inputs strictly (rejecting booleans, NaN/Inf, ``len(X) < 4``,
    ``< 2`` classes, dimension mismatches, and out-of-range ``reject_cost_ratio``),
    fits GP drift regression, log-sum-exp Gaussian NB, MAP-regularized GMM EM,
    Chow's Bayesian reject option, conjugate posteriors, MI ranking, scalar sensor
    fusion, and statistical learning bounds, returning a finite JSON-serializable dict.
    """
    X_arr = _validate_2d_array(X, "X", min_rows=4)
    y_arr = _validate_labels(y, X_arr.shape[0])
    lam = _validate_real_no_bool(reg_lambda, "reg_lambda")
    seed_i = _validate_int_no_bool(seed, "seed")
    if lam <= 0.0:
        raise ValueError("reg_lambda must be > 0")

    if query_points is None:
        Xq_arr = X_arr.copy()
    else:
        Xq_arr = _validate_2d_array(query_points, "query_points", expected_cols=X_arr.shape[1], min_rows=1)

    classes = np.unique(y_arr)
    n_classes = int(classes.shape[0])

    # 1. Calibrated posterior probabilities via LogSumExp Gaussian NB (regularized variance)
    nb = LogSumExpGaussianNB(var_smoothing=0.25, dirichlet_alpha=1.0).fit(X_arr, y_arr)
    nb_log_probs = nb.predict_log_proba(Xq_arr)

    # 2. Gaussian Process drift regression with collocated-point jitter & OOD std growth
    gp = GaussianProcessDriftRegressor(kernel=kernel, length_scale=1.0, signal_var=1.0, noise_var=1e-2)
    gp.fit(X_arr, y_arr.astype(np.float64))
    gp_mean, gp_std = gp.predict(Xq_arr, return_std=True)

    # Bishop-style probit epistemic tempering over GP latent variance & Chow reject option
    latent_var = np.maximum(gp_std**2 - (gp.noise_var + gp.used_jitter_), 0.0)
    epistemic_scale = 1.0 / np.sqrt(1.0 + math.pi * latent_var)[:, None]
    tempered_log_probs = nb_log_probs * epistemic_scale
    tempered_log_probs = tempered_log_probs - logsumexp(tempered_log_probs, axis=1, keepdims=True)
    post_probs = np.exp(tempered_log_probs)
    reject_info = bayesian_reject_decision(post_probs, reject_cost_ratio=reject_cost_ratio)

    # 3. GMM EM over standardized features with guaranteed monotone free energy
    X_std, _, _ = _standardize_with_guard(X_arr)
    n_comp = min(max(2, n_classes), X_std.shape[0])
    gmm = GaussianMixtureEM(n_components=n_comp, max_iter=30, tol=1e-7, reg_covar=1e-2, seed=seed_i).fit(X_std)
    d = X_std.shape[1]
    n_gmm_params = (n_comp - 1) + n_comp * d + n_comp * (d * (d + 1) // 2)
    bic_aic = compute_bic_aic(gmm.log_likelihood_, n_gmm_params, X_std.shape[0])

    # 4. Conjugate posteriors, MI feature ranking, and inverse-variance sensor fusion
    minority_cls = int(classes[-1])
    n_faults = int(np.sum(y_arr == minority_cls))
    beta_post = beta_binomial_posterior(n_faults, int(y_arr.shape[0]), a=1.0, b=1.0)
    cls_counts = [int(np.sum(y_arr == c)) for c in classes.tolist()]
    dir_post = dirichlet_multinomial_posterior(cls_counts)
    mi_rank = mutual_information_ranking(X_arr, y_arr)

    feat_means = [float(v) for v in np.mean(X_arr, axis=0).tolist()]
    feat_vars = [max(float(v), 1e-4) for v in np.var(X_arr, axis=0).tolist()]
    sensor_fusion = fuse_scalar_sensors(feat_means, feat_vars)

    # 5. Statistical learning theory bounds (Rademacher, Tikhonov 1/m, SVM LOO, rho_c margin)
    bias_fallback = 0.05 if np.allclose(X_std, 0.0) else 0.0
    rad_info = empirical_rademacher_complexity(
        X_arr, n_mc=1024, weight_bound=1.0, bias_bound=bias_fallback, seed=seed_i
    )
    # Active standardized RMS radius: exact sqrt(d_active) independent of sample count m
    raw_stds = np.std(X_arr, axis=0)
    active_dims = max(int(np.sum(raw_stds >= 1e-8)), 1)
    rho_lipschitz = math.sqrt(float(active_dims))
    tikhonov_bound = tikhonov_stability_bound(X_arr.shape[0], reg_lambda=lam, lipschitz_rho=rho_lipschitz)

    svm_info = svm_loo_bound(X_arr, y_arr, C=1.0, kernel="rbf")

    # Log-posterior margins on training data for Petersen Theorem 12.2 Eq. 60 bound
    train_log_probs = nb.predict_log_proba(X_arr)
    class_to_idx = {int(c): idx for idx, c in enumerate(nb.classes_.tolist())}
    signed_margins = np.empty(X_arr.shape[0], dtype=np.float64)
    for i in range(X_arr.shape[0]):
        c_idx = class_to_idx[int(y_arr[i])]
        true_lp = float(train_log_probs[i, c_idx])
        other_lp = float(np.max(np.delete(train_log_probs[i], c_idx)))
        signed_margins[i] = true_lp - other_lp

    margin_info = rho_margin_risk_and_bound(
        np.ones(X_arr.shape[0], dtype=np.int64),
        signed_margins,
        rad_info["rademacher_mc"],
        rho_c=1.0,
        delta=0.05,
    )

    output: dict[str, Any] = {
        "gp_mean": [float(v) for v in gp_mean.tolist()],
        "gp_std": [float(v) for v in gp_std.tolist()],
        "gp_log_marginal_likelihood": float(gp.log_marginal_likelihood_),
        "posterior_probs": [[float(v) for v in row] for row in post_probs.tolist()],
        "rejected_indices": reject_info["rejected_indices"],
        "reject_details": reject_info,
        "em_free_energy_trace": [float(v) for v in gmm.free_energy_trace_],
        "rademacher_complexity": float(rad_info["rademacher_mc"]),
        "rademacher_details": rad_info,
        "tikhonov_stability_bound": float(tikhonov_bound),
        "margin_bound": float(margin_info["margin_bound"]),
        "margin_details": margin_info,
        "svm_loo_bound": float(svm_info["loo_bound"]),
        "svm_loo_details": svm_info,
        "bic": float(bic_aic["bic"]),
        "aic": float(bic_aic["aic"]),
        "bic_aic_details": bic_aic,
        "mutual_information": mi_rank,
        "beta_posterior": beta_post,
        "dirichlet_posterior": dir_post,
        "sensor_fusion_demo": sensor_fusion,
    }
    return _to_finite_json(output)
