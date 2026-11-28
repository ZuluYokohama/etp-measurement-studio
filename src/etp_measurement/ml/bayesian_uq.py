"""Bayesian uncertainty quantification, sensor fusion, GP drift, EM mixtures, and Chow reject option.

Implements the probabilistic and kernel modeling methods from soulmachine's
*Machine Learning Cheat Sheet*:
- Beta-Binomial & Dirichlet-Multinomial conjugate posteriors with Laplace smoothing
- Log-sum-exp Gaussian Naive Bayes with MAR missing-feature marginalization & MI ranking
- Cholesky inverse-variance linear Gaussian sensor fusion
- Gaussian Process drift regression (RBF, Matérn, ARD) with escalating PSD Cholesky jitter
- Gaussian Mixture & Mixture-of-Experts EM with guaranteed monotone variational free energy
- Chow's Bayes-optimal reject decision rule (``max_prob < 1.0 - reject_cost_ratio``)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import betaln, gamma, gammaln, kv, logsumexp
from scipy.stats import beta as beta_dist


def _validate_real_no_bool(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite, non-boolean real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__})")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return out


def _validate_int_no_bool(value: Any, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__})")
    return int(value)


def _validate_1d_real_array(data: Any, name: str, expected_len: int) -> np.ndarray:
    """Validate a 1D finite real numeric sequence/array of length ``expected_len``, rejecting booleans and None."""
    if data is None or isinstance(data, (str, bytes)):
        raise ValueError(f"{name} must be a 1D numeric sequence")
    if isinstance(data, np.ndarray):
        if data.dtype == np.bool_:
            raise ValueError(f"{name} must not have boolean dtype")
        if data.dtype == object or not np.issubdtype(data.dtype, np.number) or np.issubdtype(data.dtype, np.complexfloating):
            items = data.tolist()
        else:
            arr = np.asarray(data, dtype=np.float64)
            if arr.ndim != 1 or arr.shape[0] != expected_len:
                raise ValueError(f"{name} must be 1D with same length as X")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains NaN or Inf")
            return arr
    else:
        items = list(data)
    vals = [_validate_real_no_bool(v, f"{name}[{i}]") for i, v in enumerate(items)]
    arr = np.asarray(vals, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"{name} must be 1D with same length as X")
    return arr


def _validate_2d_array(data: Any, name: str, expected_cols: int | None = None, min_rows: int = 1) -> np.ndarray:
    """Validate and convert ``data`` into a finite 2D ``float64`` array, rejecting booleans."""
    if data is None:
        raise ValueError(f"{name} must not be None")
    if isinstance(data, np.ndarray):
        if data.dtype == np.bool_:
            raise ValueError(f"{name} must not have boolean dtype")
        arr = data
    else:
        rows = list(data)
        if not rows:
            raise ValueError(f"{name} must be non-empty")
        for row in rows:
            if isinstance(row, (str, bytes, bool)):
                raise ValueError(f"{name} must be a 2D numeric sequence")
            for cell in row:
                if isinstance(cell, bool):
                    raise ValueError(f"{name} must not contain boolean values")
        arr = np.asarray(rows, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (got ndim={arr.ndim})")
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape[0] < min_rows or arr.shape[1] < 1:
        raise ValueError(f"{name} shape {arr.shape} is invalid (require rows >= {min_rows}, cols >= 1)")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise ValueError(f"{name} feature count {arr.shape[1]} != expected {expected_cols}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")
    return arr


def _validate_2d_array_allow_nan(data: Any, name: str, expected_cols: int | None = None) -> np.ndarray:
    """Validate a 2D numeric array for MAR-capable prediction (allows NaN, forbids Inf/bool)."""
    if data is None:
        raise ValueError(f"{name} must not be None")
    if isinstance(data, np.ndarray):
        if data.dtype == np.bool_:
            raise ValueError(f"{name} must not have boolean dtype")
        arr = np.asarray(data, dtype=np.float64)
    else:
        rows = list(data)
        if not rows:
            raise ValueError(f"{name} must be non-empty")
        for row in rows:
            for cell in row:
                if isinstance(cell, bool):
                    raise ValueError(f"{name} must not contain boolean values")
        arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D array")
    if expected_cols is not None and arr.shape[1] != expected_cols:
        raise ValueError(f"{name} feature count {arr.shape[1]} != expected {expected_cols}")
    if np.any(np.isinf(arr)):
        raise ValueError(f"{name} must not contain Inf values")
    return arr


def _validate_labels(y: Any, expected_len: int) -> np.ndarray:
    """Validate 1D integer class labels and verify at least 2 distinct classes."""
    if y is None:
        raise ValueError("y must not be None")
    if isinstance(y, np.ndarray):
        if y.dtype == np.bool_ or not np.issubdtype(y.dtype, np.integer):
            raise ValueError("y must contain non-boolean integer class labels")
        arr = y.astype(np.int64, copy=False)
    else:
        items = list(y)
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"y must contain integer labels (got {type(item).__name__})")
        arr = np.asarray(items, dtype=np.int64)

    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise ValueError(f"y length {arr.shape[0] if arr.ndim == 1 else arr.shape} != X length {expected_len}")
    if np.unique(arr).size < 2:
        raise ValueError("y must contain at least 2 distinct classes")
    return arr


def _standardize_with_guard(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center and scale ``X`` with a zero-variance guard (constant columns use scale=1.0)."""
    mean = np.mean(X, axis=0)
    raw_std = np.std(X, axis=0)
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(raw_std))):
        raise ValueError("Feature mean or standard deviation overflowed to non-finite value")
    std = np.where(raw_std < 1e-8, 1.0, raw_std)
    out = (X - mean) / std
    if not np.all(np.isfinite(out)):
        raise ValueError("Standardized features contain non-finite values")
    return out, mean, std


def beta_binomial_posterior(
    successes: int,
    trials: int,
    a: float = 1.0,
    b: float = 1.0,
    credible_level: float = 0.95,
) -> dict[str, Any]:
    """Compute exact Beta-Binomial conjugate posterior, Laplace succession, and credible interval."""
    n1 = _validate_int_no_bool(successes, "successes")
    n = _validate_int_no_bool(trials, "trials")
    a_f = _validate_real_no_bool(a, "a")
    b_f = _validate_real_no_bool(b, "b")
    level = _validate_real_no_bool(credible_level, "credible_level")

    if n < 0 or n1 < 0 or n1 > n:
        raise ValueError(f"Require 0 <= successes <= trials and trials >= 0 (got {n1}, {n})")
    if a_f <= 0.0 or b_f <= 0.0:
        raise ValueError(f"Prior parameters a and b must be > 0 (got {a_f}, {b_f})")
    if not (0.0 < level < 1.0):
        raise ValueError(f"credible_level must be in (0, 1) (got {level})")

    n0 = n - n1
    a_post = a_f + n1
    b_post = b_f + n0
    total = a_post + b_post
    mean = a_post / total

    if a_post > 1.0 and b_post > 1.0:
        mode = (a_post - 1.0) / (total - 2.0)
    elif a_post <= 1.0 and b_post > 1.0:
        mode = 0.0
    elif a_post > 1.0 and b_post <= 1.0:
        mode = 1.0
    else:
        mode = mean

    variance = (a_post * b_post) / ((total**2) * (total + 1.0))
    laplace_succession = (n1 + 1.0) / (n + 2.0)
    tail = 0.5 * (1.0 - level)
    ci_low = float(beta_dist.ppf(tail, a_post, b_post))
    ci_high = float(beta_dist.ppf(1.0 - tail, a_post, b_post))
    log_marg = float(
        gammaln(n + 1.0)
        - gammaln(n1 + 1.0)
        - gammaln(n0 + 1.0)
        + betaln(a_post, b_post)
        - betaln(a_f, b_f)
    )

    return {
        "a_post": float(a_post),
        "b_post": float(b_post),
        "posterior_mean": float(mean),
        "posterior_mode": float(mode),
        "posterior_variance": float(variance),
        "laplace_succession": float(laplace_succession),
        "credible_interval": [ci_low, ci_high],
        "log_marginal_likelihood": log_marg,
    }


def dirichlet_multinomial_posterior(
    counts: Sequence[int],
    alpha: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute exact Dirichlet-Multinomial conjugate posterior and marginal log-likelihood."""
    counts_list = [_validate_int_no_bool(c, "counts[i]") for c in counts]
    if not counts_list:
        raise ValueError("counts must be non-empty")
    if any(c < 0 for c in counts_list):
        raise ValueError("counts must be non-negative")

    counts_arr = np.asarray(counts_list, dtype=np.float64)
    k = len(counts_list)
    if alpha is None:
        alpha_arr = np.ones(k, dtype=np.float64)
    else:
        alpha_list = [_validate_real_no_bool(a_val, "alpha[i]") for a_val in alpha]
        if len(alpha_list) != k:
            raise ValueError(f"alpha length {len(alpha_list)} != counts length {k}")
        if any(a_val <= 0.0 for a_val in alpha_list):
            raise ValueError("All alpha entries must be > 0")
        alpha_arr = np.asarray(alpha_list, dtype=np.float64)

    alpha_post = alpha_arr + counts_arr
    alpha_0 = float(np.sum(alpha_post))
    mean = alpha_post / alpha_0
    variance = (alpha_post * (alpha_0 - alpha_post)) / ((alpha_0**2) * (alpha_0 + 1.0))

    n_total = float(np.sum(counts_arr))
    alpha_prior_sum = float(np.sum(alpha_arr))
    log_marg = float(
        gammaln(n_total + 1.0)
        - np.sum(gammaln(counts_arr + 1.0))
        + gammaln(alpha_prior_sum)
        - gammaln(alpha_prior_sum + n_total)
        + np.sum(gammaln(alpha_post) - gammaln(alpha_arr))
    )

    return {
        "alpha_post": [float(v) for v in alpha_post.tolist()],
        "posterior_mean": [float(v) for v in mean.tolist()],
        "posterior_variance": [float(v) for v in variance.tolist()],
        "log_marginal_likelihood": log_marg,
    }


class LogSumExpGaussianNB:
    """Gaussian Naive Bayes with log-sum-exp normalization, Dirichlet priors, and MAR marginalization."""

    def __init__(self, var_smoothing: float = 1e-4, dirichlet_alpha: float = 1.0) -> None:
        """Initialize smoothing and Dirichlet class-prior pseudo-count parameters."""
        self.var_smoothing = _validate_real_no_bool(var_smoothing, "var_smoothing")
        self.dirichlet_alpha = _validate_real_no_bool(dirichlet_alpha, "dirichlet_alpha")
        if self.var_smoothing < 0.0:
            raise ValueError("var_smoothing must be >= 0")
        if self.dirichlet_alpha <= 0.0:
            raise ValueError("dirichlet_alpha must be > 0")
        self.classes_: np.ndarray = np.empty(0, dtype=np.int64)
        self.class_log_prior_: np.ndarray = np.empty(0, dtype=np.float64)
        self.theta_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.var_: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def fit(self, X: Sequence[Sequence[float]] | np.ndarray, y: Sequence[int] | np.ndarray) -> LogSumExpGaussianNB:
        """Fit class priors and per-class Gaussian feature means and floored variances."""
        X_arr = _validate_2d_array_allow_nan(X, "X")
        y_arr = _validate_labels(y, X_arr.shape[0])
        classes = np.unique(y_arr)
        n_classes = classes.shape[0]
        n_features = X_arr.shape[1]

        has_finite = np.any(np.isfinite(X_arr), axis=0)
        global_var = np.full(n_features, 1.0, dtype=np.float64)
        global_mean = np.zeros(n_features, dtype=np.float64)
        if np.any(has_finite):
            global_mean[has_finite] = np.nanmean(X_arr[:, has_finite], axis=0)
            global_var[has_finite] = np.nanvar(X_arr[:, has_finite], axis=0)
            if not (np.all(np.isfinite(global_mean[has_finite])) and np.all(np.isfinite(global_var[has_finite]))):
                raise ValueError("Feature statistics overflowed to non-finite value in LogSumExpGaussianNB")
        max_global_var = float(np.max(global_var)) if global_var.size > 0 else 1.0
        var_floor = max(self.var_smoothing * max(max_global_var, 1.0), 1e-6)
        if not math.isfinite(var_floor):
            raise ValueError("Variance floor overflowed to non-finite value in LogSumExpGaussianNB")

        theta = np.empty((n_classes, n_features), dtype=np.float64)
        var = np.empty((n_classes, n_features), dtype=np.float64)
        counts = np.empty(n_classes, dtype=np.float64)

        for idx, cls in enumerate(classes):
            Xc = X_arr[y_arr == cls]
            counts[idx] = float(Xc.shape[0])
            cls_has_finite = np.any(np.isfinite(Xc), axis=0)
            cls_mean = global_mean.copy()
            cls_var = global_var.copy()
            if np.any(cls_has_finite):
                cm = np.nanmean(Xc[:, cls_has_finite], axis=0)
                cv = np.nanvar(Xc[:, cls_has_finite], axis=0)
                if not (np.all(np.isfinite(cm)) and np.all(np.isfinite(cv))):
                    raise ValueError("Class feature statistics overflowed to non-finite value in LogSumExpGaussianNB")
                cls_mean[cls_has_finite] = cm
                cls_var[cls_has_finite] = cv
            theta[idx] = cls_mean
            var[idx] = np.maximum(cls_var, var_floor)

        priors = (counts + self.dirichlet_alpha) / (float(X_arr.shape[0]) + n_classes * self.dirichlet_alpha)
        self.classes_ = classes
        self.class_log_prior_ = np.log(priors)
        self.theta_ = theta
        self.var_ = var
        return self

    def predict_log_proba(self, X: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Compute normalized log posterior probabilities, marginalizing any NaN MAR features."""
        if self.classes_.size == 0:
            raise ValueError("Model must be fitted before prediction")
        X_arr = _validate_2d_array_allow_nan(X, "X", expected_cols=self.theta_.shape[1])

        n_samples = X_arr.shape[0]
        n_classes = self.classes_.shape[0]
        joint_log = np.empty((n_samples, n_classes), dtype=np.float64)

        log_2pi = math.log(2.0 * math.pi)
        for i in range(n_samples):
            row = X_arr[i]
            obs = np.isfinite(row)
            if not np.any(obs):
                joint_log[i] = self.class_log_prior_
                continue
            x_obs = row[obs]
            mean_obs = self.theta_[:, obs]
            var_obs = self.var_[:, obs]
            sq_diff = (x_obs[None, :] - mean_obs) ** 2
            if not np.all(np.isfinite(sq_diff)):
                raise ValueError("Squared feature residual overflowed to non-finite value in LogSumExpGaussianNB")
            ll = -0.5 * np.sum(log_2pi + np.log(var_obs) + sq_diff / var_obs, axis=1)
            joint_log[i] = self.class_log_prior_ + ll

        if not np.all(np.isfinite(joint_log)):
            raise ValueError("Joint log-probabilities overflowed to non-finite value in LogSumExpGaussianNB")
        log_norm = logsumexp(joint_log, axis=1, keepdims=True)
        out = joint_log - log_norm
        if not np.all(np.isfinite(out)):
            raise ValueError("Posterior log-probabilities contain non-finite values in LogSumExpGaussianNB")
        return out

    def predict_proba(self, X: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Compute calibrated class posterior probabilities summing to 1.0 per sample."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Predict MAP class labels for each row in ``X``."""
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]


def mutual_information_ranking(
    X: Sequence[Sequence[float]] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    feature_names: Sequence[str] | None = None,
    n_bins: int = 8,
) -> list[dict[str, Any]]:
    """Rank features by empirical Mutual Information ``I(X_j; Y)`` in bits via quantile binning."""
    X_arr = _validate_2d_array_allow_nan(X, "X")
    y_arr = _validate_labels(y, X_arr.shape[0])
    n_bins_i = _validate_int_no_bool(n_bins, "n_bins")
    if n_bins_i < 2:
        raise ValueError("n_bins must be >= 2")

    n_features = X_arr.shape[1]
    if feature_names is not None:
        if len(feature_names) != n_features:
            raise ValueError(f"feature_names length {len(feature_names)} != {n_features}")
        names = [str(f) for f in feature_names]
    else:
        names = [f"f_{j}" for j in range(n_features)]

    classes, y_inv = np.unique(y_arr, return_inverse=True)
    n_classes = classes.shape[0]
    ranking: list[dict[str, Any]] = []

    for j in range(n_features):
        col = X_arr[:, j]
        valid = np.isfinite(col)
        if np.sum(valid) < 2:
            ranking.append({"feature": names[j], "index": j, "mi_bits": 0.0})
            continue
        col_v = col[valid]
        y_v = y_inv[valid]
        if float(np.ptp(col_v)) < 1e-12:
            ranking.append({"feature": names[j], "index": j, "mi_bits": 0.0})
            continue

        quantiles = np.linspace(0.0, 1.0, n_bins_i + 1)
        edges = np.unique(np.quantile(col_v, quantiles))
        if edges.size <= 2:
            b_idx = (col_v > np.median(col_v)).astype(np.int64)
        else:
            b_idx = np.digitize(col_v, edges[1:-1], right=False)

        n_b = int(np.max(b_idx)) + 1
        joint = np.zeros((n_b, n_classes), dtype=np.float64)
        np.add.at(joint, (b_idx, y_v), 1.0)
        joint /= float(col_v.shape[0])

        px = np.sum(joint, axis=1, keepdims=True)
        py = np.sum(joint, axis=0, keepdims=True)
        nz = joint > 0.0
        denom = (px @ py)[nz]
        mi_bits = float(np.sum(joint[nz] * np.log2(joint[nz] / denom)))
        ranking.append({"feature": names[j], "index": j, "mi_bits": max(0.0, mi_bits)})

    ranking.sort(key=lambda item: (-item["mi_bits"], item["index"]))
    return ranking


def linear_gaussian_sensor_fusion(
    observations: Sequence[Sequence[float] | np.ndarray],
    prior_mean: Sequence[float] | np.ndarray,
    prior_cov: Sequence[Sequence[float] | np.ndarray],
    observation_matrices: Sequence[Sequence[Sequence[float]] | np.ndarray],
    sensor_covs: Sequence[Sequence[Sequence[float]] | np.ndarray],
) -> dict[str, Any]:
    """Fuse multi-sensor linear-Gaussian observations via Cholesky precision updates."""
    mu0 = np.asarray(prior_mean, dtype=np.float64)
    sigma0 = _validate_2d_array(prior_cov, "prior_cov")
    if mu0.ndim != 1 or sigma0.shape != (mu0.shape[0], mu0.shape[0]):
        raise ValueError("prior_mean and prior_cov shapes are incompatible")
    if not np.all(np.isfinite(mu0)):
        raise ValueError("prior_mean contains NaN or Inf")
    if not (len(observations) == len(observation_matrices) == len(sensor_covs) and len(observations) >= 1):
        raise ValueError("observations, observation_matrices, and sensor_covs must have equal non-zero length")

    d = mu0.shape[0]
    try:
        c0 = cho_factor(sigma0, lower=True)
    except LinAlgError as exc:
        raise ValueError("prior_cov must be symmetric positive-definite") from exc
    prec_post = cho_solve(c0, np.eye(d, dtype=np.float64))
    eta_post = cho_solve(c0, mu0)

    for idx, (y_k_raw, W_k_raw, R_k_raw) in enumerate(
        zip(observations, observation_matrices, sensor_covs, strict=True)
    ):
        y_k = np.asarray(y_k_raw, dtype=np.float64)
        W_k = _validate_2d_array(W_k_raw, f"observation_matrices[{idx}]", expected_cols=d)
        R_k = _validate_2d_array(R_k_raw, f"sensor_covs[{idx}]", expected_cols=W_k.shape[0])
        if y_k.ndim != 1 or y_k.shape[0] != W_k.shape[0] or R_k.shape[0] != W_k.shape[0]:
            raise ValueError(f"Sensor {idx} dimensions are inconsistent")
        if not np.all(np.isfinite(y_k)):
            raise ValueError(f"observations[{idx}] contains NaN or Inf")

        try:
            cr = cho_factor(R_k, lower=True)
        except LinAlgError as exc:
            raise ValueError(f"sensor_covs[{idx}] must be symmetric positive-definite") from exc
        r_inv_w = cho_solve(cr, W_k)
        r_inv_y = cho_solve(cr, y_k)
        prec_post = prec_post + W_k.T @ r_inv_w
        eta_post = eta_post + W_k.T @ r_inv_y

    try:
        c_post = cho_factor(prec_post, lower=True)
    except LinAlgError as exc:
        raise ValueError("Posterior precision matrix is not positive-definite") from exc
    post_cov = cho_solve(c_post, np.eye(d, dtype=np.float64))
    post_mean = cho_solve(c_post, eta_post)
    post_cov = 0.5 * (post_cov + post_cov.T)

    return {
        "posterior_mean": [float(v) for v in post_mean.tolist()],
        "posterior_cov": [[float(v) for v in row] for row in post_cov.tolist()],
        "posterior_std": [float(v) for v in np.sqrt(np.maximum(np.diag(post_cov), 1e-15)).tolist()],
    }


def fuse_scalar_sensors(
    readings: Sequence[float],
    variances: Sequence[float],
    prior_mean: float | None = None,
    prior_var: float | None = None,
) -> dict[str, float]:
    """Reconcile redundant scalar metrology sensors via inverse-variance weighting."""
    if len(readings) == 0 or len(readings) != len(variances):
        raise ValueError("readings and variances must be non-empty sequences of equal length")

    vals = [_validate_real_no_bool(r, "readings[i]") for r in readings]
    vars_f = [_validate_real_no_bool(v, "variances[i]") for v in variances]
    if any(v <= 0.0 for v in vars_f):
        raise ValueError("All sensor variances must be > 0")

    prec_sum = 0.0
    weighted_sum = 0.0
    if prior_mean is not None or prior_var is not None:
        if prior_mean is None or prior_var is None:
            raise ValueError("Both prior_mean and prior_var must be provided together")
        pm = _validate_real_no_bool(prior_mean, "prior_mean")
        pv = _validate_real_no_bool(prior_var, "prior_var")
        if pv <= 0.0:
            raise ValueError("prior_var must be > 0")
        prec_sum += 1.0 / pv
        weighted_sum += pm / pv

    for r_val, v_val in zip(vals, vars_f, strict=True):
        tau = 1.0 / v_val
        prec_sum += tau
        weighted_sum += tau * r_val

    post_var = 1.0 / prec_sum
    post_mean = weighted_sum * post_var
    return {
        "fused_mean": float(post_mean),
        "fused_variance": float(post_var),
        "fused_std": float(math.sqrt(post_var)),
        "total_precision": float(prec_sum),
    }


class GaussianProcessDriftRegressor:
    """Exact Gaussian Process regressor for meter-factor drift forecasting with PSD jitter.

    Supports ``rbf``, ``matern`` (exact closed forms for ``nu in {0.5, 1.5, 2.5}`` and
    general ``nu > 0``), and ``ard`` kernels over standardized inputs with escalating
    Cholesky jitter for collocated duplicate observations.
    """

    def __init__(
        self,
        kernel: str = "rbf",
        length_scale: float | Sequence[float] = 1.0,
        signal_var: float = 1.0,
        noise_var: float = 1e-2,
        nu: float = 1.5,
        jitter: float = 1e-6,
    ) -> None:
        """Configure GP kernel family, scale hyperparameters, noise level, and base jitter."""
        if kernel not in {"rbf", "matern", "ard"}:
            raise ValueError(f"Unsupported GP kernel {kernel!r}; expected 'rbf', 'matern', or 'ard'")
        self.kernel = kernel
        if kernel != "ard" and (
            (isinstance(length_scale, np.ndarray) and length_scale.ndim >= 1)
            or (isinstance(length_scale, Sequence) and not isinstance(length_scale, (str, bytes)))
        ):
            raise ValueError(f"Sequence length_scale is only supported for kernel='ard' (got kernel={kernel!r})")
        self.length_scale = length_scale
        self.signal_var = _validate_real_no_bool(signal_var, "signal_var")
        self.noise_var = _validate_real_no_bool(noise_var, "noise_var")
        self.nu = _validate_real_no_bool(nu, "nu")
        self.jitter = _validate_real_no_bool(jitter, "jitter")
        if self.signal_var <= 0.0 or self.noise_var < 0.0 or self.nu <= 0.0 or self.jitter <= 0.0:
            raise ValueError("signal_var, nu, and jitter must be > 0, and noise_var >= 0")

        self.x_mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.x_std_: np.ndarray = np.empty(0, dtype=np.float64)
        self.X_train_std_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.y_mean_: float = 0.0
        self.ard_scales_: np.ndarray = np.empty(0, dtype=np.float64)
        self.cho_factor_: tuple[np.ndarray, bool] | None = None
        self.alpha_: np.ndarray = np.empty(0, dtype=np.float64)
        self.used_jitter_: float = self.jitter
        self.log_marginal_likelihood_: float = 0.0

    def _resolve_ard_scales(self, n_features: int) -> np.ndarray:
        """Resolve scalar or vector length-scale inputs into positive per-feature scales."""
        if isinstance(self.length_scale, np.ndarray) and self.length_scale.ndim == 0:
            val = _validate_real_no_bool(self.length_scale.item(), "length_scale")
            if val <= 0.0:
                raise ValueError("length_scale must be finite and > 0")
            return np.full(n_features, val, dtype=np.float64)
        if isinstance(self.length_scale, (int, float, np.integer, np.floating)) and not isinstance(
            self.length_scale, (bool, np.bool_)
        ):
            val = float(self.length_scale)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError("length_scale must be finite and > 0")
            return np.full(n_features, val, dtype=np.float64)
        if (isinstance(self.length_scale, np.ndarray) and self.length_scale.ndim == 1) or (
            isinstance(self.length_scale, Sequence) and not isinstance(self.length_scale, (str, bytes))
        ):
            if self.kernel != "ard":
                raise ValueError(
                    f"Sequence length_scale is only supported for kernel='ard' (got kernel={self.kernel!r})"
                )
            vals = [_validate_real_no_bool(v, "length_scale[i]") for v in self.length_scale]
            if len(vals) != n_features or any(v <= 0.0 for v in vals):
                raise ValueError("ARD length_scale sequence must match feature count and be > 0")
            return np.asarray(vals, dtype=np.float64)
        raise ValueError("length_scale must be a positive float or sequence of positive floats")

    def _compute_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Evaluate pairwise kernel matrix ``K(X1, X2)`` in standardized feature coordinates."""
        if self.kernel == "ard":
            diff = (X1[:, None, :] - X2[None, :, :]) / self.ard_scales_[None, None, :]
            sq_dist = np.sum(diff**2, axis=2)
            return self.signal_var * np.exp(-0.5 * sq_dist)

        ell = float(self.ard_scales_[0])
        diff = (X1[:, None, :] - X2[None, :, :]) / ell
        sq_dist = np.sum(diff**2, axis=2)
        if self.kernel == "rbf":
            return self.signal_var * np.exp(-0.5 * sq_dist)

        # Matérn kernel family (soulmachine Eq. 14.11-14.12)
        r = np.sqrt(np.maximum(sq_dist, 0.0))
        if abs(self.nu - 0.5) < 1e-12:
            return self.signal_var * np.exp(-r)
        if abs(self.nu - 1.5) < 1e-12:
            s = math.sqrt(3.0) * r
            return self.signal_var * (1.0 + s) * np.exp(-s)
        if abs(self.nu - 2.5) < 1e-12:
            s = math.sqrt(5.0) * r
            return self.signal_var * (1.0 + s + (s**2) / 3.0) * np.exp(-s)

        s = math.sqrt(2.0 * self.nu) * r
        out = np.empty_like(r)
        zero_mask = s < 1e-12
        out[zero_mask] = self.signal_var
        if np.any(~zero_mask):
            s_nz = s[~zero_mask]
            coef = (2.0 ** (1.0 - self.nu)) / float(gamma(self.nu))
            out[~zero_mask] = self.signal_var * coef * (s_nz**self.nu) * kv(self.nu, s_nz)
        return out

    def fit(
        self,
        X: Sequence[Sequence[float]] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> GaussianProcessDriftRegressor:
        """Fit exact GP posterior with escalating Cholesky jitter for collocated points."""
        X_arr = _validate_2d_array(X, "X")
        y_arr = _validate_1d_real_array(y, "y", X_arr.shape[0])

        X_std, mean, std = _standardize_with_guard(X_arr)
        self.x_mean_ = mean
        self.x_std_ = std
        self.X_train_std_ = X_std
        self.y_mean_ = float(np.mean(y_arr))
        y_centered = y_arr - self.y_mean_
        self.ard_scales_ = self._resolve_ard_scales(X_arr.shape[1])

        K = self._compute_kernel(X_std, X_std)
        K = 0.5 * (K + K.T)
        n = X_std.shape[0]
        eye = np.eye(n, dtype=np.float64)

        jitter_schedule = [self.jitter, max(self.jitter, 1e-4), max(self.jitter, 1e-2), 1e-1]
        c_fac: tuple[np.ndarray, bool] | None = None
        used_jit = jitter_schedule[-1]
        for jit in jitter_schedule:
            try:
                K_reg = K + (self.noise_var + jit) * eye
                c_fac = cho_factor(K_reg, lower=True)
                used_jit = jit
                break
            except np.linalg.LinAlgError:
                continue

        if c_fac is None:
            K_reg = K + (self.noise_var + 1e-1) * eye
            c_fac = cho_factor(K_reg, lower=True)
            used_jit = 1e-1

        self.cho_factor_ = c_fac
        self.used_jitter_ = used_jit
        self.alpha_ = cho_solve(c_fac, y_centered)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        self.log_marginal_likelihood_ = float(
            -0.5 * float(y_centered @ self.alpha_) - 0.5 * logdet - 0.5 * n * math.log(2.0 * math.pi)
        )
        return self

    def predict(
        self,
        X_query: Sequence[Sequence[float]] | np.ndarray,
        return_std: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Predict posterior mean and calibrated standard deviation for ``X_query``."""
        if self.cho_factor_ is None:
            raise ValueError("GaussianProcessDriftRegressor must be fitted before predict")
        Xq_arr = _validate_2d_array(X_query, "X_query", expected_cols=self.X_train_std_.shape[1])
        Xq_std = (Xq_arr - self.x_mean_) / self.x_std_
        if not np.all(np.isfinite(Xq_std)):
            raise ValueError("Standardized query features contain non-finite values")

        K_star = self._compute_kernel(Xq_std, self.X_train_std_)
        mean = self.y_mean_ + K_star @ self.alpha_
        if not np.all(np.isfinite(mean)):
            raise ValueError("GP predictive mean contains non-finite values")
        if not return_std:
            return mean

        L = self.cho_factor_[0]
        V = solve_triangular(L, K_star.T, lower=True)
        # Predictive latent + observation floor so gp_std > 0 everywhere & OOD grows cleanly
        k_diag = np.full(Xq_std.shape[0], self.signal_var, dtype=np.float64)
        latent_var = np.maximum(k_diag - np.sum(V**2, axis=0), 0.0)
        total_var = latent_var + self.noise_var + self.used_jitter_
        std = np.sqrt(np.maximum(total_var, max(self.used_jitter_, 1e-9)))
        if not np.all(np.isfinite(std)):
            raise ValueError("GP predictive std contains non-finite values")
        return mean, std


class GaussianMixtureEM:
    """Gaussian Mixture Model trained via MAP-regularized EM with monotone free energy.

    Uses a conjugate Normal-Inverse-Wishart + Dirichlet MAP objective so that every
    E-step and M-step is an exact coordinate ascent step on the variational free energy
    ``F(P_tilde, theta)``, guaranteeing monotonic non-decreasing ascent even on tiny or
    duplicate-point datasets.
    """

    def __init__(
        self,
        n_components: int = 2,
        max_iter: int = 30,
        tol: float = 1e-7,
        reg_covar: float = 1e-3,
        seed: int = 42,
    ) -> None:
        """Configure mixture count, iteration limits, covariance regularization, and seed."""
        self.n_components = _validate_int_no_bool(n_components, "n_components")
        self.max_iter = _validate_int_no_bool(max_iter, "max_iter")
        self.tol = _validate_real_no_bool(tol, "tol")
        self.reg_covar = _validate_real_no_bool(reg_covar, "reg_covar")
        self.seed = _validate_int_no_bool(seed, "seed")
        if self.n_components < 1 or self.max_iter < 1 or self.tol < 0.0 or self.reg_covar <= 0.0:
            raise ValueError("Invalid GaussianMixtureEM hyperparameters")

        self.weights_: np.ndarray = np.empty(0, dtype=np.float64)
        self.means_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.covariances_: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)
        self.free_energy_trace_: list[float] = []
        self.log_likelihood_: float = 0.0

    def _kmeans_pp_init(self, X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
        """Initialize component centroids deterministically with K-means++."""
        n = X.shape[0]
        centers = np.empty((k, X.shape[1]), dtype=np.float64)
        first = int(rng.integers(0, n))
        centers[0] = X[first]
        min_d2 = np.sum((X - centers[0]) ** 2, axis=1)
        if not np.all(np.isfinite(min_d2)):
            raise ValueError("Squared distances overflowed to non-finite value in K-means++ initialization")
        for c in range(1, k):
            total_d2 = float(np.sum(min_d2))
            if not math.isfinite(total_d2):
                raise ValueError("Total squared distance overflowed to non-finite value in K-means++ initialization")
            if total_d2 <= 1e-15:
                idx = int(rng.integers(0, n))
            else:
                probs = min_d2 / total_d2
                if not np.all(np.isfinite(probs)):
                    raise ValueError("Sampling probabilities became non-finite in K-means++ initialization")
                idx = int(rng.choice(n, p=probs))
            centers[c] = X[idx]
            d2_new = np.sum((X - centers[c]) ** 2, axis=1)
            if not np.all(np.isfinite(d2_new)):
                raise ValueError("Squared distances overflowed to non-finite value in K-means++ initialization")
            min_d2 = np.minimum(min_d2, d2_new)
        return centers

    @staticmethod
    def _log_mvn(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Evaluate log-density of multivariate normal ``N(x | mean, cov)`` via Cholesky."""
        d = X.shape[1]
        c_fac = cho_factor(cov, lower=True)
        diff = (X - mean).T
        solved = solve_triangular(c_fac[0], diff, lower=True)
        quad = np.sum(solved**2, axis=0)
        logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        return -0.5 * (d * math.log(2.0 * math.pi) + logdet + quad)

    def _niw_log_prior(
        self,
        weights: np.ndarray,
        means: np.ndarray,
        covs: np.ndarray,
        x_bar: np.ndarray,
        kappa_0: float,
        nu_0: float,
        lam: float,
        alpha_0: float,
    ) -> float:
        """Evaluate exact conjugate Dirichlet + Normal-Inverse-Wishart log-prior."""
        total = float((alpha_0 - 1.0) * np.sum(np.log(np.maximum(weights, 1e-300))))
        for k in range(weights.shape[0]):
            c_fac = cho_factor(covs[k], lower=True)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
            diff = means[k] - x_bar
            inv_diff = cho_solve(c_fac, diff)
            inv_eye = cho_solve(c_fac, np.eye(x_bar.shape[0], dtype=np.float64))
            trace_inv = float(np.trace(inv_eye))
            total += (
                -0.5 * kappa_0 * float(diff @ inv_diff)
                - 0.5 * (nu_0 + 1.0) * logdet
                - 0.5 * lam * trace_inv
            )
        return total

    def _e_step(
        self,
        X: np.ndarray,
        weights: np.ndarray,
        means: np.ndarray,
        covs: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Compute posterior responsibilities and exact data log-likelihood."""
        n = X.shape[0]
        k_cnt = weights.shape[0]
        log_joint = np.empty((n, k_cnt), dtype=np.float64)
        log_w = np.log(np.maximum(weights, 1e-300))
        for k in range(k_cnt):
            log_joint[:, k] = log_w[k] + self._log_mvn(X, means[k], covs[k])
        if not np.all(np.isfinite(log_joint)):
            raise ValueError("Log-joint density overflowed to non-finite value in GaussianMixtureEM")
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        resp = np.exp(log_joint - log_norm)
        data_ll = float(np.sum(log_norm))
        if not (np.all(np.isfinite(resp)) and math.isfinite(data_ll)):
            raise ValueError("Responsibilities or log-likelihood became non-finite in GaussianMixtureEM")
        return resp, data_ll

    def fit(self, X: Sequence[Sequence[float]] | np.ndarray) -> GaussianMixtureEM:
        """Fit GMM via monotone MAP-regularized EM and record variational free energy trace."""
        X_arr = _validate_2d_array(X, "X")
        n, d = X_arr.shape
        k_cnt = min(self.n_components, n)
        rng = np.random.default_rng(self.seed)

        x_bar = np.mean(X_arr, axis=0)
        if not np.all(np.isfinite(x_bar)):
            raise ValueError("Sample mean overflowed to non-finite value in GaussianMixtureEM")
        weights = np.full(k_cnt, 1.0 / k_cnt, dtype=np.float64)
        means = self._kmeans_pp_init(X_arr, k_cnt, rng)
        base_cov = np.cov(X_arr, rowvar=False, bias=True)
        if base_cov.ndim == 0:
            base_cov = np.array([[float(base_cov)]], dtype=np.float64)
        base_cov = base_cov + self.reg_covar * np.eye(d, dtype=np.float64)
        if not np.all(np.isfinite(base_cov)):
            raise ValueError("Sample covariance overflowed to non-finite value in GaussianMixtureEM")
        covs = np.repeat(base_cov[None, :, :], k_cnt, axis=0)

        kappa_0 = 1e-3
        nu_0 = max(self.reg_covar, 1e-3)
        lam = self.reg_covar
        alpha_0 = 1.0 + 1e-3
        eye_d = np.eye(d, dtype=np.float64)

        resp, data_ll = self._e_step(X_arr, weights, means, covs)
        prior_lp = self._niw_log_prior(weights, means, covs, x_bar, kappa_0, nu_0, lam, alpha_0)
        init_fe = float(data_ll + prior_lp)
        if not math.isfinite(init_fe):
            raise ValueError("Variational free energy overflowed to non-finite value in GaussianMixtureEM")
        trace: list[float] = [init_fe]

        for _ in range(self.max_iter):
            nk = np.sum(resp, axis=0)
            weights = (nk + (alpha_0 - 1.0)) / (float(n) + k_cnt * (alpha_0 - 1.0))
            for k in range(k_cnt):
                r_k = resp[:, k]
                means[k] = (r_k @ X_arr + kappa_0 * x_bar) / (nk[k] + kappa_0)
                diff = X_arr - means[k]
                scatter = (diff.T * r_k) @ diff
                mean_shift = np.outer(means[k] - x_bar, means[k] - x_bar)
                cov_k = (scatter + kappa_0 * mean_shift + lam * eye_d) / (nk[k] + nu_0 + 1.0)
                if not np.all(np.isfinite(cov_k)):
                    raise ValueError("Component covariance overflowed to non-finite value in GaussianMixtureEM")
                covs[k] = 0.5 * (cov_k + cov_k.T)

            resp, data_ll = self._e_step(X_arr, weights, means, covs)
            prior_lp = self._niw_log_prior(weights, means, covs, x_bar, kappa_0, nu_0, lam, alpha_0)
            free_energy = float(data_ll + prior_lp)
            if not math.isfinite(free_energy):
                raise ValueError("Variational free energy overflowed to non-finite value in GaussianMixtureEM")
            prev = trace[-1]
            trace.append(free_energy)
            if abs(free_energy - prev) <= self.tol:
                break

        self.weights_ = weights
        self.means_ = means
        self.covariances_ = covs
        self.free_energy_trace_ = trace
        self.log_likelihood_ = data_ll
        return self

    def predict_proba(self, X: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Compute posterior component responsibilities for query samples ``X``."""
        if self.weights_.size == 0:
            raise ValueError("GaussianMixtureEM must be fitted before predict_proba")
        X_arr = _validate_2d_array(X, "X", expected_cols=self.means_.shape[1])
        resp, _ = self._e_step(X_arr, self.weights_, self.means_, self.covariances_)
        return resp


class MixtureOfExpertsEM:
    """Mixture of Linear-Gaussian Experts with softmax gating trained via monotone EM."""

    def __init__(
        self,
        n_experts: int = 2,
        max_iter: int = 25,
        tol: float = 1e-6,
        reg_alpha: float = 1e-2,
        seed: int = 42,
    ) -> None:
        """Initialize expert count, EM tolerances, L2 regularization, and seed."""
        self.n_experts = _validate_int_no_bool(n_experts, "n_experts")
        self.max_iter = _validate_int_no_bool(max_iter, "max_iter")
        self.tol = _validate_real_no_bool(tol, "tol")
        self.reg_alpha = _validate_real_no_bool(reg_alpha, "reg_alpha")
        self.seed = _validate_int_no_bool(seed, "seed")
        if self.n_experts < 2 or self.max_iter < 1 or self.tol < 0.0 or self.reg_alpha <= 0.0:
            raise ValueError("Invalid MixtureOfExpertsEM hyperparameters")

        self.gating_weights_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.expert_weights_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.expert_vars_: np.ndarray = np.empty(0, dtype=np.float64)
        self.feature_mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.feature_std_: np.ndarray = np.empty(0, dtype=np.float64)
        self.free_energy_trace_: list[float] = []

    @staticmethod
    def _augment_bias(X: np.ndarray) -> np.ndarray:
        """Prepend constant bias column to feature matrix ``X``."""
        return np.hstack([np.ones((X.shape[0], 1), dtype=np.float64), X])

    @staticmethod
    def _softmax_log_probs(Xb: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Compute log softmax gating probabilities ``log p(z=k | x, V)``."""
        logits = Xb @ V
        return logits - logsumexp(logits, axis=1, keepdims=True)

    def _e_step_and_objective(
        self,
        Xb: np.ndarray,
        y: np.ndarray,
        V: np.ndarray,
        W: np.ndarray,
        sig2: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Compute responsibilities and MAP-regularized MoE log-posterior objective."""
        log_gate = self._softmax_log_probs(Xb, V)
        preds = Xb @ W.T
        resid = y[:, None] - preds
        resid_sq = resid**2
        if not (np.all(np.isfinite(log_gate)) and np.all(np.isfinite(resid_sq))):
            raise ValueError("Gating logits or squared residuals overflowed to non-finite value in MixtureOfExpertsEM")
        log_exp = -0.5 * (math.log(2.0 * math.pi) + np.log(sig2)[None, :] + resid_sq / sig2[None, :])
        log_joint = log_gate + log_exp
        if not np.all(np.isfinite(log_joint)):
            raise ValueError("Joint log-likelihood overflowed to non-finite value in MixtureOfExpertsEM")
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        resp = np.exp(log_joint - log_norm)

        # Exact MAP priors: Gaussian on V, W (with positive bias ridge, scaled by sig2), Inv-Gamma(alpha/2, alpha/2) on sig2
        bias_reg = max(1e-8, self.reg_alpha * 1e-4)
        var_prior = float(np.sum((0.5 * self.reg_alpha + 1.0) * np.log(sig2) + 0.5 * self.reg_alpha / sig2))
        w_prior = 0.5 * float(
            np.sum((bias_reg * (W[:, 0] ** 2) + self.reg_alpha * np.sum(W[:, 1:] ** 2, axis=1)) / sig2)
        )
        v_prior = 0.5 * self.reg_alpha * float(np.sum(V**2))
        obj = float(np.sum(log_norm)) - v_prior - w_prior - var_prior
        if not (np.all(np.isfinite(resp)) and math.isfinite(obj)):
            raise ValueError("Responsibilities or variational objective became non-finite in MixtureOfExpertsEM")
        return resp, obj

    def fit(
        self,
        X: Sequence[Sequence[float]] | np.ndarray,
        y: Sequence[float] | np.ndarray,
    ) -> MixtureOfExpertsEM:
        """Fit MoE gating and linear-Gaussian experts via monotone EM."""
        X_arr = _validate_2d_array(X, "X")
        y_arr = _validate_1d_real_array(y, "y", X_arr.shape[0])
        X_scaled, feat_mean, feat_std = _standardize_with_guard(X_arr)

        Xb = self._augment_bias(X_scaled)
        _, p = Xb.shape
        k_cnt = self.n_experts
        rng = np.random.default_rng(self.seed)

        V = rng.normal(0.0, 0.05, size=(p, k_cnt))
        W = rng.normal(0.0, 0.1, size=(k_cnt, p))
        y_mean = float(np.mean(y_arr))
        y_var_raw = float(np.var(y_arr))
        if not (math.isfinite(y_mean) and math.isfinite(y_var_raw)):
            raise ValueError("Target mean or variance overflowed to non-finite value in MixtureOfExpertsEM")
        W[:, 0] = y_mean
        y_var = max(y_var_raw, 1e-2)
        sig2 = np.full(k_cnt, y_var, dtype=np.float64)

        resp, obj = self._e_step_and_objective(Xb, y_arr, V, W, sig2)
        trace = [obj]

        bias_reg = max(1e-8, self.reg_alpha * 1e-4)
        reg_vec = np.array([bias_reg] + [self.reg_alpha] * (p - 1), dtype=np.float64)
        reg_diag = np.diag(reg_vec)

        for _ in range(self.max_iter):
            # M-step 1: closed-form ridge WLS + conjugate variance for each expert
            for k in range(k_cnt):
                r_k = resp[:, k]
                nk = float(np.sum(r_k))
                if nk <= 1e-12:
                    W[k] = np.zeros(p, dtype=np.float64)
                else:
                    A = (Xb.T * r_k) @ Xb + reg_diag
                    b = (Xb.T * r_k) @ y_arr
                    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
                        raise ValueError(
                            "Expert WLS normal equations overflowed to non-finite value in MixtureOfExpertsEM"
                        )
                    try:
                        W[k] = np.linalg.solve(A, b)
                    except np.linalg.LinAlgError:
                        W[k], _, _, _ = np.linalg.lstsq(A, b, rcond=None)
                resid = y_arr - Xb @ W[k]
                rss = float(np.sum(r_k * (resid**2)))
                w_reg_term = float(np.sum(reg_vec * (W[k] ** 2)))
                sig2_k = (rss + w_reg_term + self.reg_alpha) / (nk + self.reg_alpha + 2.0)
                if not math.isfinite(sig2_k):
                    raise ValueError("Expert variance overflowed to non-finite value in MixtureOfExpertsEM")
                sig2[k] = sig2_k

            # M-step 2: strictly concave gating update via L-BFGS-B
            def _gate_neg_obj(v_flat: np.ndarray) -> tuple[float, np.ndarray]:
                V_cur = v_flat.reshape(p, k_cnt)
                log_p = self._softmax_log_probs(Xb, V_cur)
                p_mat = np.exp(log_p)
                val = -float(np.sum(resp * log_p)) + 0.5 * self.reg_alpha * float(np.sum(V_cur**2))
                grad = Xb.T @ (p_mat - resp) + self.reg_alpha * V_cur
                return val, grad.ravel()

            opt = minimize(_gate_neg_obj, V.ravel(), jac=True, method="L-BFGS-B")
            if not np.all(np.isfinite(opt.x)):
                raise ValueError("Gating optimizer produced non-finite weights in MixtureOfExpertsEM")
            V = opt.x.reshape(p, k_cnt)

            resp, obj = self._e_step_and_objective(Xb, y_arr, V, W, sig2)
            prev = trace[-1]
            trace.append(obj)
            if abs(obj - prev) <= self.tol:
                break

        self.gating_weights_ = V
        self.expert_weights_ = W
        self.expert_vars_ = sig2
        self.feature_mean_ = feat_mean
        self.feature_std_ = feat_std
        self.free_energy_trace_ = trace
        return self

    def predict(self, X: Sequence[Sequence[float]] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict MoE mixture mean and total predictive variance for ``X``."""
        if self.gating_weights_.size == 0:
            raise ValueError("MixtureOfExpertsEM must be fitted before predict")
        X_arr = _validate_2d_array(X, "X", expected_cols=self.gating_weights_.shape[0] - 1)
        X_scaled = (X_arr - self.feature_mean_) / self.feature_std_
        if not np.all(np.isfinite(X_scaled)):
            raise ValueError("Standardized query features overflowed to non-finite value in MixtureOfExpertsEM")
        Xb = self._augment_bias(X_scaled)
        log_pi = self._softmax_log_probs(Xb, self.gating_weights_)
        if not np.all(np.isfinite(log_pi)):
            raise ValueError("Gating probabilities overflowed to non-finite value in MixtureOfExpertsEM")
        pi = np.exp(log_pi)
        expert_means = Xb @ self.expert_weights_.T
        mean = np.sum(pi * expert_means, axis=1)
        second_moment = np.sum(pi * (self.expert_vars_[None, :] + expert_means**2), axis=1)
        var = np.maximum(second_moment - mean**2, 1e-12)
        if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(var))):
            raise ValueError("Predictive mean or variance overflowed to non-finite value in MixtureOfExpertsEM")
        return mean, var


def bayesian_reject_decision(
    posterior_probs: Sequence[Sequence[float]] | np.ndarray,
    reject_cost_ratio: float = 0.35,
) -> dict[str, Any]:
    """Apply Chow's Bayes-optimal reject option (soulmachine Eq. 5.32).

    Given substitution cost ``lambda_s`` and rejection cost ``lambda_r`` with
    ``reject_cost_ratio = lambda_r / lambda_s``, rejecting is Bayes-optimal iff::

        max_c P(y = c | x) < 1.0 - reject_cost_ratio

    Validates that ``posterior_probs`` lies on the probability simplex (finite, non-boolean,
    entries in ``[0.0, 1.0]``, row sums within ``1e-4`` of ``1.0``) and
    ``0.0 <= reject_cost_ratio <= 1.0 - 1.0 / max(n_classes, 2)``.
    """
    probs = _validate_2d_array(posterior_probs, "posterior_probs")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ValueError("posterior_probs entries must lie in [0.0, 1.0]")
    if not np.allclose(np.sum(probs, axis=1), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Each row of posterior_probs must sum to 1.0 within 1e-4")
    ratio = _validate_real_no_bool(reject_cost_ratio, "reject_cost_ratio")
    n_classes = probs.shape[1]
    max_ratio = 1.0 - 1.0 / max(n_classes, 2)
    if ratio < 0.0 or ratio > max_ratio:
        raise ValueError(
            f"reject_cost_ratio must lie in [0.0, {max_ratio:.6f}] for {n_classes} classes (got {ratio})"
        )

    threshold = 1.0 - ratio
    max_probs = np.max(probs, axis=1)
    pred_classes = np.argmax(probs, axis=1)

    rejected_indices = [int(i) for i in range(probs.shape[0]) if float(max_probs[i]) < threshold]
    accepted_indices = [int(i) for i in range(probs.shape[0]) if float(max_probs[i]) >= threshold]

    return {
        "rejected_indices": rejected_indices,
        "accepted_indices": accepted_indices,
        "predicted_classes": [int(c) for c in pred_classes.tolist()],
        "max_posterior_probs": [float(p) for p in max_probs.tolist()],
        "threshold": float(threshold),
        "reject_cost_ratio": float(ratio),
    }
