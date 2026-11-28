"""Leakage-free predictive maintenance and custody loss/gain (L&G) classification.

Implements deterministic UCI-plus-ETP metrology telemetry synthesis and
strictly leakage-free ``imblearn.pipeline.Pipeline`` training workflows using
``SimpleImputer``, ``StandardScaler``, ``SMOTE`` (or ``RandomOverSampler``
fallback for ultra-small multi-class folds), ``GridSearchCV`` over
``DecisionTreeClassifier``, and ``RandomizedSearchCV`` over
``RandomForestClassifier``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.spatial.distance import cdist
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MAINTENANCE_FEATURES: tuple[str, ...] = (
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "mf_shift_pct",
    "repeatability_pct",
    "temp_mad_sigma",
    "hvg_ks_stat",
    "ricci_min",
    "h1_residual_ratio",
    "ctpl_sensitivity_error",
)

LG_ROOT_CAUSE_CLASSES: tuple[str, ...] = (
    "NOMINAL_WITHIN_TOL",
    "PROVER_MF_DRIFT",
    "RTD_SENSOR_FAULT",
    "HYDRAULIC_CURL_LINEPACK",
)


def _validate_int_no_bool(value: Any, name: str) -> int:
    """Validate that ``value`` is a non-boolean integer."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {type(value).__name__})")
    return int(value)


def _validate_float_no_bool(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite, non-boolean real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number (got {type(value).__name__})")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return out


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


def _validate_dataset_params(seed: int, n_samples: int, imbalance_ratio: float) -> tuple[int, int, float, int]:
    """Validate dataset synthesis parameters and return ``(seed, n_samples, imbalance_ratio, n_pos)``."""
    seed_i = _validate_int_no_bool(seed, "seed")
    n_i = _validate_int_no_bool(n_samples, "n_samples")
    ratio_f = _validate_float_no_bool(imbalance_ratio, "imbalance_ratio")

    if n_i < 40:
        raise ValueError(f"n_samples must be >= 40 for stratified CV and SMOTE (got {n_i})")
    if not (0.02 <= ratio_f <= 0.50):
        raise ValueError(f"imbalance_ratio must be in [0.02, 0.50] (got {ratio_f})")

    n_pos = int(round(n_i * ratio_f))
    if n_pos < 6:
        raise ValueError(
            f"Positive fault count n_pos={n_pos} is too small (need >= 6 for stratified 25% test split and 3-fold CV)"
        )
    if n_i - n_pos < 6:
        raise ValueError(f"Negative class count n_neg={n_i - n_pos} is too small (need >= 6)")
    return seed_i, n_i, ratio_f, n_pos


def generate_etp_maintenance_dataset(
    seed: int = 42,
    n_samples: int = 600,
    imbalance_ratio: float = 0.12,
) -> dict[str, Any]:
    """Generate a deterministic synthetic ETP predictive-maintenance and L&G attribution dataset.

    Combines UCI AI4I-style rotating equipment telemetry (air/process temperatures,
    rotational speed, torque, tool wear) with ETP custody-transfer metrology and
    analytical kernel/sheaf features (prover MF shift, repeatability spread, RTD
    MAD sigma, HVG KS irreversibility, Ollivier-Ricci min curvature, 1-Hodge H1
    residual ratio, and API 11.1/11.2.2 CTPL sensitivity residual).

    Injects deterministic MAR missingness (~3% NaNs across selected sensor columns)
    so ``SimpleImputer(strategy="median")`` inside the training pipeline is exercised.
    """
    seed_i, n_i, ratio_f, n_pos = _validate_dataset_params(seed, n_samples, imbalance_ratio)
    rng = np.random.default_rng(seed_i)

    n_neg = n_i - n_pos
    # Split positive fault cases across the 3 fault classes (indices 1, 2, 3), >= 2 each
    base_fault = n_pos // 3
    rem = n_pos % 3
    fault_counts = [base_fault + (1 if k < rem else 0) for k in range(3)]

    y_lg_list = [0] * n_neg + [1] * fault_counts[0] + [2] * fault_counts[1] + [3] * fault_counts[2]
    y_lg_raw = np.array(y_lg_list, dtype=np.int64)
    perm = rng.permutation(n_i)
    y_lg = y_lg_raw[perm]
    y_maint = (y_lg > 0).astype(np.int64)

    X = np.empty((n_i, len(MAINTENANCE_FEATURES)), dtype=np.float64)

    # Nominal baseline distribution for all rows, then add physical fault signatures per class
    air_temp = rng.normal(300.0, 2.0, size=n_i)
    process_temp = air_temp + 10.0 + rng.normal(0.0, 0.9, size=n_i)
    torque = np.clip(rng.normal(40.0, 8.5, size=n_i), 10.0, 85.0)
    # Power P ~ 2860 W => omega = P / torque => rpm ~ 9.549 * P / torque
    rpm = np.clip(27300.0 / np.maximum(torque, 15.0) + rng.normal(1400.0, 95.0, size=n_i), 900.0, 3200.0)
    tool_wear = rng.uniform(5.0, 175.0, size=n_i)

    mf_shift = rng.normal(0.00, 0.025, size=n_i)
    repeatability = np.abs(rng.normal(0.025, 0.012, size=n_i))
    temp_mad = np.abs(rng.normal(0.08, 0.03, size=n_i))
    hvg_ks = np.clip(rng.normal(0.09, 0.035, size=n_i), 0.0, 1.0)
    ricci_min = rng.normal(0.10, 0.10, size=n_i)
    h1_ratio = np.clip(rng.normal(0.04, 0.02, size=n_i), 0.0, 1.0)
    ctpl_err = np.abs(rng.normal(0.03, 0.015, size=n_i))

    # Class 1: PROVER_MF_DRIFT (prover wear, elevated MF shift & repeatability spread)
    m1 = y_lg == 1
    k1 = int(np.sum(m1))
    if k1 > 0:
        tool_wear[m1] = np.clip(rng.normal(185.0, 38.0, size=k1), 60.0, 250.0)
        torque[m1] += rng.normal(7.0, 5.5, size=k1)
        mf_shift[m1] = rng.choice([-1.0, 1.0], size=k1) * np.abs(rng.normal(0.095, 0.045, size=k1))
        repeatability[m1] = np.abs(rng.normal(0.075, 0.032, size=k1))
        ctpl_err[m1] += np.abs(rng.normal(0.025, 0.018, size=k1))

    # Class 2: RTD_SENSOR_FAULT (process/air delta drift, elevated RTD MAD & HVG irreversibility)
    m2 = y_lg == 2
    k2 = int(np.sum(m2))
    if k2 > 0:
        process_temp[m2] += rng.choice([-1.0, 1.0], size=k2) * np.abs(rng.normal(3.4, 1.6, size=k2))
        temp_mad[m2] = np.abs(rng.normal(0.24, 0.10, size=k2))
        hvg_ks[m2] = np.clip(rng.normal(0.24, 0.095, size=k2), 0.0, 1.0)
        ctpl_err[m2] = np.abs(rng.normal(0.14, 0.065, size=k2))

    # Class 3: HYDRAULIC_CURL_LINEPACK (negative Ricci curvature, high 1-Hodge H1 frustration)
    m3 = y_lg == 3
    k3 = int(np.sum(m3))
    if k3 > 0:
        rpm[m3] -= rng.normal(210.0, 110.0, size=k3)
        torque[m3] += rng.normal(11.0, 6.5, size=k3)
        ricci_min[m3] = rng.normal(-0.26, 0.16, size=k3)
        h1_ratio[m3] = np.clip(rng.normal(0.17, 0.075, size=k3), 0.0, 1.0)
        mf_shift[m3] += rng.normal(0.035, 0.035, size=k3)

    X[:, 0] = air_temp
    X[:, 1] = process_temp
    X[:, 2] = rpm
    X[:, 3] = torque
    X[:, 4] = tool_wear
    X[:, 5] = mf_shift
    X[:, 6] = repeatability
    X[:, 7] = temp_mad
    X[:, 8] = hvg_ks
    X[:, 9] = ricci_min
    X[:, 10] = h1_ratio
    X[:, 11] = ctpl_err

    # Deterministic MAR missingness (~3% entries across columns 1, 5, 7)
    missing_mask = np.zeros_like(X, dtype=bool)
    mar_cols = (1, 5, 7)
    # Condition probability gently on observed air_temp_k (MAR mechanism)
    temp_z = np.clip((X[:, 0] - np.mean(X[:, 0])) / (np.std(X[:, 0]) + 1e-9), -2.5, 2.5)
    mar_prob = np.clip(0.03 + 0.008 * temp_z, 0.01, 0.06)
    for col in mar_cols:
        draws = rng.random(n_i)
        missing_mask[:, col] = draws < mar_prob
    # Guarantee at least 2 missing entries across the dataset so SimpleImputer is actively exercised
    if int(np.sum(missing_mask)) < 2:
        missing_mask[0, 1] = True
        missing_mask[n_i // 2, 5] = True
    X[missing_mask] = np.nan

    return {
        "X": X,
        "y_maint": y_maint,
        "y_lg": y_lg,
        "feature_names": MAINTENANCE_FEATURES,
        "class_names": LG_ROOT_CAUSE_CLASSES,
        "missing_mask": missing_mask,
        "imbalance_ratio": ratio_f,
    }


def verify_pipeline_leakage(
    X_all: np.ndarray,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fitted_pipeline: ImbPipeline,
    expected_imbalance_ratio: float,
) -> dict[str, Any]:
    """Programmatically verify that imputation, scaling, and SMOTE had zero test leakage.

    Checks five invariants:
    1. ``disjoint_indices``: Train and test row indices are strictly disjoint and partition ``X_all``.
    2. ``imbalanced_test_prevalence``: Held-out ``y_test`` maintains raw minority prevalence
       matching ``expected_imbalance_ratio`` rather than SMOTE-balanced 50/50 prevalence.
    3. ``imputer_fit_on_train_only``: ``SimpleImputer.statistics_`` equals ``nanmedian(X_train)``.
    4. ``scaler_fit_on_train_only``: ``StandardScaler.mean_`` and ``scale_`` match ``X_train``
       only and differ from ``X_all`` statistics when train/all distributions differ.
    5. ``zero_train_test_row_collision``: Resampled training rows generated by the pipeline's
       resampler have zero exact matches in ``X_test``.
    """
    train_set = set(map(int, train_idx.tolist()))
    test_set = set(map(int, test_idx.tolist()))
    disjoint_indices = train_set.isdisjoint(test_set) and (len(train_set) + len(test_set) == len(X_all))

    test_prevalence = float(np.mean(y_test == 1))
    prevalence_tol = max(0.015, 1.5 / max(len(y_test), 1))
    imbalanced_test_prevalence = abs(test_prevalence - expected_imbalance_ratio) <= prevalence_tol

    imputer: SimpleImputer = fitted_pipeline.named_steps["imputer"]
    scaler: StandardScaler = fitted_pipeline.named_steps["scaler"]
    resampler = fitted_pipeline.named_steps["smote"]

    train_medians = np.nanmedian(X_train, axis=0)
    imputer_matches_train = bool(np.allclose(imputer.statistics_, train_medians, rtol=0.0, atol=1e-10))

    X_train_imp = imputer.transform(X_train)
    X_all_imp = imputer.transform(X_all)
    train_mean = np.mean(X_train_imp, axis=0)
    all_mean = np.mean(X_all_imp, axis=0)
    train_scale = np.std(X_train_imp, axis=0)
    train_scale = np.where(train_scale == 0.0, 1.0, train_scale)

    scaler_matches_train = bool(
        np.allclose(scaler.mean_, train_mean, rtol=0.0, atol=1e-10)
        and np.allclose(scaler.scale_, train_scale, rtol=0.0, atol=1e-10)
    )
    scaler_not_all = True
    if not np.allclose(train_mean, all_mean, rtol=0.0, atol=1e-8):
        scaler_not_all = not bool(np.allclose(scaler.mean_, all_mean, rtol=0.0, atol=1e-9))

    X_train_scaled = scaler.transform(X_train_imp)
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    resampler_probe = clone(resampler)
    X_train_res, _ = resampler_probe.fit_resample(X_train_scaled, y_train)
    # Check minimum L-infinity distance in chunks via cdist(chebyshev) to avoid O(N_res * N_test * d) memory
    min_linf_dist = float("inf")
    chunk_size = 512
    for start in range(0, len(X_train_res), chunk_size):
        dists = cdist(X_train_res[start : start + chunk_size], X_test_scaled, metric="chebyshev")
        chunk_min = float(np.min(dists))
        if chunk_min < min_linf_dist:
            min_linf_dist = chunk_min
    zero_collisions = min_linf_dist > 1e-10

    checks = {
        "disjoint_indices": disjoint_indices,
        "imbalanced_test_prevalence": imbalanced_test_prevalence,
        "imputer_fit_on_train_only": imputer_matches_train,
        "scaler_fit_on_train_only": scaler_matches_train and scaler_not_all,
        "zero_train_test_row_collision": zero_collisions,
    }
    return {
        "leakage_verified": bool(all(checks.values())),
        "checks": checks,
        "test_prevalence": test_prevalence,
        "train_resampled_count": int(len(X_train_res)),
        "min_train_test_linf_distance": min_linf_dist,
    }


def _evaluate_binary_pipeline(
    search_or_pipe: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    is_grid_search: bool = True,
) -> dict[str, Any]:
    """Evaluate a fitted binary classifier pipeline on held-out test data using continuous probabilities."""
    best_pipe = search_or_pipe.best_estimator_ if is_grid_search else search_or_pipe
    y_pred = best_pipe.predict(X_test)
    # Continuous positive-class probability for ROC-AUC & PR-AUC (fixes Alam DT hard-label ROC bug)
    y_prob = best_pipe.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "minority_f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "confusion_matrix": [[int(v) for v in row] for row in cm.tolist()],
    }
    if is_grid_search:
        metrics["best_params"] = _to_finite_json(search_or_pipe.best_params_)
        metrics["cv_best_f1_macro"] = float(search_or_pipe.best_score_)
    return metrics


def _evaluate_multiclass_lg_pipeline(
    search_or_pipe: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: tuple[str, ...],
    is_search: bool = True,
) -> dict[str, Any]:
    """Evaluate the 4-class L&G root-cause attribution pipeline on held-out test data."""
    best_pipe = search_or_pipe.best_estimator_ if is_search else search_or_pipe
    y_pred = best_pipe.predict(X_test)
    y_prob = best_pipe.predict_proba(X_test)

    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    present_classes = np.unique(y_test)
    roc_ovr = 0.0
    if len(present_classes) == len(class_names):
        roc_ovr = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
    elif len(present_classes) >= 2:
        # Compute macro OvR over present classes
        per_cls = []
        for idx, cls in enumerate(labels):
            if cls in present_classes and np.sum(y_test == cls) < len(y_test):
                per_cls.append(float(roc_auc_score((y_test == cls).astype(int), y_prob[:, idx])))
        roc_ovr = float(np.mean(per_cls)) if per_cls else 0.0

    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "roc_auc_ovr": roc_ovr,
        "confusion_matrix": [[int(v) for v in row] for row in cm.tolist()],
        "class_names": list(class_names),
    }
    if is_search:
        out["best_params"] = _to_finite_json(search_or_pipe.best_params_)
        out["cv_best_f1_macro"] = float(search_or_pipe.best_score_)
    return out


def _safe_smote_k_neighbors(y_train: np.ndarray, n_splits: int) -> int:
    """Compute a valid ``SMOTE.k_neighbors`` value across all CV training folds."""
    counts = np.bincount(y_train)
    nonzero_counts = counts[counts > 0]
    min_class_count = int(np.min(nonzero_counts))
    # In a StratifiedKFold split of n_splits, a training fold holds at least floor((n_splits-1)/n_splits * c)
    min_fold_count = min_class_count - int(math.ceil(min_class_count / max(n_splits, 2)))
    return max(1, min(5, min_fold_count - 1))


def train_and_evaluate_maintenance(
    seed: int = 42,
    n_samples: int = 600,
    imbalance_ratio: float = 0.12,
) -> dict[str, Any]:
    """Train and evaluate leakage-free DT, RF, and L&G attribution maintenance models.

    Performs stratified ``train_test_split`` FIRST before any imputation, scaling, or
    SMOTE resampling. Wraps ``SimpleImputer``, ``StandardScaler``, and ``SMOTE`` strictly
    inside ``imblearn.pipeline.Pipeline`` within ``GridSearchCV`` (Decision Tree) and
    ``RandomizedSearchCV`` (Random Forest & L&G attribution), then verifies zero test
    leakage and returns deterministic, strictly finite JSON-serializable metrics.
    """
    seed_i, n_i, ratio_f, _ = _validate_dataset_params(seed, n_samples, imbalance_ratio)
    ds = generate_etp_maintenance_dataset(seed=seed_i, n_samples=n_i, imbalance_ratio=ratio_f)

    X_all: np.ndarray = ds["X"]
    y_maint: np.ndarray = ds["y_maint"]
    y_lg: np.ndarray = ds["y_lg"]

    # Stratified split FIRST before any preprocessing or resampling
    indices = np.arange(n_i)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.25,
        stratify=y_lg,
        random_state=seed_i,
    )
    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_maint_train, y_maint_test = y_maint[train_idx], y_maint[test_idx]
    y_lg_train, y_lg_test = y_lg[train_idx], y_lg[test_idx]

    n_splits_bin = 3
    k_bin = _safe_smote_k_neighbors(y_maint_train, n_splits_bin)
    skf_bin = StratifiedKFold(n_splits=n_splits_bin, shuffle=True, random_state=seed_i)

    # 1. DecisionTreeClassifier + GridSearchCV inside ImbPipeline
    dt_pipe = ImbPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=seed_i, k_neighbors=k_bin)),
            ("clf", DecisionTreeClassifier(random_state=seed_i)),
        ]
    )
    dt_grid = {
        "clf__max_depth": [4, 6, 8],
        "clf__min_samples_leaf": [1, 3, 5],
        "clf__criterion": ["gini", "entropy"],
    }
    dt_search = GridSearchCV(
        estimator=dt_pipe,
        param_grid=dt_grid,
        cv=skf_bin,
        scoring="f1_macro",
        n_jobs=1,
    )
    dt_search.fit(X_train, y_maint_train)
    dt_metrics = _evaluate_binary_pipeline(dt_search, X_test, y_maint_test, is_grid_search=True)

    # 2. RandomForestClassifier + RandomizedSearchCV inside ImbPipeline
    rf_pipe = ImbPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=seed_i, k_neighbors=k_bin)),
            ("clf", RandomForestClassifier(random_state=seed_i, n_jobs=1)),
        ]
    )
    rf_distributions = {
        "clf__n_estimators": [40, 60, 80],
        "clf__max_depth": [5, 7, 9, None],
        "clf__max_features": ["sqrt", "log2"],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__criterion": ["gini", "entropy"],
    }
    rf_search = RandomizedSearchCV(
        estimator=rf_pipe,
        param_distributions=rf_distributions,
        n_iter=5,
        cv=skf_bin,
        scoring="f1_macro",
        random_state=seed_i,
        n_jobs=1,
    )
    rf_search.fit(X_train, y_maint_train)
    rf_metrics = _evaluate_binary_pipeline(rf_search, X_test, y_maint_test, is_grid_search=True)

    # 3. 4-class L&G root-cause attribution pipeline (dynamic SMOTE / RandomOverSampler guard)
    lg_counts = np.bincount(y_lg_train, minlength=len(LG_ROOT_CAUSE_CLASSES))
    min_lg_train = int(np.min(lg_counts[lg_counts > 0]))
    if min_lg_train >= 4:
        n_splits_lg = 3
        k_lg = _safe_smote_k_neighbors(y_lg_train, n_splits_lg)
        lg_resampler: Any = SMOTE(random_state=seed_i, k_neighbors=k_lg)
    else:
        n_splits_lg = max(2, min(3, min_lg_train))
        lg_resampler = RandomOverSampler(random_state=seed_i)

    lg_pipe = ImbPipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", lg_resampler),
            ("clf", RandomForestClassifier(random_state=seed_i, n_jobs=1)),
        ]
    )
    if min_lg_train >= 2:
        skf_lg = StratifiedKFold(n_splits=n_splits_lg, shuffle=True, random_state=seed_i)
        lg_search = RandomizedSearchCV(
            estimator=lg_pipe,
            param_distributions={
                "clf__n_estimators": [60, 100],
                "clf__max_depth": [6, 8, None],
                "clf__max_features": ["sqrt", "log2"],
            },
            n_iter=4,
            cv=skf_lg,
            scoring="f1_macro",
            random_state=seed_i,
            n_jobs=1,
        )
        lg_search.fit(X_train, y_lg_train)
        lg_metrics = _evaluate_multiclass_lg_pipeline(
            lg_search, X_test, y_lg_test, LG_ROOT_CAUSE_CLASSES, is_search=True
        )
    else:
        lg_pipe.set_params(clf__n_estimators=80, clf__max_depth=8)
        lg_pipe.fit(X_train, y_lg_train)
        lg_metrics = _evaluate_multiclass_lg_pipeline(
            lg_pipe, X_test, y_lg_test, LG_ROOT_CAUSE_CLASSES, is_search=False
        )

    # 4. Feature importances from best binary Random Forest
    best_rf_clf: RandomForestClassifier = rf_search.best_estimator_.named_steps["clf"]
    feature_importances = {
        name: float(imp)
        for name, imp in sorted(
            zip(MAINTENANCE_FEATURES, best_rf_clf.feature_importances_, strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    # 5. Programmatic leakage verification
    leakage_info = verify_pipeline_leakage(
        X_all=X_all,
        X_train=X_train,
        X_test=X_test,
        y_train=y_maint_train,
        y_test=y_maint_test,
        train_idx=train_idx,
        test_idx=test_idx,
        fitted_pipeline=rf_search.best_estimator_,
        expected_imbalance_ratio=ratio_f,
    )

    result: dict[str, Any] = {
        "seed": seed_i,
        "n_samples": n_i,
        "imbalance_ratio": ratio_f,
        "leakage_verified": leakage_info["leakage_verified"],
        "leakage_checks": leakage_info["checks"],
        "decision_tree_metrics": dt_metrics,
        "random_forest_metrics": rf_metrics,
        "lg_attribution_metrics": lg_metrics,
        # Top-level summary metrics from the tuned Random Forest pipeline
        "accuracy": rf_metrics["accuracy"],
        "precision": rf_metrics["precision"],
        "recall": rf_metrics["recall"],
        "macro_f1": rf_metrics["macro_f1"],
        "weighted_f1": rf_metrics["weighted_f1"],
        "roc_auc": rf_metrics["roc_auc"],
        "pr_auc": rf_metrics["pr_auc"],
        "confusion_matrix": rf_metrics["confusion_matrix"],
        "feature_importances": feature_importances,
        "dataset_summary": {
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "train_positive_count": int(np.sum(y_maint_train == 1)),
            "test_positive_count": int(np.sum(y_maint_test == 1)),
            "test_prevalence": leakage_info["test_prevalence"],
            "train_resampled_count": leakage_info["train_resampled_count"],
            "missing_value_count": int(np.sum(ds["missing_mask"])),
        },
    }
    return _to_finite_json(result)
