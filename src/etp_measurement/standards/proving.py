"""API MPMS Chapter 12.2 & Chapter 4.8 meter proving and meter factor operator (pure stdlib)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from etp_measurement.standards.oracle_bridge import api11_1


def _require_finite(val: float | int | None, name: str) -> float:
    """Validate that `val` is a finite int/float (never None or bool) and return float."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fval


@dataclass(frozen=True)
class ProverSpec:
    """Calibrated pipe prover dimensional and material constants."""

    prover_id: str
    base_volume_bbl: float
    diameter_in: float
    wall_thickness_in: float
    gamma_c_per_f: float = 0.0000186
    modulus_psi: float = 30_000_000.0
    base_temp_f: float = 60.0
    base_pressure_psig: float = 0.0


@dataclass(frozen=True)
class ProverRun:
    """Single consecutive prover pass paired with meter indicated registration."""

    run_number: int
    meter_iv_bbl: float
    prover_temp_f: float
    prover_pressure_psig: float
    meter_temp_f: float
    meter_pressure_psig: float


@dataclass(frozen=True)
class ProvingResult:
    """Complete API MPMS Ch. 12.2 prover calculation with Ch. 4.8 repeatability check."""

    prover_id: str
    meter_id: str
    commodity_group: str
    composite_meter_factor: float
    repeatability_pct: float
    repeatability_limit_pct: float
    repeatability_passed: bool
    prior_meter_factor: float | None
    mf_shift_pct: float | None
    shift_alert: bool
    shift_limit_pct: float
    run_details: tuple[dict[str, float], ...]
    accepted: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable, rounded dictionary representation of the proving evaluation."""
        return {
            "accepted": self.accepted,
            "commodity_group": self.commodity_group,
            "composite_meter_factor": round(self.composite_meter_factor, 6),
            "meter_id": self.meter_id,
            "mf_shift_pct": None if self.mf_shift_pct is None else round(self.mf_shift_pct, 5),
            "prior_meter_factor": self.prior_meter_factor,
            "prover_id": self.prover_id,
            "repeatability_limit_pct": self.repeatability_limit_pct,
            "repeatability_passed": self.repeatability_passed,
            "repeatability_pct": round(self.repeatability_pct, 5),
            "run_details": list(self.run_details),
            "shift_alert": self.shift_alert,
            "shift_limit_pct": self.shift_limit_pct,
            "warnings": list(self.warnings),
        }


def evaluate_proving_runs(
    *,
    prover: ProverSpec,
    meter_id: str,
    runs: list[ProverRun] | tuple[ProverRun, ...],
    density_value: float,
    density_mode: str = "api_60",
    commodity_group: str = "crude_oil",
    prior_meter_factor: float | None = None,
    repeatability_limit_pct: float = 0.05,
    shift_limit_pct: float = 0.25,
    min_runs: int = 5,
) -> ProvingResult:
    """Compute API MPMS Ch. 12.2 meter factor across consecutive proving runs."""
    if not runs:
        raise ValueError("at least one prover run is required")
    if isinstance(min_runs, bool) or not isinstance(min_runs, int) or min_runs < 1:
        raise ValueError("min_runs must be an integer >= 1")

    base_vol = _require_finite(prover.base_volume_bbl, "prover.base_volume_bbl")
    diameter = _require_finite(prover.diameter_in, "prover.diameter_in")
    wall_t = _require_finite(prover.wall_thickness_in, "prover.wall_thickness_in")
    modulus = _require_finite(prover.modulus_psi, "prover.modulus_psi")
    gamma_c = _require_finite(prover.gamma_c_per_f, "prover.gamma_c_per_f")
    base_temp_f = _require_finite(prover.base_temp_f, "prover.base_temp_f")
    base_p_psig = _require_finite(prover.base_pressure_psig, "prover.base_pressure_psig")
    rep_limit = _require_finite(repeatability_limit_pct, "repeatability_limit_pct")
    shf_limit = _require_finite(shift_limit_pct, "shift_limit_pct")
    dens_val = _require_finite(density_value, "density_value")

    if base_vol <= 0.0 or diameter <= 0.0 or wall_t <= 0.0 or modulus <= 0.0:
        raise ValueError("prover geometry and modulus must be strictly positive")
    if gamma_c < 0.0:
        raise ValueError("prover.gamma_c_per_f must be non-negative")
    if rep_limit <= 0.0 or shf_limit <= 0.0:
        raise ValueError("repeatability_limit_pct and shift_limit_pct must be strictly positive")

    prior_mf: float | None = None
    if prior_meter_factor is not None:
        prior_mf = _require_finite(prior_meter_factor, "prior_meter_factor")
        if prior_mf <= 0.0:
            raise ValueError("prior_meter_factor must be strictly positive when provided")

    manifest = api11_1.AdapterManifest.create(
        manifest_id="proving-ch12-2",
        name="API MPMS Ch. 12.2 Proving Operator",
        target_base_T=base_temp_f,
        target_base_T_unit="F",
        target_base_P=base_p_psig,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )

    run_details: list[dict[str, float]] = []
    mfs: list[float] = []
    prev_run_num: int | None = None
    for run in runs:
        if isinstance(run.run_number, bool) or not isinstance(run.run_number, int) or run.run_number < 1:
            raise ValueError(f"run_number must be an integer >= 1 (got {run.run_number!r})")
        if prev_run_num is not None and run.run_number <= prev_run_num:
            raise ValueError(f"run_number must be strictly increasing without duplicates (got {run.run_number} after {prev_run_num})")
        prev_run_num = run.run_number

        meter_iv = _require_finite(run.meter_iv_bbl, f"run {run.run_number} meter_iv_bbl")
        if meter_iv <= 0.0:
            raise ValueError(f"run {run.run_number}: meter_iv_bbl must be positive")
        p_temp = _require_finite(run.prover_temp_f, f"run {run.run_number} prover_temp_f")
        p_press = _require_finite(run.prover_pressure_psig, f"run {run.run_number} prover_pressure_psig")
        m_temp = _require_finite(run.meter_temp_f, f"run {run.run_number} meter_temp_f")
        m_press = _require_finite(run.meter_pressure_psig, f"run {run.run_number} meter_pressure_psig")

        cts_p = 1.0 + gamma_c * (p_temp - base_temp_f)
        cps_p = 1.0 + ((p_press - base_p_psig) * diameter) / (modulus * wall_t)
        if cts_p <= 0.0 or cps_p <= 0.0:
            raise ValueError(f"run {run.run_number}: steel correction factors CTSp/CPSp must remain positive")
        p_eval = api11_1.evaluate_api11_1(
            t_obs=p_temp,
            t_obs_unit="F",
            p_obs=p_press,
            p_obs_unit="psig",
            density_value=dens_val,
            density_mode=density_mode,
            commodity_group=commodity_group,
            manifest=manifest,
        )
        m_eval = api11_1.evaluate_api11_1(
            t_obs=m_temp,
            t_obs_unit="F",
            p_obs=m_press,
            p_obs_unit="psig",
            density_value=dens_val,
            density_mode=density_mode,
            commodity_group=commodity_group,
            manifest=manifest,
        )
        ctl_p = p_eval["CTL"]
        cpl_p = p_eval["CPL"]
        ctl_m = m_eval["CTL"]
        cpl_m = m_eval["CPL"]
        prover_gsv = base_vol * cts_p * cps_p * ctl_p * cpl_p
        meter_gsv_unfactored = meter_iv * ctl_m * cpl_m
        if not (math.isfinite(prover_gsv) and math.isfinite(meter_gsv_unfactored)) or meter_gsv_unfactored <= 0.0:
            raise ValueError(f"run {run.run_number}: prover or meter GSV overflowed or non-positive")
        mf_i = prover_gsv / meter_gsv_unfactored
        if not math.isfinite(mf_i) or mf_i <= 0.0:
            raise ValueError(f"run {run.run_number}: meter factor overflowed or non-positive")
        mfs.append(mf_i)
        run_details.append(
            {
                "run_number": float(run.run_number),
                "cts_p": round(cts_p, 6),
                "cps_p": round(cps_p, 6),
                "ctl_p": round(ctl_p, 6),
                "cpl_p": round(cpl_p, 6),
                "ctl_m": round(ctl_m, 6),
                "cpl_m": round(cpl_m, 6),
                "prover_gsv_bbl": round(prover_gsv, 6),
                "meter_unfactored_gsv_bbl": round(meter_gsv_unfactored, 6),
                "meter_factor": round(mf_i, 6),
            }
        )

    composite_mf = sum(mfs) / len(mfs)
    mf_min = min(mfs)
    mf_max = max(mfs)
    repeatability_pct = ((mf_max - mf_min) / mf_min) * 100.0
    if not (math.isfinite(composite_mf) and math.isfinite(repeatability_pct)):
        raise ValueError("Proving composite meter factor or repeatability overflowed to non-finite value")
    repeatability_passed = repeatability_pct <= rep_limit

    warnings: list[str] = []
    if len(runs) < min_runs:
        warnings.append(f"only {len(runs)} proving runs provided; API MPMS Ch. 4.8 recommends >= {min_runs}")
    if not repeatability_passed:
        warnings.append(
            f"repeatability {repeatability_pct:.4f}% exceeds {rep_limit:.4f}% tolerance; abort MF update and inspect prover/meter"
        )

    mf_shift_pct: float | None = None
    shift_alert = False
    if prior_mf is not None:
        mf_shift_pct = ((composite_mf - prior_mf) / prior_mf) * 100.0
        if not math.isfinite(mf_shift_pct):
            raise ValueError("Proving meter factor shift overflowed to non-finite value")
        if abs(mf_shift_pct) > shf_limit:
            shift_alert = True
            warnings.append(
                f"meter factor shift {mf_shift_pct:+.4f}% exceeds +/-{shf_limit:.2f}% SLA; verify meter mechanical health & prior-period impact"
            )

    accepted = repeatability_passed and len(runs) >= min_runs
    return ProvingResult(
        prover_id=prover.prover_id,
        meter_id=meter_id,
        commodity_group=commodity_group,
        composite_meter_factor=composite_mf,
        repeatability_pct=repeatability_pct,
        repeatability_limit_pct=rep_limit,
        repeatability_passed=repeatability_passed,
        prior_meter_factor=prior_mf,
        mf_shift_pct=mf_shift_pct,
        shift_alert=shift_alert,
        shift_limit_pct=shf_limit,
        run_details=tuple(run_details),
        accepted=accepted,
        warnings=tuple(warnings),
    )
