"""API MPMS Chapter 12.2 & Chapter 4.8 meter proving and meter factor operator (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from etp_measurement.standards.oracle_bridge import api11_1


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
    if prover.base_volume_bbl <= 0 or prover.wall_thickness_in <= 0 or prover.modulus_psi <= 0:
        raise ValueError("prover geometry and modulus must be strictly positive")

    manifest = api11_1.AdapterManifest.create(
        manifest_id="proving-ch12-2",
        name="API MPMS Ch. 12.2 Proving Operator",
        target_base_T=prover.base_temp_f,
        target_base_T_unit="F",
        target_base_P=prover.base_pressure_psig,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )

    run_details: list[dict[str, float]] = []
    mfs: list[float] = []
    for run in runs:
        if run.meter_iv_bbl <= 0:
            raise ValueError(f"run {run.run_number}: meter_iv_bbl must be positive")
        cts_p = 1.0 + prover.gamma_c_per_f * (run.prover_temp_f - prover.base_temp_f)
        cps_p = 1.0 + ((run.prover_pressure_psig - prover.base_pressure_psig) * prover.diameter_in) / (
            prover.modulus_psi * prover.wall_thickness_in
        )
        p_eval = api11_1.evaluate_api11_1(
            t_obs=run.prover_temp_f,
            t_obs_unit="F",
            p_obs=run.prover_pressure_psig,
            p_obs_unit="psig",
            density_value=density_value,
            density_mode=density_mode,
            commodity_group=commodity_group,
            manifest=manifest,
        )
        m_eval = api11_1.evaluate_api11_1(
            t_obs=run.meter_temp_f,
            t_obs_unit="F",
            p_obs=run.meter_pressure_psig,
            p_obs_unit="psig",
            density_value=density_value,
            density_mode=density_mode,
            commodity_group=commodity_group,
            manifest=manifest,
        )
        ctl_p = p_eval["CTL"]
        cpl_p = p_eval["CPL"]
        ctl_m = m_eval["CTL"]
        cpl_m = m_eval["CPL"]
        prover_gsv = prover.base_volume_bbl * cts_p * cps_p * ctl_p * cpl_p
        meter_gsv_unfactored = run.meter_iv_bbl * ctl_m * cpl_m
        mf_i = prover_gsv / meter_gsv_unfactored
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
    repeatability_passed = repeatability_pct <= repeatability_limit_pct

    warnings: list[str] = []
    if len(runs) < min_runs:
        warnings.append(f"only {len(runs)} proving runs provided; API MPMS Ch. 4.8 recommends >= {min_runs}")
    if not repeatability_passed:
        warnings.append(
            f"repeatability {repeatability_pct:.4f}% exceeds {repeatability_limit_pct:.4f}% tolerance; abort MF update and inspect prover/meter"
        )

    mf_shift_pct: float | None = None
    shift_alert = False
    if prior_meter_factor is not None and prior_meter_factor > 0:
        mf_shift_pct = ((composite_mf - prior_meter_factor) / prior_meter_factor) * 100.0
        if abs(mf_shift_pct) > shift_limit_pct:
            shift_alert = True
            warnings.append(
                f"meter factor shift {mf_shift_pct:+.4f}% exceeds +/-{shift_limit_pct:.2f}% SLA; verify meter mechanical health & prior-period impact"
            )

    accepted = repeatability_passed and len(runs) >= min_runs
    return ProvingResult(
        prover_id=prover.prover_id,
        meter_id=meter_id,
        commodity_group=commodity_group,
        composite_meter_factor=composite_mf,
        repeatability_pct=repeatability_pct,
        repeatability_limit_pct=repeatability_limit_pct,
        repeatability_passed=repeatability_passed,
        prior_meter_factor=prior_meter_factor,
        mf_shift_pct=mf_shift_pct,
        shift_alert=shift_alert,
        shift_limit_pct=shift_limit_pct,
        run_details=tuple(run_details),
        accepted=accepted,
        warnings=tuple(warnings),
    )
