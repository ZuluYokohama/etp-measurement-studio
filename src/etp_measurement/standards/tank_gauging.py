"""API MPMS Chapters 3 & 12.1 static tank custody gauging, CTSh, and floating-roof adjustment."""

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
class TankShellSpec:
    """Aboveground vertical cylindrical tank shell and floating-roof parameters."""

    tank_id: str
    strapping_points: tuple[tuple[float, float], ...]
    alpha_shell_per_f: float = 0.0000062  # Mild carbon steel linear expansion coefficient
    shell_base_temp_f: float = 60.0
    insulated: bool = False
    floating_roof_weight_lb: float = 0.0
    roof_ref_api60: float = 40.0
    roof_critical_low_ft: float | None = None
    roof_critical_high_ft: float | None = None


@dataclass(frozen=True)
class TankGaugeReading:
    """Single tank gauge observation with explicit liquid temperature (and ambient temperature for uninsulated tanks)."""

    innage_ft: float
    free_water_ft: float
    liquid_temp_f: float | None
    ambient_temp_f: float | None
    api60: float
    bsw_pct: float = 0.0
    commodity_group: str = "crude_oil"


@dataclass(frozen=True)
class TankMovementResult:
    """Static opening/closing tank inventory and net parcel movement."""

    tank_id: str
    tov_bbl: float
    free_water_bbl: float
    gov_bbl: float
    shell_temp_f: float
    ctsh: float
    fra_bbl: float
    ctl: float
    gsv_bbl: float
    nsv_bbl: float
    critical_zone_warning: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable, rounded dictionary representation of the tank static evaluation."""
        return {
            "critical_zone_warning": self.critical_zone_warning,
            "ctl": round(self.ctl, 6),
            "ctsh": round(self.ctsh, 6),
            "fra_bbl": round(self.fra_bbl, 4),
            "free_water_bbl": round(self.free_water_bbl, 4),
            "gov_bbl": round(self.gov_bbl, 4),
            "gsv_bbl": round(self.gsv_bbl, 4),
            "nsv_bbl": round(self.nsv_bbl, 4),
            "shell_temp_f": round(self.shell_temp_f, 3),
            "tank_id": self.tank_id,
            "tov_bbl": round(self.tov_bbl, 4),
        }


def _interp(points: tuple[tuple[float, float], ...], ft: float) -> float:
    """Linearly interpolate a monotonic strapping table `(height_ft, volume_bbl)`."""
    gauge_ft = _require_finite(ft, "gauge_ft")
    if len(points) < 2:
        raise ValueError("strapping table requires at least 2 points")
    validated: list[tuple[float, float]] = []
    for idx, pt in enumerate(points):
        h = _require_finite(pt[0], f"strapping_points[{idx}].height_ft")
        v = _require_finite(pt[1], f"strapping_points[{idx}].volume_bbl")
        if validated:
            prev_h, prev_v = validated[-1]
            if h <= prev_h:
                raise ValueError("strapping table heights must be strictly increasing")
            if v < prev_v:
                raise ValueError("strapping table volumes must be non-decreasing")
        validated.append((h, v))
    if gauge_ft < validated[0][0] or gauge_ft > validated[-1][0]:
        raise ValueError(f"gauge {gauge_ft:.4f} ft outside strapping table [{validated[0][0]}, {validated[-1][0]}]")
    for idx in range(len(validated) - 1):
        h0, v0 = validated[idx]
        h1, v1 = validated[idx + 1]
        if h0 <= gauge_ft <= h1:
            frac = (gauge_ft - h0) / (h1 - h0)
            return v0 + frac * (v1 - v0)
    return validated[-1][1]


def evaluate_tank_static(spec: TankShellSpec, reading: TankGaugeReading) -> TankMovementResult:
    """Compute TOV, free water, GOV, API Ch. 12.1 CTSh, FRA, GSV, and NSV at a single gauge."""
    if reading.liquid_temp_f is None:
        raise ValueError("liquid_temp_f is required; silent defaulting to 60 F is forbidden")
    liquid_temp_f = _require_finite(reading.liquid_temp_f, "liquid_temp_f")
    innage_ft = _require_finite(reading.innage_ft, "innage_ft")
    free_water_ft = _require_finite(reading.free_water_ft, "free_water_ft")
    api60 = _require_finite(reading.api60, "api60")
    bsw_pct = _require_finite(reading.bsw_pct, "bsw_pct")

    if innage_ft < 0.0:
        raise ValueError("innage_ft must be non-negative")
    if free_water_ft < 0.0:
        raise ValueError("free_water_ft must be non-negative")
    if free_water_ft > innage_ft:
        raise ValueError("free_water_ft cannot exceed innage_ft")
    if api60 <= -131.5:
        raise ValueError("api60 must be > -131.5")
    if not 0.0 <= bsw_pct <= 100.0:
        raise ValueError("bsw_pct must be within [0, 100]")

    alpha_shell_per_f = _require_finite(spec.alpha_shell_per_f, "alpha_shell_per_f")
    shell_base_temp_f = _require_finite(spec.shell_base_temp_f, "shell_base_temp_f")
    floating_roof_weight_lb = _require_finite(spec.floating_roof_weight_lb, "floating_roof_weight_lb")
    roof_ref_api60 = _require_finite(spec.roof_ref_api60, "roof_ref_api60")
    if alpha_shell_per_f < 0.0:
        raise ValueError("alpha_shell_per_f must be non-negative")
    if floating_roof_weight_lb < 0.0:
        raise ValueError("floating_roof_weight_lb must be non-negative")
    if roof_ref_api60 <= -131.5:
        raise ValueError("roof_ref_api60 must be > -131.5")

    crit_low: float | None = None
    crit_high: float | None = None
    if spec.roof_critical_low_ft is not None:
        crit_low = _require_finite(spec.roof_critical_low_ft, "roof_critical_low_ft")
        if crit_low < 0.0:
            raise ValueError("roof_critical_low_ft must be non-negative")
    if spec.roof_critical_high_ft is not None:
        crit_high = _require_finite(spec.roof_critical_high_ft, "roof_critical_high_ft")
        if crit_high < 0.0:
            raise ValueError("roof_critical_high_ft must be non-negative")
    if crit_low is not None and crit_high is not None and crit_low > crit_high:
        raise ValueError("roof_critical_low_ft cannot exceed roof_critical_high_ft")

    tov = _require_finite(_interp(spec.strapping_points, innage_ft), "tov_bbl")
    fw_bbl = _require_finite(_interp(spec.strapping_points, free_water_ft), "free_water_bbl") if free_water_ft > 0.0 else 0.0
    if fw_bbl > tov:
        raise ValueError("free water volume cannot exceed total observed volume")
    gov = _require_finite(tov - fw_bbl, "gov_bbl")

    # API MPMS Ch. 12.1 shell temperature weighting: insulated = liquid temp, uninsulated = (7*Tl + Ta)/8
    if spec.insulated:
        if reading.ambient_temp_f is not None:
            _require_finite(reading.ambient_temp_f, "ambient_temp_f")
        t_shell = liquid_temp_f
    else:
        if reading.ambient_temp_f is None:
            raise ValueError("ambient_temp_f is required for uninsulated tanks; silent fallback is forbidden")
        ambient_temp_f = _require_finite(reading.ambient_temp_f, "ambient_temp_f")
        t_shell = _require_finite((7.0 * liquid_temp_f + ambient_temp_f) / 8.0, "shell_temp_f")

    dt = _require_finite(t_shell - shell_base_temp_f, "shell_temp_delta_f")
    a = alpha_shell_per_f
    ctsh = _require_finite(1.0 + 2.0 * a * dt + (a * a) * (dt * dt), "ctsh")

    critical_zone = False
    if crit_low is not None and crit_high is not None:
        critical_zone = crit_low <= innage_ft <= crit_high

    manifest = api11_1.AdapterManifest.create(
        manifest_id="tank-ch12-1-60f",
        name="API MPMS Ch. 3/12.1 Tank Operator",
        target_base_T=60.0,
        target_base_T_unit="F",
        target_base_P=0.0,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )
    res_11 = api11_1.evaluate_api11_1(
        t_obs=liquid_temp_f,
        t_obs_unit="F",
        p_obs=0.0,
        p_obs_unit="psig",
        density_value=api60,
        density_mode="api_60",
        commodity_group=reading.commodity_group,
        manifest=manifest,
    )
    ctl = _require_finite(float(res_11["CTL"]), "ctl")
    rho_60_kg_m3 = _require_finite(float(res_11["rho_60_kg_m3"]), "rho_60_kg_m3")

    # Floating roof displacement adjustment (API 12.1.1): uses observed liquid density rho60 * CTL vs roof reference density.
    # Empty or water-only tanks (gov <= 0.0) have no hydrocarbon liquid floating the roof.
    fra_bbl = 0.0
    if gov > 0.0 and floating_roof_weight_lb > 0.0 and (crit_low is None or innage_ft >= crit_low):
        rho_obs_lb_gal = _require_finite(((rho_60_kg_m3 * ctl) / 999.016) * 8.3372, "rho_obs_lb_gal")
        rho_ref_lb_gal = _require_finite((141.5 / (roof_ref_api60 + 131.5)) * 8.3372, "rho_ref_lb_gal")
        if rho_obs_lb_gal <= 0.0 or rho_ref_lb_gal <= 0.0:
            raise ValueError("Floating-roof densities must be strictly positive and finite")
        fra_bbl = _require_finite(
            (floating_roof_weight_lb / 42.0) * (1.0 / rho_ref_lb_gal - 1.0 / rho_obs_lb_gal),
            "fra_bbl",
        )

    gsv = _require_finite(max(0.0, (gov * ctsh + fra_bbl) * ctl), "gsv_bbl")
    nsv = _require_finite(max(0.0, gsv * (1.0 - bsw_pct / 100.0)), "nsv_bbl")
    return TankMovementResult(
        tank_id=spec.tank_id,
        tov_bbl=tov,
        free_water_bbl=fw_bbl,
        gov_bbl=gov,
        shell_temp_f=t_shell,
        ctsh=ctsh,
        fra_bbl=fra_bbl,
        ctl=ctl,
        gsv_bbl=gsv,
        nsv_bbl=nsv,
        critical_zone_warning=critical_zone,
    )


def evaluate_tank_movement(
    spec: TankShellSpec,
    opening: TankGaugeReading,
    closing: TankGaugeReading,
) -> dict[str, Any]:
    """Evaluate opening and closing tank snapshots and return net parcel delta (closing - opening)."""
    open_res = evaluate_tank_static(spec, opening)
    close_res = evaluate_tank_static(spec, closing)
    delta_nsv = _require_finite(close_res.nsv_bbl - open_res.nsv_bbl, "net_inventory_change_nsv_bbl")
    return {
        "tank_id": spec.tank_id,
        "opening": open_res.to_dict(),
        "closing": close_res.to_dict(),
        "net_inventory_change_nsv_bbl": round(delta_nsv, 4),
        "critical_zone_flag": open_res.critical_zone_warning or close_res.critical_zone_warning,
    }
