"""API MPMS Chapters 3 & 12.1 static tank custody gauging, CTSh, and floating-roof adjustment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from etp_measurement.standards.oracle_bridge import api11_1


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
    """Single tank gauge observation with mandatory explicit liquid/ambient temperatures."""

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
    if len(points) < 2:
        raise ValueError("strapping table requires at least 2 points")
    if ft < points[0][0] or ft > points[-1][0]:
        raise ValueError(f"gauge {ft:.4f} ft outside strapping table [{points[0][0]}, {points[-1][0]}]")
    for idx in range(len(points) - 1):
        h0, v0 = points[idx]
        h1, v1 = points[idx + 1]
        if h0 <= ft <= h1:
            frac = 0.0 if h1 == h0 else (ft - h0) / (h1 - h0)
            return v0 + frac * (v1 - v0)
    return points[-1][1]


def evaluate_tank_static(spec: TankShellSpec, reading: TankGaugeReading) -> TankMovementResult:
    """Compute TOV, free water, GOV, API Ch. 12.1 CTSh, FRA, GSV, and NSV at a single gauge."""
    if reading.liquid_temp_f is None:
        raise ValueError("liquid_temp_f is required; silent defaulting to 60 F is forbidden")
    if not 0.0 <= reading.bsw_pct <= 100.0:
        raise ValueError("bsw_pct must be within [0, 100]")

    tov = _interp(spec.strapping_points, reading.innage_ft)
    fw_bbl = _interp(spec.strapping_points, reading.free_water_ft) if reading.free_water_ft > 0.0 else 0.0
    if fw_bbl > tov:
        raise ValueError("free water volume cannot exceed total observed volume")
    gov = tov - fw_bbl

    # API MPMS Ch. 12.1 shell temperature weighting: insulated = liquid temp, uninsulated = (7*Tl + Ta)/8
    if spec.insulated or reading.ambient_temp_f is None:
        t_shell = float(reading.liquid_temp_f)
    else:
        t_shell = (7.0 * float(reading.liquid_temp_f) + float(reading.ambient_temp_f)) / 8.0

    dt = t_shell - spec.shell_base_temp_f
    a = spec.alpha_shell_per_f
    ctsh = 1.0 + 2.0 * a * dt + (a * a) * (dt * dt)

    # Floating roof displacement adjustment: bbl change between observed API density and strapped ref API
    fra_bbl = 0.0
    if spec.floating_roof_weight_lb > 0.0:
        rho_obs_lb_gal = (141.5 / (reading.api60 + 131.5)) * 8.3372  # 999.016 kg/m^3 -> ~8.3372 lb/gal
        rho_ref_lb_gal = (141.5 / (spec.roof_ref_api60 + 131.5)) * 8.3372
        fra_bbl = (spec.floating_roof_weight_lb / 42.0) * (1.0 / rho_ref_lb_gal - 1.0 / rho_obs_lb_gal)

    critical_zone = False
    if spec.roof_critical_low_ft is not None and spec.roof_critical_high_ft is not None:
        critical_zone = spec.roof_critical_low_ft <= reading.innage_ft <= spec.roof_critical_high_ft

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
        t_obs=reading.liquid_temp_f,
        t_obs_unit="F",
        p_obs=0.0,
        p_obs_unit="psig",
        density_value=reading.api60,
        density_mode="api_60",
        commodity_group=reading.commodity_group,
        manifest=manifest,
    )
    ctl = float(res_11["CTL"])
    gsv = (gov * ctsh - fra_bbl) * ctl
    nsv = gsv * (1.0 - reading.bsw_pct / 100.0)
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
    delta_nsv = close_res.nsv_bbl - open_res.nsv_bbl
    return {
        "tank_id": spec.tank_id,
        "opening": open_res.to_dict(),
        "closing": close_res.to_dict(),
        "net_inventory_change_nsv_bbl": round(delta_nsv, 4),
        "critical_zone_flag": open_res.critical_zone_warning or close_res.critical_zone_warning,
    }
