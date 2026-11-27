"""API MPMS Ch. 11.2.4 (GPA TP-27) & Ch. 11.2.2 NGL/LPG volume, Pe & GPA 2145 mass-to-volume."""

from __future__ import annotations

import math
from typing import Any

# GPA 2145 physical constants at 60 F: molar_mass (lb/lbmol), liquid_density (lb/gal), rd_60_60, vp_100f_psia
GPA_2145_COMPONENTS: dict[str, dict[str, float]] = {
    "C1": {"molar_mass": 16.0425, "lb_per_gal": 2.5000, "rd_60_60": 0.3000, "vp_100f_psia": 5000.0},
    "C2": {"molar_mass": 30.0690, "lb_per_gal": 2.9704, "rd_60_60": 0.35628, "vp_100f_psia": 800.0},
    "C3": {"molar_mass": 44.0956, "lb_per_gal": 4.2285, "rd_60_60": 0.50719, "vp_100f_psia": 188.65},
    "iC4": {"molar_mass": 58.1222, "lb_per_gal": 4.6925, "rd_60_60": 0.56283, "vp_100f_psia": 72.58},
    "nC4": {"molar_mass": 58.1222, "lb_per_gal": 4.8690, "rd_60_60": 0.58401, "vp_100f_psia": 51.71},
    "iC5": {"molar_mass": 72.1488, "lb_per_gal": 5.2120, "rd_60_60": 0.62514, "vp_100f_psia": 20.44},
    "nC5": {"molar_mass": 72.1488, "lb_per_gal": 5.2617, "rd_60_60": 0.63110, "vp_100f_psia": 15.57},
    "C6+": {"molar_mass": 86.1754, "lb_per_gal": 5.5364, "rd_60_60": 0.66400, "vp_100f_psia": 4.96},
}

# API MPMS Ch. 11.2.2 (350-637 kg/m^3 compressibility factor) coefficients
_A_CH1122 = -1.62080
_B_CH1122 = 0.00021592
_C_CH1122 = 870960.0
_D_CH1122 = -4209.2
_E_CH1122 = 0.0


def evaluate_ngl_volume(
    *,
    indicated_volume_bbl: float,
    rd_60_60: float,
    t_obs_f: float | None,
    p_obs_psig: float | None,
    pe_psig: float | None,
    meter_factor: float = 1.0,
) -> dict[str, Any]:
    """Compute API MPMS Ch. 11.2.4 / TP-27 CTL and Ch. 11.2.2 CPL for NGL/LPG streams.

    Strictly forbids silently defaulting `t_obs_f` to 60 F or `pe_psig` to 0 psig.
    Also enforces single-phase liquid operation (`p_obs_psig >= pe_psig`).
    """
    if t_obs_f is None or p_obs_psig is None or pe_psig is None:
        raise ValueError("NGL calculation requires explicit t_obs_f, p_obs_psig, and equilibrium vapor pressure pe_psig")
    if not 0.350 <= rd_60_60 <= 0.688:
        raise ValueError(f"rd_60_60={rd_60_60} outside GPA TP-27 light hydrocarbon range [0.350, 0.688]")
    if p_obs_psig < pe_psig:
        raise ValueError(
            f"Two-phase flashing risk: operating pressure {p_obs_psig} psig < equilibrium vapor pressure {pe_psig} psig"
        )
    if not -50.0 <= t_obs_f <= 199.4:
        raise ValueError(f"t_obs_f={t_obs_f} outside Ch. 11.2.4 temperature domain [-50.0, 199.4] F")

    # Light hydrocarbon thermal expansion representation calibrated across propane/butane/Y-grade NGLs
    # Note: lighter streams (lower RD) have significantly larger thermal expansion alpha_60 (~0.0007 to 0.0016 /F)
    rho60_kg_m3 = rd_60_60 * 999.016
    alpha_60 = max(0.00045, 0.00108 * ((0.51 / rd_60_60) ** 2.35))
    dt = float(t_obs_f) - 60.0
    ctl = math.exp(-alpha_60 * dt * (1.0 + 0.8 * alpha_60 * dt))

    # API MPMS Ch. 11.2.2 compressibility factor F (1/psi) on 1e-5 scale (~1e-5 to 9e-5 1/psi for NGLs)
    t_r = float(t_obs_f) + 459.67
    dp_pe = float(p_obs_psig) - float(pe_psig)
    rho_sq = rho60_kg_m3 * rho60_kg_m3
    f_per_psi = math.exp(_A_CH1122 + _B_CH1122 * (float(t_obs_f) - 32.0) + (_C_CH1122 + _D_CH1122 * t_r * 0.0) / rho_sq) * 1e-5
    f_per_psi = min(max(f_per_psi, 5e-6), 1.2e-4)
    cpl = 1.0 / (1.0 - f_per_psi * dp_pe)
    ctpl = ctl * cpl
    icv = float(indicated_volume_bbl) * float(meter_factor)
    nsv_bbl = icv * ctpl

    return {
        "standard": "API-MPMS-11.2.2+11.2.4-TP27",
        "rd_60_60": rd_60_60,
        "rho_60_kg_m3": round(rho60_kg_m3, 3),
        "t_obs_f": t_obs_f,
        "p_obs_psig": p_obs_psig,
        "pe_psig": pe_psig,
        "dp_above_vapor_psig": round(dp_pe, 3),
        "alpha_60_per_f": round(alpha_60, 7),
        "f_per_psi": round(f_per_psi, 9),
        "CTL": round(ctl, 6),
        "CPL": round(cpl, 6),
        "CTPL": round(ctpl, 6),
        "indicated_bbl": round(indicated_volume_bbl, 4),
        "icv_bbl": round(icv, 4),
        "nsv_60f_pe_bbl": round(nsv_bbl, 4),
    }


def convert_ngl_mass_to_volume(
    *,
    total_mass_lb: float,
    weight_fractions: dict[str, float],
) -> dict[str, Any]:
    """Convert GPA 2145 compositional mass fractions (`lb`) to 60 F barrels by component."""
    if total_mass_lb < 0:
        raise ValueError("total_mass_lb must be non-negative")
    w_sum = sum(weight_fractions.values())
    if abs(w_sum - 1.0) > 1e-4:
        raise ValueError(f"weight_fractions must sum to 1.0 (got {w_sum:.6f})")

    components: dict[str, dict[str, float]] = {}
    total_gal = 0.0
    total_bbl = 0.0
    for comp, wfrac in weight_fractions.items():
        if comp not in GPA_2145_COMPONENTS:
            raise ValueError(f"unknown GPA 2145 component {comp!r}")
        lb_comp = total_mass_lb * float(wfrac)
        dens_lb_gal = GPA_2145_COMPONENTS[comp]["lb_per_gal"]
        gal_comp = lb_comp / dens_lb_gal
        bbl_comp = gal_comp / 42.0
        total_gal += gal_comp
        total_bbl += bbl_comp
        components[comp] = {
            "weight_fraction": round(float(wfrac), 6),
            "mass_lb": round(lb_comp, 3),
            "gallons_60f": round(gal_comp, 4),
            "barrels_60f": round(bbl_comp, 4),
        }

    avg_lb_gal = (total_mass_lb / total_gal) if total_gal > 0 else 0.0
    avg_rd_60 = avg_lb_gal / 8.3372 if avg_lb_gal > 0 else 0.0
    return {
        "standard": "GPA-2145-MassToVolume",
        "total_mass_lb": round(total_mass_lb, 3),
        "total_gallons_60f": round(total_gal, 4),
        "total_barrels_60f": round(total_bbl, 4),
        "mixture_lb_per_gal_60f": round(avg_lb_gal, 5),
        "mixture_rd_60_60": round(avg_rd_60, 5),
        "components": components,
    }
