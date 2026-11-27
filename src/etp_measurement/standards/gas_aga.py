"""AGA 3/7/8 and GPA 2172 natural gas volume, heating value (BTU/scf), and MMBtu balancing."""

from __future__ import annotations

import math
from typing import Any

# GPA 2145 / 2172 dry ideal gross heating values (BTU/scf at 14.73 psia, 60 F) & relative density
GAS_COMPONENTS: dict[str, dict[str, float]] = {
    "C1": {"hv_btu_scf": 1010.0, "rd_ideal": 0.55392},
    "C2": {"hv_btu_scf": 1769.7, "rd_ideal": 1.0382},
    "C3": {"hv_btu_scf": 2516.1, "rd_ideal": 1.5226},
    "iC4": {"hv_btu_scf": 3251.9, "rd_ideal": 2.0068},
    "nC4": {"hv_btu_scf": 3262.3, "rd_ideal": 2.0068},
    "C5+": {"hv_btu_scf": 4008.9, "rd_ideal": 2.4912},
    "N2": {"hv_btu_scf": 0.0, "rd_ideal": 0.96723},
    "CO2": {"hv_btu_scf": 0.0, "rd_ideal": 1.5196},
}

DEFAULT_WATER_VAPOR_CORRECTION_14_73 = 0.9825


def evaluate_aga3_orifice(
    *,
    hw_in_h2o: float,
    pf_psia: float,
    tf_f: float | None,
    c_prime: float,
    hours: float = 24.0,
) -> dict[str, Any]:
    """Evaluate AGA 3 orifice meter rate Qv (scfh) and total period volume (Mcf)."""
    if tf_f is None:
        raise ValueError("flowing temperature tf_f is required")
    if hw_in_h2o < 0 or pf_psia <= 0 or c_prime <= 0 or hours <= 0:
        raise ValueError("hw_in_h2o >= 0 and pf_psia, c_prime, hours > 0 required")

    extension = math.sqrt(hw_in_h2o * pf_psia)
    rate_scfh = c_prime * extension
    period_scf = rate_scfh * hours
    period_mcf = period_scf / 1000.0
    return {
        "standard": "AGA-3-Orifice",
        "hw_in_h2o": hw_in_h2o,
        "pf_psia": pf_psia,
        "tf_f": tf_f,
        "c_prime": c_prime,
        "extension_sqrt_hw_pf": round(extension, 6),
        "flow_rate_scfh": round(rate_scfh, 3),
        "period_volume_mcf": round(period_mcf, 4),
    }


def evaluate_aga7_turbine_usm(
    *,
    vf_acf: float,
    pf_psig: float,
    tf_f: float | None,
    zf: float,
    patm_psia: float = 14.73,
    pb_psia: float = 14.73,
    tb_f: float = 60.0,
    zb: float = 0.998,
) -> dict[str, Any]:
    """Evaluate AGA 7 / AGA 9 turbine or ultrasonic meter base volume (scf / Mcf)."""
    if tf_f is None:
        raise ValueError("flowing temperature tf_f is required")
    if vf_acf < 0 or pb_psia <= 0 or zf <= 0 or zb <= 0:
        raise ValueError("invalid volume, base pressure, or compressibility")
    pf_abs = pf_psig + patm_psia
    if pf_abs <= 0:
        raise ValueError("absolute flowing pressure must be positive")
    tf_r = tf_f + 459.67
    tb_r = tb_f + 459.67
    pressure_factor = pf_abs / pb_psia
    temp_factor = tb_r / tf_r
    supercompressibility = zb / zf
    vb_scf = vf_acf * pressure_factor * temp_factor * supercompressibility
    return {
        "standard": "AGA-7-AGA-9-Turbine-USM",
        "vf_acf": vf_acf,
        "pf_psia": round(pf_abs, 4),
        "tf_f": tf_f,
        "pressure_factor": round(pressure_factor, 6),
        "temperature_factor": round(temp_factor, 6),
        "supercompressibility_zb_over_zf": round(supercompressibility, 6),
        "vb_scf": round(vb_scf, 3),
        "volume_mcf": round(vb_scf / 1000.0, 4),
    }


def evaluate_gpa2172_gas_quality(
    *,
    mole_fractions: dict[str, float],
    volume_mcf: float,
    water_basis: str = "dry",
    pb_psia: float = 14.73,
) -> dict[str, Any]:
    """Compute GPA 2172 ideal/real heating value (BTU/scf), relative density, and MMBtu."""
    total_mf = sum(mole_fractions.values())
    if abs(total_mf - 1.0) > 1e-4:
        raise ValueError(f"mole_fractions must sum to 1.0 (got {total_mf:.6f})")
    if water_basis not in {"dry", "saturated"}:
        raise ValueError("water_basis must be 'dry' or 'saturated'")

    ideal_hv_14_73 = 0.0
    ideal_rd = 0.0
    for comp, x in mole_fractions.items():
        if comp not in GAS_COMPONENTS:
            raise ValueError(f"unknown gas component {comp!r}")
        ideal_hv_14_73 += float(x) * GAS_COMPONENTS[comp]["hv_btu_scf"]
        ideal_rd += float(x) * GAS_COMPONENTS[comp]["rd_ideal"]

    # Adjust from 14.73 psia basis if caller requests contract base (e.g., 14.65 psia Texas contract)
    base_scale = pb_psia / 14.73
    hv_dry = ideal_hv_14_73 * base_scale
    hv_effective = hv_dry if water_basis == "dry" else hv_dry * DEFAULT_WATER_VAPOR_CORRECTION_14_73
    mmbtu = volume_mcf * hv_effective / 1000.0
    return {
        "standard": "GPA-2172+AGA-8",
        "pb_psia": pb_psia,
        "water_basis": water_basis,
        "ideal_relative_density": round(ideal_rd, 5),
        "hv_dry_btu_scf": round(hv_dry, 3),
        "hv_effective_btu_scf": round(hv_effective, 3),
        "volume_mcf": round(volume_mcf, 4),
        "energy_mmbtu": round(mmbtu, 4),
    }


def balance_gas_system(
    *,
    receipts: list[dict[str, float]],
    deliveries: list[dict[str, float]],
    line_pack_open_mcf: float = 0.0,
    line_pack_close_mcf: float = 0.0,
    line_pack_hv_btu_scf: float = 1020.0,
) -> dict[str, Any]:
    """Compute gas volume (Mcf) and energy (MMBtu) lost-and-unaccounted-for (LAUF) gain/loss."""
    rec_mcf = sum(float(r["mcf"]) for r in receipts)
    rec_mmbtu = sum(float(r["mcf"]) * float(r["hv_btu_scf"]) / 1000.0 for r in receipts)
    del_mcf = sum(float(d["mcf"]) for d in deliveries)
    del_mmbtu = sum(float(d["mcf"]) * float(d["hv_btu_scf"]) / 1000.0 for d in deliveries)
    lp_open_mmbtu = line_pack_open_mcf * line_pack_hv_btu_scf / 1000.0
    lp_close_mmbtu = line_pack_close_mcf * line_pack_hv_btu_scf / 1000.0

    lg_mcf = (del_mcf + line_pack_close_mcf) - (rec_mcf + line_pack_open_mcf)
    lg_mmbtu = (del_mmbtu + lp_close_mmbtu) - (rec_mmbtu + lp_open_mmbtu)
    denom_mcf = rec_mcf + line_pack_open_mcf
    lauf_pct = (lg_mcf / denom_mcf) * 100.0 if denom_mcf > 0 else 0.0
    return {
        "receipts_mcf": round(rec_mcf, 4),
        "deliveries_mcf": round(del_mcf, 4),
        "gain_loss_mcf": round(lg_mcf, 4),
        "lauf_pct": round(lauf_pct, 4),
        "receipts_mmbtu": round(rec_mmbtu, 4),
        "deliveries_mmbtu": round(del_mmbtu, 4),
        "gain_loss_mmbtu": round(lg_mmbtu, 4),
    }
