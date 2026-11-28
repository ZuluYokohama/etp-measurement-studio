"""AGA 3/7/8 and GPA 2172 natural gas volume, heating value (BTU/scf), and MMBtu balancing."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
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

_WATER_VAPOR_PRESSURE_60F_PSIA = 0.25636
DEFAULT_WATER_VAPOR_CORRECTION_14_73 = round((14.73 - _WATER_VAPOR_PRESSURE_60F_PSIA) / 14.73, 6)


def _require_finite(val: float | int | None, name: str) -> float:
    """Validate that `val` is a finite int/float (never None or bool) and return float."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fval


def evaluate_aga3_orifice(
    *,
    hw_in_h2o: float,
    pf_psia: float,
    tf_f: float | None,
    c_prime: float,
    hours: float = 24.0,
) -> dict[str, Any]:
    """Evaluate AGA 3 orifice meter rate Qv (scfh) and total period volume (Mcf).

    `c_prime` is the pre-combined AGA 3 orifice flow constant $C'$ (incorporating
    $F_b$, $F_r$, $Y$, $F_{pb}$, $F_{tb}$, $F_{tf}$, $F_{gr}$, and $F_{pv}$).
    """
    if tf_f is None:
        raise ValueError("flowing temperature tf_f is required")
    hw = _require_finite(hw_in_h2o, "hw_in_h2o")
    pf = _require_finite(pf_psia, "pf_psia")
    tf = _require_finite(tf_f, "tf_f")
    cp = _require_finite(c_prime, "c_prime")
    hrs = _require_finite(hours, "hours")
    if tf <= -459.67:
        raise ValueError("flowing temperature tf_f must be > -459.67 F")
    if hw < 0.0 or pf <= 0.0 or cp <= 0.0 or hrs <= 0.0:
        raise ValueError("hw_in_h2o >= 0 and pf_psia, c_prime, hours > 0 required")

    hw_pf = hw * pf
    if not math.isfinite(hw_pf):
        raise ValueError("AGA 3 calculation overflowed (hw_in_h2o * pf_psia is non-finite)")
    extension = math.sqrt(hw_pf)
    rate_scfh = cp * extension
    period_scf = rate_scfh * hrs
    period_mcf = period_scf / 1000.0
    if not (math.isfinite(extension) and math.isfinite(rate_scfh) and math.isfinite(period_scf) and math.isfinite(period_mcf)):
        raise ValueError("AGA 3 calculation overflowed to non-finite value")
    return {
        "standard": "AGA-3-Orifice",
        "hw_in_h2o": hw,
        "pf_psia": pf,
        "tf_f": tf,
        "c_prime": cp,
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
    vf = _require_finite(vf_acf, "vf_acf")
    pf_g = _require_finite(pf_psig, "pf_psig")
    tf = _require_finite(tf_f, "tf_f")
    z_f = _require_finite(zf, "zf")
    p_atm = _require_finite(patm_psia, "patm_psia")
    p_b = _require_finite(pb_psia, "pb_psia")
    t_b = _require_finite(tb_f, "tb_f")
    z_b = _require_finite(zb, "zb")

    if vf < 0.0 or p_b <= 0.0 or p_atm < 0.0 or z_f <= 0.0 or z_b <= 0.0:
        raise ValueError("invalid volume, base pressure, atmospheric pressure, or compressibility")
    if tf <= -459.67 or t_b <= -459.67:
        raise ValueError("temperatures tf_f and tb_f must be > -459.67 F")
    pf_abs = pf_g + p_atm
    if pf_abs <= 0.0:
        raise ValueError("absolute flowing pressure must be positive")
    tf_r = tf + 459.67
    tb_r = t_b + 459.67
    pressure_factor = pf_abs / p_b
    temp_factor = tb_r / tf_r
    supercompressibility = z_b / z_f
    vb_scf = vf * pressure_factor * temp_factor * supercompressibility
    vol_mcf = vb_scf / 1000.0
    if not (
        math.isfinite(pf_abs)
        and math.isfinite(pressure_factor)
        and math.isfinite(temp_factor)
        and math.isfinite(supercompressibility)
        and math.isfinite(vb_scf)
        and math.isfinite(vol_mcf)
    ):
        raise ValueError("AGA 7 calculation overflowed to non-finite value")
    return {
        "standard": "AGA-7-AGA-9-Turbine-USM",
        "vf_acf": vf,
        "pf_psia": round(pf_abs, 4),
        "tf_f": tf,
        "pressure_factor": round(pressure_factor, 6),
        "temperature_factor": round(temp_factor, 6),
        "supercompressibility_zb_over_zf": round(supercompressibility, 6),
        "vb_scf": round(vb_scf, 3),
        "volume_mcf": round(vol_mcf, 4),
    }


def evaluate_gpa2172_gas_quality(
    *,
    mole_fractions: dict[str, float],
    volume_mcf: float,
    water_basis: str = "dry",
    pb_psia: float = 14.73,
    zb: float = 1.0,
) -> dict[str, Any]:
    """Compute GPA 2172 ideal/real heating value (BTU/scf), relative density, and MMBtu."""
    vol = _require_finite(volume_mcf, "volume_mcf")
    pb = _require_finite(pb_psia, "pb_psia")
    z_b = _require_finite(zb, "zb")
    if vol < 0.0:
        raise ValueError("volume_mcf must be non-negative")
    if pb <= 0.0:
        raise ValueError("pb_psia must be strictly positive")
    if z_b <= 0.0:
        raise ValueError("zb must be strictly positive")
    if water_basis not in {"dry", "saturated"}:
        raise ValueError("water_basis must be 'dry' or 'saturated'")
    if water_basis == "saturated" and pb <= _WATER_VAPOR_PRESSURE_60F_PSIA:
        raise ValueError(f"pb_psia={pb} must exceed 60 F water vapor pressure ({_WATER_VAPOR_PRESSURE_60F_PSIA} psia)")
    if not isinstance(mole_fractions, dict) or not mole_fractions:
        raise ValueError("mole_fractions must be a non-empty dict")

    ideal_hv_14_73 = 0.0
    ideal_rd = 0.0
    total_mf = 0.0
    for comp, x_raw in mole_fractions.items():
        if comp not in GAS_COMPONENTS:
            raise ValueError(f"unknown gas component {comp!r}")
        x = _require_finite(x_raw, f"mole_fractions[{comp!r}]")
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"mole_fractions[{comp!r}]={x} must be within [0.0, 1.0]")
        total_mf += x
        ideal_hv_14_73 += x * GAS_COMPONENTS[comp]["hv_btu_scf"]
        ideal_rd += x * GAS_COMPONENTS[comp]["rd_ideal"]

    if abs(total_mf - 1.0) > 1e-4:
        raise ValueError(f"mole_fractions must sum to 1.0 (got {total_mf:.6f})")

    # Adjust from 14.73 psia basis if caller requests contract base (e.g., 14.65 psia Texas contract)
    base_scale = pb / 14.73
    hv_dry_ideal = ideal_hv_14_73 * base_scale
    water_vapor_factor = 1.0 if water_basis == "dry" else (pb - _WATER_VAPOR_PRESSURE_60F_PSIA) / pb
    hv_ideal_basis = hv_dry_ideal * water_vapor_factor
    hv_real = hv_ideal_basis / z_b
    mmbtu = vol * hv_real / 1000.0
    if not (
        math.isfinite(hv_dry_ideal)
        and math.isfinite(water_vapor_factor)
        and math.isfinite(hv_ideal_basis)
        and math.isfinite(hv_real)
        and math.isfinite(mmbtu)
    ):
        raise ValueError("GPA 2172 calculation overflowed to non-finite value")
    return {
        "standard": "GPA-2172+AGA-8",
        "pb_psia": pb,
        "zb": round(z_b, 6),
        "water_basis": water_basis,
        "water_vapor_factor": round(water_vapor_factor, 6),
        "ideal_relative_density": round(ideal_rd, 5),
        "hv_dry_btu_scf": round(hv_dry_ideal, 3),
        "hv_effective_btu_scf": round(hv_real, 3),
        "hv_real_btu_scf": round(hv_real, 3),
        "volume_mcf": round(vol, 4),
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
    lp_open = _require_finite(line_pack_open_mcf, "line_pack_open_mcf")
    lp_close = _require_finite(line_pack_close_mcf, "line_pack_close_mcf")
    lp_hv = _require_finite(line_pack_hv_btu_scf, "line_pack_hv_btu_scf")
    if lp_open < 0.0 or lp_close < 0.0 or lp_hv < 0.0:
        raise ValueError("line pack volumes and heating value must be non-negative")

    if isinstance(receipts, (str, bytes)) or not isinstance(receipts, Iterable):
        raise ValueError("receipts must be an iterable of dicts")
    if isinstance(deliveries, (str, bytes)) or not isinstance(deliveries, Iterable):
        raise ValueError("deliveries must be an iterable of dicts")

    rec_mcf = 0.0
    rec_mmbtu = 0.0
    for idx, item in enumerate(receipts):
        if not isinstance(item, Mapping) or "mcf" not in item or "hv_btu_scf" not in item:
            raise ValueError(f"receipts[{idx}] must be a mapping with 'mcf' and 'hv_btu_scf'")
        mcf = _require_finite(item["mcf"], f"receipts[{idx}].mcf")
        hv = _require_finite(item["hv_btu_scf"], f"receipts[{idx}].hv_btu_scf")
        if mcf < 0.0 or hv < 0.0:
            raise ValueError(f"receipts[{idx}] mcf and hv_btu_scf must be non-negative")
        rec_mcf += mcf
        rec_mmbtu += mcf * hv / 1000.0

    del_mcf = 0.0
    del_mmbtu = 0.0
    for idx, item in enumerate(deliveries):
        if not isinstance(item, Mapping) or "mcf" not in item or "hv_btu_scf" not in item:
            raise ValueError(f"deliveries[{idx}] must be a mapping with 'mcf' and 'hv_btu_scf'")
        mcf = _require_finite(item["mcf"], f"deliveries[{idx}].mcf")
        hv = _require_finite(item["hv_btu_scf"], f"deliveries[{idx}].hv_btu_scf")
        if mcf < 0.0 or hv < 0.0:
            raise ValueError(f"deliveries[{idx}] mcf and hv_btu_scf must be non-negative")
        del_mcf += mcf
        del_mmbtu += mcf * hv / 1000.0

    lp_open_mmbtu = lp_open * lp_hv / 1000.0
    lp_close_mmbtu = lp_close * lp_hv / 1000.0

    lg_mcf = (del_mcf + lp_close) - (rec_mcf + lp_open)
    lg_mmbtu = (del_mmbtu + lp_close_mmbtu) - (rec_mmbtu + lp_open_mmbtu)
    denom_mcf = rec_mcf + lp_open
    lauf_pct = (lg_mcf / denom_mcf) * 100.0 if denom_mcf > 0 else 0.0
    if not (
        math.isfinite(rec_mcf)
        and math.isfinite(del_mcf)
        and math.isfinite(rec_mmbtu)
        and math.isfinite(del_mmbtu)
        and math.isfinite(lp_open_mmbtu)
        and math.isfinite(lp_close_mmbtu)
        and math.isfinite(lg_mcf)
        and math.isfinite(lg_mmbtu)
        and math.isfinite(lauf_pct)
    ):
        raise ValueError("Gas system balance overflowed to non-finite value")
    return {
        "receipts_mcf": round(rec_mcf, 4),
        "deliveries_mcf": round(del_mcf, 4),
        "gain_loss_mcf": round(lg_mcf, 4),
        "lauf_pct": round(lauf_pct, 4),
        "receipts_mmbtu": round(rec_mmbtu, 4),
        "deliveries_mmbtu": round(del_mmbtu, 4),
        "gain_loss_mmbtu": round(lg_mmbtu, 4),
    }
