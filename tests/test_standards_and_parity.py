"""Tests for Phase 1 extended API MPMS & AGA standards plus Holdfast Cimarron 4-H parity."""

from __future__ import annotations

import pytest

from etp_measurement.standards import (
    ProverRun,
    ProverSpec,
    TankGaugeReading,
    TankShellSpec,
    balance_gas_system,
    convert_ngl_mass_to_volume,
    evaluate_aga3_orifice,
    evaluate_aga7_turbine_usm,
    evaluate_gpa2172_gas_quality,
    evaluate_ngl_volume,
    evaluate_proving_runs,
    evaluate_tank_movement,
    verify_holdfast_cimarron_parity,
)


def test_holdfast_cimarron_4h_cross_oracle_parity():
    rep = verify_holdfast_cimarron_parity()
    assert rep["passed"] is True
    assert rep["api11_1_2004_witness"]["rho60_ok"] is True
    assert rep["api11_1_2004_witness"]["ctl_ok"] is True
    assert rep["cimarron_4h_witness"]["lact_parity_ok"] is True
    assert rep["cimarron_4h_witness"]["lg_parity_ok"] is True


def test_proving_ch12_2_repeatability_and_shift_alerts():
    prover = ProverSpec("PV-1", base_volume_bbl=12.5, diameter_in=16.0, wall_thickness_in=0.5)
    tight_runs = [
        ProverRun(i, iv, 82.0, 48.0, 82.2, 48.0)
        for i, iv in enumerate((12.4095, 12.4110, 12.4088, 12.4102, 12.4090), 1)
    ]
    res = evaluate_proving_runs(
        prover=prover,
        meter_id="MTR-PD-102",
        runs=tight_runs,
        density_value=38.0,
        prior_meter_factor=1.0004,
    )
    assert res.accepted is True
    assert res.repeatability_passed is True
    assert res.repeatability_pct <= 0.05
    assert res.shift_alert is True

    bad_runs = [
        ProverRun(i, iv, 82.0, 48.0, 82.2, 48.0)
        for i, iv in enumerate((12.40, 12.42, 12.40, 12.43, 12.41), 1)
    ]
    bad = evaluate_proving_runs(prover=prover, meter_id="MTR-PD-102", runs=bad_runs, density_value=38.0)
    assert bad.repeatability_passed is False
    assert bad.accepted is False


def test_tank_gauging_ch3_12_1_null_temp_rejected():
    spec = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
        roof_critical_low_ft=4.0,
        roof_critical_high_ft=5.5,
    )
    open_r = TankGaugeReading(10.0, 0.2, 78.0, 68.0, 36.5, 0.25)
    close_r = TankGaugeReading(16.0, 0.2, 80.0, 72.0, 36.5, 0.25)
    res = evaluate_tank_movement(spec, open_r, close_r)
    assert res["net_inventory_change_nsv_bbl"] > 2900.0
    assert res["opening"]["ctsh"] > 1.0

    with pytest.raises(ValueError, match="silent defaulting.*forbidden"):
        evaluate_tank_movement(
            spec,
            TankGaugeReading(10.0, 0.0, None, 70.0, 36.5, 0.0),
            close_r,
        )


def test_ngl_11_2_enforces_explicit_vapor_pressure_and_mass_conversion():
    with pytest.raises(ValueError, match="equilibrium vapor pressure pe_psig"):
        evaluate_ngl_volume(indicated_volume_bbl=1000.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=420.0, pe_psig=None)

    with pytest.raises(ValueError, match="Two-phase flashing risk"):
        evaluate_ngl_volume(indicated_volume_bbl=1000.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=120.0, pe_psig=165.0)

    ngl = evaluate_ngl_volume(indicated_volume_bbl=10000.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=420.0, pe_psig=165.0)
    assert ngl["dp_above_vapor_psig"] == 255.0
    assert ngl["CPL"] > 1.0
    assert 9500.0 < ngl["nsv_60f_pe_bbl"] < 10000.0

    m2v = convert_ngl_mass_to_volume(total_mass_lb=42285.0, weight_fractions={"C3": 1.0})
    assert abs(m2v["total_gallons_60f"] - 10000.0) < 0.01


def test_aga_gas_and_gpa2172_balance():
    orif = evaluate_aga3_orifice(hw_in_h2o=49.0, pf_psia=900.0, tf_f=75.0, c_prime=100.0, hours=24.0)
    assert orif["extension_sqrt_hw_pf"] == 210.0
    assert orif["period_volume_mcf"] == pytest.approx(504.0, abs=0.01)

    turb = evaluate_aga7_turbine_usm(vf_acf=10000.0, pf_psig=585.27, tf_f=60.0, zf=0.92, patm_psia=14.73)
    assert turb["pressure_factor"] == pytest.approx(600.0 / 14.73, rel=1e-4)

    qual = evaluate_gpa2172_gas_quality(
        mole_fractions={"C1": 0.90, "C2": 0.06, "C3": 0.02, "N2": 0.01, "CO2": 0.01},
        volume_mcf=504.0,
    )
    assert qual["hv_dry_btu_scf"] > 1050.0
    bal = balance_gas_system(
        receipts=[{"mcf": 504.0, "hv_btu_scf": qual["hv_effective_btu_scf"]}],
        deliveries=[{"mcf": 503.2, "hv_btu_scf": qual["hv_effective_btu_scf"]}],
    )
    assert bal["gain_loss_mcf"] == pytest.approx(-0.8, abs=1e-4)
