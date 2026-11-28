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


def test_tank_gauging_ch12_1_fra_sign_observed_density_landed_roof_and_guards():
    from etp_measurement.standards.tank_gauging import evaluate_tank_static

    spec_heavy = TankShellSpec(
        tank_id="TNK-FRA",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0)),
        floating_roof_weight_lb=40000.0,
        roof_ref_api60=40.0,
        roof_critical_low_ft=4.0,
        roof_critical_high_ft=5.5,
    )
    spec_fixed = TankShellSpec(
        tank_id="TNK-FRA",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0)),
        floating_roof_weight_lb=0.0,
    )
    # Denser oil (API 36.5 < ref 40.0): roof displaces less -> positive FRA -> higher GSV
    r_heavy = TankGaugeReading(12.0, 0.2, 78.0, 68.0, 36.5, 0.25)
    res_heavy = evaluate_tank_static(spec_heavy, r_heavy)
    res_fixed = evaluate_tank_static(spec_fixed, r_heavy)
    assert res_heavy.fra_bbl > 0.0
    assert res_heavy.gsv_bbl > res_fixed.gsv_bbl

    # Lighter oil (API 44.0 > ref 40.0): roof displaces more -> negative FRA -> lower GSV
    r_light = TankGaugeReading(12.0, 0.2, 78.0, 68.0, 44.0, 0.25)
    res_light = evaluate_tank_static(spec_heavy, r_light)
    res_light_fixed = evaluate_tank_static(spec_fixed, r_light)
    assert res_light.fra_bbl < 0.0
    assert res_light.gsv_bbl < res_light_fixed.gsv_bbl

    # Observed density varies with liquid_temp_f (rho60 * CTL)
    r_cool = TankGaugeReading(12.0, 0.2, 60.0, 60.0, 36.5, 0.25)
    assert evaluate_tank_static(spec_heavy, r_cool).fra_bbl > res_heavy.fra_bbl

    # Landed roof (below critical low) -> FRA == 0.0
    r_landed = TankGaugeReading(3.5, 0.0, 78.0, 68.0, 36.5, 0.0)
    assert evaluate_tank_static(spec_heavy, r_landed).fra_bbl == 0.0

    # Guards: uninsulated missing ambient temp, NaN, bool, non-monotonic table, fw > innage
    with pytest.raises(ValueError, match="ambient_temp_f"):
        evaluate_tank_static(spec_heavy, TankGaugeReading(10.0, 0.0, 78.0, None, 36.5, 0.0))
    with pytest.raises(ValueError):
        evaluate_tank_static(spec_heavy, TankGaugeReading(float("nan"), 0.0, 78.0, 68.0, 36.5, 0.0))
    with pytest.raises(ValueError):
        evaluate_tank_static(spec_heavy, TankGaugeReading(10.0, 11.0, 78.0, 68.0, 36.5, 0.0))
    bad_spec = TankShellSpec("TNK-BAD", ((0.0, 0.0), (10.0, 5000.0), (8.0, 6000.0)), insulated=True)
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_tank_static(bad_spec, TankGaugeReading(5.0, 0.0, 78.0, None, 36.5, 0.0))


def test_ngl_11_2_ch1122m_d_term_units_and_bounds():
    ngl_warm = evaluate_ngl_volume(indicated_volume_bbl=10000.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=420.0, pe_psig=165.0)
    ngl_cool = evaluate_ngl_volume(indicated_volume_bbl=10000.0, rd_60_60=0.5072, t_obs_f=50.0, p_obs_psig=420.0, pe_psig=165.0)
    assert ngl_warm["f_per_psi"] == pytest.approx(6.220551e-5, rel=1e-4)
    assert ngl_warm["f_per_psi"] > ngl_cool["f_per_psi"]

    with pytest.raises(ValueError, match="compressibility domain"):
        evaluate_ngl_volume(indicated_volume_bbl=1000.0, rd_60_60=0.350, t_obs_f=199.4, p_obs_psig=20000.0, pe_psig=0.0)
    with pytest.raises(ValueError):
        evaluate_ngl_volume(indicated_volume_bbl=-1.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=420.0, pe_psig=165.0)
    with pytest.raises(ValueError):
        evaluate_ngl_volume(indicated_volume_bbl=100.0, rd_60_60=0.5072, t_obs_f=float("nan"), p_obs_psig=420.0, pe_psig=165.0)
    with pytest.raises(ValueError):
        convert_ngl_mass_to_volume(total_mass_lb=1000.0, weight_fractions={"C3": 1.2, "iC4": -0.2})


def test_gas_aga_dynamic_water_vapor_zb_and_bounds():
    sat_1465 = evaluate_gpa2172_gas_quality(
        mole_fractions={"C1": 0.90, "C2": 0.06, "C3": 0.02, "N2": 0.01, "CO2": 0.01},
        volume_mcf=500.0,
        water_basis="saturated",
        pb_psia=14.65,
        zb=0.997,
    )
    expected_wv = round((14.65 - 0.25636) / 14.65, 6)
    assert sat_1465["water_vapor_factor"] == expected_wv
    assert sat_1465["hv_real_btu_scf"] > sat_1465["hv_dry_btu_scf"] * expected_wv

    with pytest.raises(ValueError, match="-459.67"):
        evaluate_aga7_turbine_usm(vf_acf=100.0, pf_psig=100.0, tf_f=-459.67, zf=0.92)
    with pytest.raises(ValueError):
        evaluate_aga3_orifice(hw_in_h2o=10.0, pf_psia=100.0, tf_f=float("inf"), c_prime=100.0)
    with pytest.raises(ValueError):
        evaluate_gpa2172_gas_quality(mole_fractions={"C1": 1.0}, volume_mcf=10.0, water_basis="saturated", pb_psia=0.2)
    with pytest.raises(ValueError):
        balance_gas_system(receipts=[{"mcf": -5.0, "hv_btu_scf": 1000.0}], deliveries=[])


def test_proving_ch12_2_geometry_run_order_and_prior_mf_guards():
    bad_prover = ProverSpec("PV-BAD", base_volume_bbl=12.5, diameter_in=0.0, wall_thickness_in=0.5)
    runs = [ProverRun(i, 12.41, 82.0, 48.0, 82.2, 48.0) for i in range(1, 6)]
    with pytest.raises(ValueError):
        evaluate_proving_runs(prover=bad_prover, meter_id="M1", runs=runs, density_value=38.0)

    prover = ProverSpec("PV-1", base_volume_bbl=12.5, diameter_in=16.0, wall_thickness_in=0.5)
    dup_runs = [ProverRun(1, 12.41, 82.0, 48.0, 82.2, 48.0), ProverRun(1, 12.41, 82.0, 48.0, 82.2, 48.0)]
    with pytest.raises(ValueError, match="strictly increasing"):
        evaluate_proving_runs(prover=prover, meter_id="M1", runs=dup_runs, density_value=38.0)
    with pytest.raises(ValueError, match="prior_meter_factor"):
        evaluate_proving_runs(prover=prover, meter_id="M1", runs=runs, density_value=38.0, prior_meter_factor=-1.0)
    with pytest.raises(ValueError, match="min_runs"):
        evaluate_proving_runs(prover=prover, meter_id="M1", runs=runs, density_value=38.0, min_runs=0)
