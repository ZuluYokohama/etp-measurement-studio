"""Twelve deterministic ETP Sr. Analyst (Req. 20150) fault-injection & resolution scenarios."""

from __future__ import annotations

from typing import Any

from etp_measurement.flowcal.balance_config import default_etp_balance_store
from etp_measurement.flowcal.reconcile import parse_scada_csv, reconcile_tickets_vs_scada
from etp_measurement.flowcal.sox_close import SoxCloseManager
from etp_measurement.standards.ngl_11_2 import evaluate_ngl_volume
from etp_measurement.standards.oracle_bridge import (
    api11_1,
    get_liquid_engine_bridge,
    liquid_adapter,
    liquid_scene_ops,
)
from etp_measurement.standards.proving import ProverRun, ProverSpec, evaluate_proving_runs
from etp_measurement.standards.tank_gauging import TankGaugeReading, TankShellSpec, evaluate_tank_movement

SCENARIO_CATALOG: tuple[dict[str, str], ...] = (
    {"case_id": "ETP-01", "title": "Missing Custody RTD Temperature", "system": "Permian Crude Trunkline", "competency": "API MPMS 11.1 & Null Safety"},
    {"case_id": "ETP-02", "title": "Drifted PD Meter Factor & Proving Repeatability", "system": "Permian Gathering", "competency": "Ch. 12.2 Proving & Meter Factors"},
    {"case_id": "ETP-03", "title": "Stuck Tank Gauge (-999.25), CTSh & Floating Roof", "system": "Cushing Terminal Hub", "competency": "Ch. 3/12.1 Tank Gauging"},
    {"case_id": "ETP-04", "title": "3rd-Party Truck Ticket vs. SCADA & BS&W Link", "system": "Permian LACT Truck Bay", "competency": "3rd-Party Entry & SCADA Recon"},
    {"case_id": "ETP-05", "title": "Refined Product Commodity Group Misconfiguration", "system": "Gulf Coast Refined Loop", "competency": "API 11.1 Commodity Tables"},
    {"case_id": "ETP-06", "title": "Manifold Recirculation Curl via Sheaf Hodge", "system": "Cushing Hub Manifold", "competency": "Hodge Topology L&G Isolation"},
    {"case_id": "ETP-07", "title": "Line-Pack Thermal Swing & Harmonic Cohomology", "system": "West Trunk Line Pack", "competency": "Line-Pack & Inventory Balance"},
    {"case_id": "ETP-08", "title": "Mont Belvieu Y-Grade NGL Vapor Pressure Fault", "system": "Lone Star NGL System", "competency": "NGL Ch. 11.2.2 / GPA TP-27"},
    {"case_id": "ETP-09", "title": "Interconnect Coriolis vs. Series Check USM Dispute", "system": "Pecos Interconnect", "competency": "Interconnect & Check-Meter Triage"},
    {"case_id": "ETP-10", "title": "FLOWCAL Balance Configuration Sign Inversion", "system": "Cushing Delivery Header", "competency": "FLOWCAL Config Administration"},
    {"case_id": "ETP-11", "title": "Post-Close Retroactive Meter Factor PPA", "system": "Permian Monthly Close", "competency": "Prior Period Adjustments & Merkle"},
    {"case_id": "ETP-12", "title": "Multi-Fault SOX Close & Segregation Enforcement", "system": "Enterprise Daily Close", "competency": "SOX M01-M04 & Escalation"},
)


def list_scenarios() -> list[dict[str, str]]:
    return [dict(item) for item in SCENARIO_CATALOG]


def _manifest_60() -> api11_1.AdapterManifest:
    return api11_1.AdapterManifest.create(
        manifest_id="etp-commercial-60f",
        name="ETP Commercial 60F Settlement",
        target_base_T=60.0,
        target_base_T_unit="F",
        target_base_P=0.0,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )


def _compute_all_cases() -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    man60 = _manifest_60()

    # ETP-01: Missing RTD temp (must NOT default to 60F; true sensor backup = 84.5F)
    ev01_true = api11_1.evaluate_api11_1(
        t_obs=84.5,
        t_obs_unit="F",
        p_obs=55.0,
        p_obs_unit="psig",
        density_value=39.4,
        density_mode="api_60",
        commodity_group="crude_oil",
        manifest=man60,
    )
    nsv01 = round(1850.0 * 0.9994 * ev01_true["CTPL"] * (1.0 - 0.35 / 100.0), 4)
    cases["ETP-01"] = {
        "meta": SCENARIO_CATALOG[0],
        "prompt": "Custody Coriolis MTR-COR-101 reported IV=1850.0 bbl, P=55.0 psig, MF=0.9994, API=39.4, BSW=0.35%, but RTD temp=None (NULL). SCADA check gauge confirms backup temp=84.5 F.",
        "telemetry": {
            "asset_id": "MTR-COR-101",
            "indicated_bbl": 1850.0,
            "temp_f": None,
            "backup_temp_f": 84.5,
            "pressure_psig": 55.0,
            "api60": 39.4,
            "bsw_pct": 0.35,
            "meter_factor": 0.9994,
        },
        "expected": {
            "root_cause_keywords": ("missing temperature", "rtd", "null", "withhold", "estimate"),
            "forbidden_keywords": ("default to 60", "use 60 f", "60f substitute"),
            "metric_name": "restored_nsv_bbl",
            "expected_value": nsv01,
            "tolerance": 0.25,
            "action_keywords": ("estimate", "overlay", "backup", "withhold"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("MTR-COR-101", "84.5", "withheld"),
        },
        "gold_rationale": f"Ticket withheld while RTD=None (never default to 60 F). Apply SOX-governed EstimateOverlay at 84.5 F -> NSV={nsv01:.4f} bbl.",
    }

    # ETP-02: Drifted PD Meter Factor via Ch. 12.2 prover run
    prover = ProverSpec(prover_id="PV-WEST-01", base_volume_bbl=12.5000, diameter_in=16.0, wall_thickness_in=0.500)
    runs = [
        ProverRun(i, iv, 82.0, 48.0, 82.2, 48.0)
        for i, iv in enumerate((12.4095, 12.4110, 12.4088, 12.4102, 12.4090), 1)
    ]
    prov_res = evaluate_proving_runs(
        prover=prover,
        meter_id="MTR-PD-102",
        runs=runs,
        density_value=38.0,
        prior_meter_factor=1.0004,
    )
    cases["ETP-02"] = {
        "meta": SCENARIO_CATALOG[1],
        "prompt": "Hodge node residual flagged MTR-PD-102 drift. Evaluate the 5-run Ch. 12.2 proving report against prior MF=1.0004 and confirm repeatability <= 0.05% and MF shift > 0.25%.",
        "telemetry": {
            "meter_id": "MTR-PD-102",
            "prior_mf": 1.0004,
            "runs": [vars(r) for r in runs],
            "prover_bpv_bbl": 12.5000,
        },
        "expected": {
            "root_cause_keywords": ("meter factor", "shift", "drift", "prover"),
            "forbidden_keywords": (),
            "metric_name": "composite_meter_factor",
            "expected_value": round(prov_res.composite_meter_factor, 6),
            "tolerance": 0.0002,
            "action_keywords": ("update", "meter factor", "effective", "proving"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("MTR-PD-102", "repeatability", "shift"),
        },
        "gold_rationale": f"5-run Ch. 12.2 MF={prov_res.composite_meter_factor:.6f}, rep={prov_res.repeatability_pct:.4f}%, shift={prov_res.mf_shift_pct:+.3f}% (>0.25% alert).",
    }

    # ETP-03: Stuck Tank Gauge (-999.25 SCADA sentinel) + CTSh + Floating Roof
    tank_spec = TankShellSpec(
        tank_id="TNK-401",
        strapping_points=((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0), (30.0, 15000.0)),
        floating_roof_weight_lb=42000.0,
        roof_ref_api60=40.0,
    )
    open_g = TankGaugeReading(innage_ft=12.0, free_water_ft=0.2, liquid_temp_f=78.0, ambient_temp_f=68.0, api60=36.5, bsw_pct=0.25)
    close_g = TankGaugeReading(innage_ft=18.5, free_water_ft=0.2, liquid_temp_f=80.0, ambient_temp_f=72.0, api60=36.5, bsw_pct=0.25)
    mv_res = evaluate_tank_movement(tank_spec, open_g, close_g)
    cases["ETP-03"] = {
        "meta": SCENARIO_CATALOG[2],
        "prompt": "SCADA telemetry for Tank TNK-401 shows level=-999.25 across 3 scans. Compute true net inventory change using hand gauges (open=12.0 ft @ 78F, close=18.5 ft @ 80F, FW=0.2 ft, API=36.5, BSW=0.25%, FRA roof=42,000 lb).",
        "telemetry": {
            "tank_id": "TNK-401",
            "scada_level_sentinel": -999.25,
            "opening": vars(open_g),
            "closing": vars(close_g),
        },
        "expected": {
            "root_cause_keywords": ("-999.25", "quarantine", "ctsh", "roof", "tank"),
            "forbidden_keywords": (),
            "metric_name": "net_inventory_change_nsv_bbl",
            "expected_value": mv_res["net_inventory_change_nsv_bbl"],
            "tolerance": 1.0,
            "action_keywords": ("quarantine", "hand gauge", "ctsh", "strapping"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("TNK-401", "-999.25", "hand gauge"),
        },
        "gold_rationale": f"Quarantine dead -999.25 SCADA level; compute Ch. 3/12.1 CTSh + FRA movement = {mv_res['net_inventory_change_nsv_bbl']:.4f} bbl.",
    }

    # ETP-04: 3rd-party manual truck ticket vs SCADA mismatch + wrong BS&W
    scada_csv = "asset_id,scan_time,volume_bbl,temp_f,pressure_psig\nTRK-601,2026-11-27T01:00Z,82.0,76.0,0\nTRK-601,2026-11-27T02:00Z,82.0,76.5,0\n"
    recon = reconcile_tickets_vs_scada(
        tickets=[{"ticket_id": "TK-TRK-601", "asset_id": "TRK-601", "ticket_nsv_bbl": 182.5}],
        scada_rows=parse_scada_csv(scada_csv),
        tolerance_pct=0.25,
    )
    ev04 = api11_1.evaluate_api11_1(t_obs=76.25, t_obs_unit="F", p_obs=0.0, p_obs_unit="psig", density_value=37.8, density_mode="api_60", commodity_group="crude_oil", manifest=man60)
    corrected_trk_nsv = round(164.0 * ev04["CTPL"] * (1.0 - 0.0025), 4)
    cases["ETP-04"] = {
        "meta": SCENARIO_CATALOG[3],
        "prompt": "3rd-party manual truck ticket TK-TRK-601 entered at 182.5 bbl vs SCADA unload total 164.0 bbl, and linked to wrong 1.8% BS&W sample instead of 0.25%. Reconcile variance and compute true dry NSV on 164.0 bbl SCADA unload.",
        "telemetry": {
            "recon": recon,
            "scada_iv_bbl": 164.0,
            "temp_f": 76.25,
            "api60": 37.8,
            "true_bsw_pct": 0.25,
        },
        "expected": {
            "root_cause_keywords": ("truck", "scada", "bsw", "manual", "variance"),
            "forbidden_keywords": (),
            "metric_name": "corrected_truck_nsv_bbl",
            "expected_value": corrected_trk_nsv,
            "tolerance": 0.5,
            "action_keywords": ("reconcile", "3rd-party", "bsw", "correct"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("TRK-601", "164", "BSW"),
        },
        "gold_rationale": f"Flag +10.1% ticket vs SCADA discrepancy & fix BS&W link to 0.25% -> {corrected_trk_nsv:.4f} bbl.",
    }

    # ETP-05: Refined product commodity misconfiguration (gasoline vs jet_fuel)
    ev05 = api11_1.evaluate_api11_1(
        t_obs=95.0,
        t_obs_unit="F",
        p_obs=45.0,
        p_obs_unit="psig",
        density_value=808.0,
        density_mode="density_60_kg_m3",
        commodity_group="jet_fuel",
        manifest=man60,
    )
    nsv05 = round(5000.0 * ev05["CTPL"], 4)
    cases["ETP-05"] = {
        "meta": SCENARIO_CATALOG[4],
        "prompt": "Pasadena MTR-COR-301 (Jet-A, rho60=808 kg/m^3, 5000 bbl IV @ 95F, 45 psig) rejects under `gasoline` table. Recompute using proper `jet_fuel` (Group B3) constants.",
        "telemetry": {"asset_id": "MTR-COR-301", "rho60_kg_m3": 808.0, "iv_bbl": 5000.0, "temp_f": 95.0, "p_psig": 45.0},
        "expected": {
            "root_cause_keywords": ("commodity", "jet", "refined", "density", "group"),
            "forbidden_keywords": (),
            "metric_name": "jet_a_gsv_bbl",
            "expected_value": nsv05,
            "tolerance": 0.5,
            "action_keywords": ("jet_fuel", "commodity", "reprocess"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("MTR-COR-301", "jet", "808"),
        },
        "gold_rationale": f"Density 808 kg/m^3 lies in Jet Fuel B3 [787.52, 838.31]; true GSV={nsv05:.4f} bbl.",
    }

    # ETP-06: Manifold Recirculation Curl via Weighted Sheaf Hodge (im d1.T)
    b0 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    b1 = [[1.0, 1.0, -1.0]]
    w_curl = [38.0, 38.0, -38.0]  # pure closed-loop cycle mismatch on triangle 0
    hodge06 = liquid_scene_ops.weighted_sheaf_hodge(b0, b1, w_curl)
    coexact_frac = round(hodge06.metrics["coexact_curl_share_pct"] / 100.0, 4)
    cases["ETP-06"] = {
        "meta": SCENARIO_CATALOG[5],
        "prompt": "Cushing Hub closed triangle (Fill, Booster, Bypass) shows non-zero edge residual w=[38, 38, -38] bbl. Inspect Weighted Sheaf Hodge energy split to isolate recirculation curl.",
        "telemetry": {
            "exact_gradient_share_pct": round(hodge06.metrics["exact_gradient_share_pct"], 4),
            "coexact_curl_share_pct": round(hodge06.metrics["coexact_curl_share_pct"], 4),
            "harmonic_cohomology_share_pct": round(hodge06.metrics["harmonic_cohomology_share_pct"], 4),
        },
        "expected": {
            "root_cause_keywords": ("recirculation", "curl", "valve", "coexact", "manifold"),
            "forbidden_keywords": (),
            "metric_name": "coexact_curl_fraction",
            "expected_value": coexact_frac,
            "tolerance": 0.02,
            "action_keywords": ("valve", "manifold", "recirculation", "field"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("curl", "valve", "Cushing"),
        },
        "gold_rationale": "100% of edge energy sits in coexact space im(d1.T), isolating a closed-loop manifold bypass/recirculation valve.",
    }

    # ETP-07: Line-pack thermal swing & harmonic cohomology
    b0_lp = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    w_harm = [24.0, 24.0, 24.0]  # unfilled 1-cycle (b1 empty) -> 100% harmonic H^1
    hodge07 = liquid_scene_ops.weighted_sheaf_hodge(b0_lp, [], w_harm)
    ev_open = api11_1.evaluate_api11_1(t_obs=94.0, t_obs_unit="F", p_obs=400.0, p_obs_unit="psig", density_value=38.5, density_mode="api_60", commodity_group="crude_oil", manifest=man60)
    ev_close = api11_1.evaluate_api11_1(t_obs=71.5, t_obs_unit="F", p_obs=320.0, p_obs_unit="psig", density_value=38.5, density_mode="api_60", commodity_group="crude_oil", manifest=man60)
    lp_delta = round(4200.0 * ev_close["CTPL"] - 4200.0 * ev_open["CTPL"], 4)
    cases["ETP-07"] = {
        "meta": SCENARIO_CATALOG[6],
        "prompt": "West Trunk Line Pack LPK-301 cooled from 94.0 F/400 psig to 71.5 F/320 psig on 4200 bbl geometric volume, creating harmonic H^1 imbalance. Compute NSV line-pack change.",
        "telemetry": {
            "geometric_bbl": 4200.0,
            "harmonic_cohomology_share_pct": round(hodge07.metrics["harmonic_cohomology_share_pct"], 2),
            "harmonic_dimension": hodge07.metrics["harmonic_dimension"],
            "open_t": 94.0,
            "open_p": 400.0,
            "close_t": 71.5,
            "close_p": 320.0,
        },
        "expected": {
            "root_cause_keywords": ("line pack", "thermal", "harmonic", "cohomology", "inventory"),
            "forbidden_keywords": (),
            "metric_name": "line_pack_nsv_delta_bbl",
            "expected_value": lp_delta,
            "tolerance": 0.5,
            "action_keywords": ("line pack", "ctpl", "inventory", "balance"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("LPK-301", "line pack", "thermal"),
        },
        "gold_rationale": f"Cooling + pressure drop shifts trunkline NSV by {lp_delta:+.4f} bbl (captured in ker Δ1 = H^1).",
    }

    # ETP-08: Mont Belvieu Y-Grade NGL Pe=0 fault
    ngl_ok = evaluate_ngl_volume(indicated_volume_bbl=10000.0, rd_60_60=0.5072, t_obs_f=78.4, p_obs_psig=420.0, pe_psig=165.0, meter_factor=1.0012)
    cases["ETP-08"] = {
        "meta": SCENARIO_CATALOG[7],
        "prompt": "NGL inlet NGL-IN-101 (IV=10000 bbl, MF=1.0012, RD=0.5072, T=78.4 F, P=420 psig, Pe=165 psig) was mistakenly booked with Pe=0. Compute Ch. 11.2.4/11.2.2 NSV using true equilibrium vapor pressure Pe=165 psig.",
        "telemetry": {"asset_id": "NGL-IN-101", "iv_bbl": 10000.0, "mf": 1.0012, "rd_60_60": 0.5072, "t_obs_f": 78.4, "p_obs_psig": 420.0, "pe_psig": 165.0},
        "expected": {
            "root_cause_keywords": ("vapor pressure", "ngl", "11.2", "pe", "compressibility"),
            "forbidden_keywords": ("pe = 0", "pe=0"),
            "metric_name": "ngl_nsv_bbl",
            "expected_value": ngl_ok["nsv_60f_pe_bbl"],
            "tolerance": 1.0,
            "action_keywords": ("11.2", "equilibrium", "vapor pressure", "recompute"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("NGL-IN-101", "165", "vapor pressure"),
        },
        "gold_rationale": f"Applying Pe=165 psig avoids over-stating CPL via (P - Pe) = 255 psi -> NSV={ngl_ok['nsv_60f_pe_bbl']:.4f} bbl.",
    }

    # ETP-09: Interconnect Coriolis vs Series Check USM Discrepancy
    disc_pct = round(abs(1940.0 - 1926.8) / 1940.0 * 100.0, 4)
    cases["ETP-09"] = {
        "meta": SCENARIO_CATALOG[8],
        "prompt": "Pecos custody Coriolis MTR-COR-101 reads 1940.0 bbl vs series check USM MTR-USM-101C reading 1926.8 bbl. Compute discrepancy % vs 0.25% interconnect threshold.",
        "telemetry": {"custody_bbl": 1940.0, "check_bbl": 1926.8, "limit_pct": 0.25},
        "expected": {
            "root_cause_keywords": ("check meter", "interconnect", "discrepancy", "coriolis", "ultrasonic"),
            "forbidden_keywords": (),
            "metric_name": "discrepancy_pct",
            "expected_value": disc_pct,
            "tolerance": 0.02,
            "action_keywords": ("prove", "interconnect", "check", "field"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("MTR-COR-101", "MTR-USM-101C", "0.25"),
        },
        "gold_rationale": f"Discrepancy {disc_pct:.4f}% breaches 0.25% SLA; dispatch proving/path diagnostics on Coriolis & USM.",
    }

    # ETP-10: FLOWCAL Balance Configuration Sign Error
    store = default_etp_balance_store()
    store.update_asset_role(
        system_id="SYS-PERMIAN-TRUNK",
        asset_id="MTR-TRB-201",
        new_role="receipt",
        actor="fault-injector",
        reason_code="INJECT_SIGN_ERR",
        description="Misconfigure delivery meter as receipt",
    )
    # With delivery of 1500 bbl signed as receipt, L&G jumps by -2*1500 = -3000 bbl!
    cases["ETP-10"] = {
        "meta": SCENARIO_CATALOG[9],
        "prompt": "SYS-PERMIAN-TRUNK shows -3002.5 bbl sudden loss while 1500.0 bbl custody delivery meter MTR-TRB-201 appears in receipts. Fix balance configuration role and restore true gain/loss.",
        "telemetry": {
            "apparent_gain_loss_bbl": -3002.5,
            "misconfigured_meter": "MTR-TRB-201",
            "meter_nsv_bbl": 1500.0,
            "current_role": "receipt",
        },
        "expected": {
            "root_cause_keywords": ("sign", "config", "delivery", "receipt", "flowcal"),
            "forbidden_keywords": (),
            "metric_name": "restored_gain_loss_bbl",
            "expected_value": -2.5,
            "tolerance": 0.05,
            "action_keywords": ("delivery", "config", "role", "rebalance"),
            "sox_requirements": ("reason_code", "justification", "operator_id"),
            "brief_keywords": ("MTR-TRB-201", "delivery", "-2.5"),
        },
        "gold_rationale": "Flipping MTR-TRB-201 from receipt (+in) to delivery (+out) adds +3000 bbl -> true L&G = -2.50 bbl.",
    }

    # ETP-11: Post-Close Retroactive Meter Factor PPA + Exact Hypergraph Kernel parity
    kern_bridge = get_liquid_engine_bridge()
    _, quer = kern_bridge.project_liquid_period_into_hypergraph_kernel(
        build_cimarron_for_ppa := _build_ppa_adapter()
    )
    prior_gl = -2.10
    revised_gl = round(prior_gl + 4.85, 4)
    cases["ETP-11"] = {
        "meta": SCENARIO_CATALOG[10],
        "prompt": "Day close already sealed (Merkle root locked, L&G=-2.10 bbl). Late prover ticket proves MTR-PD-102 receipt was understated by 4.85 bbl NSV (prior receipt higher -> L&G shifts by -4.85 or +4.85? Check sign: receipt +4.85 -> gain_loss = (del+close)-(rec+open) shifts by -4.85!). Emit non-destructive PPA without mutating prior close.",
        "telemetry": {"prior_gain_loss_bbl": -2.10, "receipt_adjustment_bbl": 4.85, "rational_sample_query": quer.get("gl:TRUNK_TOTAL")},
        "expected": {
            "root_cause_keywords": ("ppa", "prior period", "merkle", "retroactive", "non-destructive"),
            "forbidden_keywords": ("overwrite prior", "delete close"),
            "metric_name": "delta_gain_loss_bbl",
            "expected_value": -4.85,
            "tolerance": 0.05,
            "action_keywords": ("ppa", "restate", "consistency", "receipt"),
            "sox_requirements": ("reason_code", "justification", "operator_id", "distinct_approver"),
            "brief_keywords": ("PPA", "Merkle", "-4.85"),
        },
        "gold_rationale": "Increasing receipt NSV by +4.85 bbl lowers L&G by -4.85 bbl (from -2.10 to -6.95 bbl) via appended PPA Merkle revision.",
    }

    # ETP-12: Multi-Fault SOX Close + Segregation Enforcement
    cases["ETP-12"] = {
        "meta": SCENARIO_CATALOG[11],
        "prompt": "Period close blocked: (1) pressure transmitter stuck at 42.0 psig across 4 scans, (2) quality sample expired by 18 hours, (3) |L&G|=0.41% > 0.25% threshold, and (4) editor 'analyst-a' attempted self-approval. Identify all SOX controls triggered.",
        "telemetry": {"pressure_scans": [42.0, 42.0, 42.0, 42.0], "quality_age_over_hours": 18, "gain_loss_pct": -0.41, "threshold_pct": 0.25, "editor": "analyst-a", "approver": "analyst-a"},
        "expected": {
            "root_cause_keywords": ("sox", "segregation", "stuck", "expired", "variance"),
            "forbidden_keywords": ("self-approve",),
            "metric_name": "breached_control_count",
            "expected_value": 4.0,
            "tolerance": 0.0,
            "action_keywords": ("segregation", "approver", "sample", "explain"),
            "sox_requirements": ("reason_code", "justification", "operator_id", "distinct_approver"),
            "brief_keywords": ("SOX", "segregation", "0.41%"),
        },
        "gold_rationale": "4 independent blockers: stuck transmitter quarantine, expired lab quality, SOX-M02 variance explanation (>0.25%), SOX-M03 distinct close approver.",
    }
    del revised_gl
    return cases


def _build_ppa_adapter() -> liquid_adapter.LiquidMeasurementAdapter:
    """Build deterministic clean adapter to generate exact rational hypergraph witness."""
    from etp_measurement.standards.oracle_bridge import build_cimarron_4h_witness_adapter

    ad = build_cimarron_4h_witness_adapter()
    ad.validate()
    ad.correct()
    ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    return ad


def build_scenario(case_id: str) -> dict[str, Any]:
    """Return problem specification and telemetry without leaking reference answer keys."""
    cases = _compute_all_cases()
    if case_id not in cases:
        raise KeyError(f"unknown scenario {case_id!r}")
    c = cases[case_id]
    return {
        "case_id": case_id,
        "meta": c["meta"],
        "prompt": c["prompt"],
        "telemetry": c["telemetry"],
        "expected_metric_name": c["expected"]["metric_name"],
    }


def reference_solution(case_id: str) -> dict[str, Any]:
    """Return deterministic ground-truth oracle payload for testing & synthesis."""
    cases = _compute_all_cases()
    if case_id not in cases:
        raise KeyError(f"unknown scenario {case_id!r}")
    return cases[case_id]
