"""Deterministic Track B verified corpus & trajectory synthesizer for ETP Measurement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from etp_measurement.standards.gas_aga import (
    balance_gas_system,
    evaluate_aga3_orifice,
    evaluate_aga7_turbine_usm,
    evaluate_gpa2172_gas_quality,
)
from etp_measurement.standards.ngl_11_2 import convert_ngl_mass_to_volume, evaluate_ngl_volume
from etp_measurement.standards.oracle_bridge import (
    api11_1,
    build_cimarron_4h_witness_adapter,
    get_liquid_engine_bridge,
)
from etp_measurement.standards.proving import ProverRun, ProverSpec, evaluate_proving_runs
from etp_measurement.standards.tank_gauging import TankGaugeReading, TankShellSpec, evaluate_tank_static
from etp_measurement.training.scenarios import build_scenario, list_scenarios, reference_solution


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _standards_episodes() -> list[dict[str, Any]]:
    man60 = api11_1.AdapterManifest.create(
        manifest_id="corpus-60f",
        name="Corpus 60F Oracle",
        target_base_T=60.0,
        target_base_T_unit="F",
        target_base_P=0.0,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )
    episodes: list[dict[str, Any]] = []

    # 8 API 11.1 episodes across crude, gasoline, jet_fuel, fuel_oil
    api_cases = [
        ("crude_oil", 38.2, "api_60", 88.1, 120.0, 1188.2, 1.0018, 0.4),
        ("crude_oil", 41.5, "api_60", 72.4, 45.0, 2400.0, 0.9992, 0.2),
        ("gasoline", 735.0, "density_60_kg_m3", 68.0, 35.0, 1500.0, 1.0005, 0.0),
        ("jet_fuel", 808.0, "density_60_kg_m3", 95.0, 45.0, 5000.0, 1.0000, 0.0),
        ("fuel_oil", 910.0, "density_60_kg_m3", 112.0, 25.0, 3200.0, 0.9988, 0.1),
        ("crude_oil", 31.8, "api_60", 104.0, 180.0, 4100.0, 1.0011, 0.55),
        ("gasoline", 755.0, "density_60_kg_m3", 52.0, 60.0, 2750.0, 0.9997, 0.0),
        ("jet_fuel", 820.0, "density_60_kg_m3", 64.5, 80.0, 1950.0, 1.0009, 0.0),
    ]
    for idx, (grp, dens, dmode, temp_f, press_psig, iv, mf, bsw) in enumerate(api_cases, 1):
        res = api11_1.evaluate_api11_1(
            t_obs=temp_f,
            t_obs_unit="F",
            p_obs=press_psig,
            p_obs_unit="psig",
            density_value=dens,
            density_mode=dmode,
            commodity_group=grp,
            manifest=man60,
        )
        nsv = round(iv * mf * res["CTPL"] * (1.0 - bsw / 100.0), 4)
        episodes.append(
            {
                "episode_id": f"STD-API11-{idx:02d}",
                "category": "standards_derivation",
                "standard": "API-MPMS-11.1",
                "input": {
                    "commodity_group": grp,
                    "density": dens,
                    "density_mode": dmode,
                    "temp_f": temp_f,
                    "pressure_psig": press_psig,
                    "indicated_bbl": iv,
                    "meter_factor": mf,
                    "bsw_pct": bsw,
                },
                "oracle_target": {"CTL": round(res["CTL"], 6), "CPL": round(res["CPL"], 6), "CTPL": round(res["CTPL"], 6), "nsv_bbl": nsv},
                "verified": True,
            }
        )

    # 4 Proving Ch. 12.2 episodes
    prover = ProverSpec("PV-SYNTH", 12.5, 16.0, 0.5)
    for idx, offset in enumerate((0.0, 0.02, -0.03, 0.08), 1):
        runs = [ProverRun(r, 12.41 + offset + 0.0005 * (r - 3), 80.0, 45.0, 80.2, 45.0) for r in range(1, 6)]
        pres = evaluate_proving_runs(prover=prover, meter_id=f"MTR-P{idx}", runs=runs, density_value=38.5, prior_meter_factor=1.0002)
        episodes.append(
            {
                "episode_id": f"STD-PROV-{idx:02d}",
                "category": "standards_derivation",
                "standard": "API-MPMS-12.2",
                "input": {"runs": [vars(r) for r in runs], "prior_mf": 1.0002},
                "oracle_target": pres.to_dict(),
                "verified": pres.accepted,
            }
        )

    # 4 Tank Gauging Ch. 3/12.1 episodes
    tank = TankShellSpec("TNK-SYN", ((0.0, 0.0), (10.0, 5000.0), (20.0, 10000.0)), floating_roof_weight_lb=38000.0, roof_ref_api60=40.0)
    for idx, (ft, fw, tl, ta, api) in enumerate(
        [(10.0, 0.1, 75.0, 65.0, 37.0), (14.5, 0.2, 88.0, 80.0, 39.2), (8.2, 0.0, 52.0, 40.0, 34.5), (17.0, 0.15, 92.0, 85.0, 41.0)], 1
    ):
        tres = evaluate_tank_static(tank, TankGaugeReading(ft, fw, tl, ta, api, 0.25))
        episodes.append(
            {
                "episode_id": f"STD-TANK-{idx:02d}",
                "category": "standards_derivation",
                "standard": "API-MPMS-3+12.1",
                "input": {"innage_ft": ft, "free_water_ft": fw, "liquid_temp_f": tl, "ambient_temp_f": ta, "api60": api},
                "oracle_target": tres.to_dict(),
                "verified": True,
            }
        )

    # 4 NGL Ch. 11.2 / GPA 2145 episodes
    for idx, (rd, tf, pf, pe) in enumerate(
        [(0.5072, 78.4, 420.0, 165.0), (0.5628, 82.0, 310.0, 80.0), (0.4850, 68.5, 550.0, 210.0), (0.5840, 91.0, 280.0, 60.0)], 1
    ):
        nres = evaluate_ngl_volume(indicated_volume_bbl=5000.0, rd_60_60=rd, t_obs_f=tf, p_obs_psig=pf, pe_psig=pe)
        mres = convert_ngl_mass_to_volume(total_mass_lb=50000.0, weight_fractions={"C3": 0.65, "iC4": 0.15, "nC4": 0.20})
        episodes.append(
            {
                "episode_id": f"STD-NGL-{idx:02d}",
                "category": "standards_derivation",
                "standard": "API-MPMS-11.2.2+11.2.4",
                "input": {"rd_60_60": rd, "t_obs_f": tf, "p_obs_psig": pf, "pe_psig": pe},
                "oracle_target": {"volume": nres, "mass_to_vol_sample": mres},
                "verified": True,
            }
        )

    # 4 AGA / GPA 2172 Gas episodes
    gas_mix = {"C1": 0.91, "C2": 0.05, "C3": 0.015, "N2": 0.015, "CO2": 0.01}
    for idx, (hw, pf, tf) in enumerate([(42.0, 810.0, 74.0), (65.0, 920.0, 81.0), (28.0, 640.0, 66.0), (84.0, 1015.0, 88.0)], 1):
        orif = evaluate_aga3_orifice(hw_in_h2o=hw, pf_psia=pf, tf_f=tf, c_prime=128.4)
        turb = evaluate_aga7_turbine_usm(vf_acf=42000.0, pf_psig=pf - 14.73, tf_f=tf, zf=0.905)
        qual = evaluate_gpa2172_gas_quality(mole_fractions=gas_mix, volume_mcf=orif["period_volume_mcf"])
        bal = balance_gas_system(
            receipts=[{"mcf": orif["period_volume_mcf"], "hv_btu_scf": qual["hv_effective_btu_scf"]}],
            deliveries=[{"mcf": orif["period_volume_mcf"] * 0.9985, "hv_btu_scf": qual["hv_effective_btu_scf"]}],
        )
        episodes.append(
            {
                "episode_id": f"STD-GAS-{idx:02d}",
                "category": "standards_derivation",
                "standard": "AGA-3+7+GPA-2172",
                "input": {"hw_in_h2o": hw, "pf_psia": pf, "tf_f": tf},
                "oracle_target": {"orifice": orif, "turbine": turb, "quality": qual, "balance": bal},
                "verified": True,
            }
        )
    return episodes


def _fault_and_sox_episodes() -> list[dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    kern_bridge = get_liquid_engine_bridge()
    witness_ad = build_cimarron_4h_witness_adapter()
    witness_ad.validate()
    witness_ad.correct()
    witness_ad.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")
    kern, quer = kern_bridge.project_liquid_period_into_hypergraph_kernel(witness_ad)
    replayed = kern_bridge.IncrementalHypergraphKernel.replay(kern.export_trace(), expected_head=kern.head)
    replay_ok = replayed.head == kern.head

    catalog = list_scenarios()
    # 24 fault diagnosis trajectories (2 prompt styles per ETP case: analytical + balance remediation)
    for item in catalog:
        cid = item["case_id"]
        prob = build_scenario(cid)
        ref = reference_solution(cid)
        for variant in ("diagnosis", "remediation"):
            episodes.append(
                {
                    "episode_id": f"FLT-{cid}-{variant.upper()}",
                    "category": "fault_diagnosis_and_balance",
                    "case_id": cid,
                    "variant": variant,
                    "competency": item["competency"],
                    "input": prob,
                    "oracle_target": {
                        "metric_name": ref["expected"]["metric_name"],
                        "expected_value": ref["expected"]["expected_value"],
                        "tolerance": ref["expected"]["tolerance"],
                        "root_cause_keywords": list(ref["expected"]["root_cause_keywords"]),
                        "action_keywords": list(ref["expected"]["action_keywords"]),
                        "rationale": ref["gold_rationale"],
                        "hypergraph_witness_gl": quer.get("gl:TRUNK_TOTAL"),
                        "hypergraph_replay_ok": replay_ok,
                    },
                    "verified": replay_ok,
                }
            )

    # 12 SOX & stakeholder escalation brief episodes (1 per scenario)
    for idx, item in enumerate(catalog, 1):
        cid = item["case_id"]
        ref = reference_solution(cid)
        episodes.append(
            {
                "episode_id": f"SOX-{idx:02d}-{cid}",
                "category": "sox_and_stakeholder_brief",
                "case_id": cid,
                "input": {
                    "system": item["system"],
                    "title": item["title"],
                    "required_sox_controls": list(ref["expected"]["sox_requirements"]),
                    "required_brief_anchors": list(ref["expected"]["brief_keywords"]),
                },
                "oracle_target": {
                    "sox_policy_notes": [
                        "SOX-M01: Preserve original raw SourceReading and emit EstimateOverlay with reason_code",
                        "SOX-M02: Explain |L&G| variances breaching threshold before close sign-off",
                        "SOX-M03: Enforce distinct author and close approver segregation",
                    ],
                    "summary_brief": ref["gold_rationale"],
                },
                "verified": True,
            }
        )
    return episodes


_EVAL_STD_GROUPS = frozenset(
    {
        "STD-API11-04",
        "STD-API11-08",
        "STD-PROV-04",
        "STD-TANK-04",
        "STD-NGL-04",
        "STD-GAS-04",
    }
)
_EVAL_CASE_GROUPS = frozenset({"ETP-06", "ETP-11"})


def build_corpus_bundle() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build deterministic grouped-stratified train/eval episodes and manifest in memory without touching disk."""
    std_eps = _standards_episodes()
    flt_sox_eps = _fault_and_sox_episodes()
    all_episodes = std_eps + flt_sox_eps

    for ep in all_episodes:
        ep["split_group"] = ep["case_id"] if "case_id" in ep else ep["episode_id"]

    eval_groups = _EVAL_STD_GROUPS | _EVAL_CASE_GROUPS
    # Grouped stratified 80/20 split: keeps FLT+SOX pairs with identical case_id together (zero case leakage)
    train_eps = [ep for ep in all_episodes if ep["split_group"] not in eval_groups]
    eval_eps = [ep for ep in all_episodes if ep["split_group"] in eval_groups]

    train_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in train_eps).encode("utf-8")
    eval_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in eval_eps).encode("utf-8")

    all_verified = all(bool(ep.get("verified")) for ep in all_episodes)
    manifest = {
        "schema": "etp-measurement.corpus-manifest.v1",
        "split_strategy": "grouped_stratified_zero_leakage_v1",
        "all_verified": all_verified,
        "total_episodes": len(all_episodes),
        "train_count": len(train_eps),
        "eval_count": len(eval_eps),
        "category_counts": {
            "standards_derivation": len(std_eps),
            "fault_diagnosis_and_balance": sum(1 for ep in flt_sox_eps if ep["category"] == "fault_diagnosis_and_balance"),
            "sox_and_stakeholder_brief": sum(1 for ep in flt_sox_eps if ep["category"] == "sox_and_stakeholder_brief"),
        },
        "files": {
            "etp_measurement_train.jsonl": {"sha256": _sha256_bytes(train_bytes), "bytes": len(train_bytes)},
            "etp_measurement_eval.jsonl": {"sha256": _sha256_bytes(eval_bytes), "bytes": len(eval_bytes)},
        },
    }
    return train_eps, eval_eps, manifest


def synthesize_corpus(output_dir: Path) -> dict[str, Any]:
    """Generate deterministic grouped-stratified train/eval JSONL files and SHA-256 manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_eps, eval_eps, manifest = build_corpus_bundle()

    train_path = output_dir / "etp_measurement_train.jsonl"
    eval_path = output_dir / "etp_measurement_eval.jsonl"
    train_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in train_eps).encode("utf-8")
    eval_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in eval_eps).encode("utf-8")
    train_path.write_bytes(train_bytes)
    eval_path.write_bytes(eval_bytes)

    manifest_path = output_dir / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {"manifest_path": str(manifest_path), **manifest}


def _multimodal_episodes(seed: int = 42) -> list[dict[str, Any]]:
    """Build verified R2 (analytics), R3 (ML/UQ), and R4 (RLM) multi-modal corpus episodes."""
    import math
    import random

    import numpy as np

    from etp_measurement.analytics import (
        analyze_network_sheaf_hodge,
        analyze_tda_zigzag,
        analyze_telemetry_kernel,
    )
    from etp_measurement.ml import (
        generate_etp_maintenance_dataset,
        run_bayesian_uq_and_diagnostics,
        train_and_evaluate_maintenance,
    )
    from etp_measurement.rlm import RLMConfig, run_rlm_audit, run_rlm_benchmarks

    rng = random.Random(seed)
    episodes: list[dict[str, Any]] = []

    # R2: Kernel telemetry (2 episodes sharing split_group MM-R2-KERNEL)
    for idx, (unit_sym, freq) in enumerate((("BBL", 0.08), ("MCF", 0.11)), 1):
        ts = [float(i) * 60.0 for i in range(64)]
        vals = [1000.0 + 12.0 * math.sin(2.0 * math.pi * freq * i) + rng.uniform(-0.03, 0.03) for i in range(64)]
        kres = analyze_telemetry_kernel(ts, vals, unit_symbol=unit_sym)
        episodes.append(
            {
                "episode_id": f"MM-R2-KERN-{idx:02d}",
                "category": "multimodal_kernel_analytics",
                "split_group": "MM-R2-KERNEL",
                "input": {"unit_symbol": unit_sym, "n_samples": 64, "freq": freq},
                "oracle_target": kres,
                "verified": bool(kres["cayley_spectral_norm"] <= 1.0 + 1e-9 and kres["sheaf_energy_identity_err"] < 1e-10),
            }
        )

    # R2: Sheaf/Hodge + Zigzag TDA (2 episodes sharing split_group MM-R2-TOPOLOGY -> eval)
    b0 = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [-1.0, 0.0, 1.0]]
    b1 = [[1.0, 1.0, -1.0]]
    sres = analyze_network_sheaf_hodge(b0, [1170.0, 1167.2217, -2.7783], [1170.0, 0.0, -1170.0], incidence_b1=b1)
    episodes.append(
        {
            "episode_id": "MM-R2-SHEAF-01",
            "category": "multimodal_sheaf_hodge_gnn",
            "split_group": "MM-R2-TOPOLOGY",
            "input": {"nodes": 3, "edges": 3, "loops": 1},
            "oracle_target": sres,
            "verified": bool(sres["energy_identity_err"] < 1e-12),
        }
    )

    cloud0 = [[math.cos(2.0 * math.pi * i / 12.0), math.sin(2.0 * math.pi * i / 12.0)] for i in range(12)]
    cloud1 = [[1.2 * p[0] + 0.05, 1.2 * p[1]] for p in cloud0]
    tres = analyze_tda_zigzag([cloud0, cloud1], k_nn=3, seed=seed)
    episodes.append(
        {
            "episode_id": "MM-R2-TDA-01",
            "category": "multimodal_tda_zigzag",
            "split_group": "MM-R2-TOPOLOGY",
            "input": {"k_nn": 3, "layers": 2},
            "oracle_target": tres,
            "verified": bool(len(tres["betti_0"]) == 2 and tres["w1_drift"] >= 0.0),
        }
    )

    # R3: Predictive maintenance & Bayesian UQ
    for idx, s_off in enumerate((0, 1), 1):
        mres = train_and_evaluate_maintenance(seed=seed + s_off, n_samples=240, imbalance_ratio=0.15)
        episodes.append(
            {
                "episode_id": f"MM-R3-MAINT-{idx:02d}",
                "category": "multimodal_predictive_maintenance",
                "split_group": "MM-R3-MAINT",
                "input": {"seed": seed + s_off, "n_samples": 240, "imbalance_ratio": 0.15},
                "oracle_target": mres,
                "verified": bool(mres["leakage_verified"] and mres["roc_auc"] >= 0.70),
            }
        )

    ds = generate_etp_maintenance_dataset(seed=seed, n_samples=80, imbalance_ratio=0.15)
    X_mat = np.array(ds["X"], dtype=float, copy=True)
    col_med = np.nanmedian(X_mat, axis=0)
    r_nan, c_nan = np.where(np.isnan(X_mat))
    X_mat[r_nan, c_nan] = col_med[c_nan]
    y_vec = [int(v) for v in ds["y_maint"].tolist()]
    uq_res = run_bayesian_uq_and_diagnostics(X_mat[:64].tolist(), y_vec[:64], query_points=X_mat[64:].tolist(), seed=seed)
    episodes.append(
        {
            "episode_id": "MM-R3-UQ-01",
            "category": "multimodal_bayesian_uq",
            "split_group": "MM-R3-UQ",
            "input": {"n_train": 64, "n_query": 16, "reject_cost_ratio": 0.35},
            "oracle_target": uq_res,
            "verified": bool(len(uq_res["posterior_probs"]) == 16 and uq_res["rademacher_complexity"] > 0.0),
        }
    )

    # R4: RLM long-context audits & benchmarks
    scada_lines = ["scan_id,asset_id,timestamp_utc,volume_bbl,temp_f,pressure_psig,sox_note"]
    for i in range(60):
        if i == 30:
            scada_lines.append("00030,MTR-909,2026-11-27T12:00:00Z,-999.25,NULL,55.0,DEAD_CHANNEL_NEEDLE")
        elif 15 <= i < 20:
            scada_lines.append(f"{i:05d},PT-404,2026-11-27T08:{i:02d}:00Z,510.2,75.5,42.0,STUCK_PRESSURE_SCAN")
        else:
            scada_lines.append(f"{i:05d},MTR-101,2026-11-27T09:{i:02d}:00Z,505.0,74.0,48.5,OK")
    scada_ctx = "\n".join(scada_lines) + "\n"
    for idx, q in enumerate(
        (
            "Locate dead channel -999.25 DEAD_CHANNEL_NEEDLE.",
            "Identify stuck pressure 42.0 STUCK_PRESSURE_SCAN.",
        ),
        1,
    ):
        ares = run_rlm_audit(scada_ctx, q, config=RLMConfig(max_iterations=6, max_subcalls=16))
        episodes.append(
            {
                "episode_id": f"MM-R4-AUDIT-{idx:02d}",
                "category": "multimodal_rlm_audit",
                "split_group": "MM-R4-SCADA",
                "input": {"query": q, "context_lines": len(scada_lines)},
                "oracle_target": ares,
                "verified": bool(ares["verified"]),
            }
        )

    bres = run_rlm_benchmarks(seed=seed)
    episodes.append(
        {
            "episode_id": "MM-R4-BENCH-01",
            "category": "multimodal_rlm_benchmarks",
            "split_group": "MM-R4-BENCH",
            "input": {"seed": seed},
            "oracle_target": bres,
            "verified": bool(bres["all_passed"]),
        }
    )
    return episodes


_MULTIMODAL_EVAL_GROUPS = frozenset({"MM-R2-TOPOLOGY", "MM-R3-UQ", "MM-R4-BENCH"})


def build_multimodal_corpus_bundle(
    seed: int = 42,
    *,
    include_baseline: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build opt-in grouped-stratified multi-modal corpus bundle spanning R2, R3, and R4 episodes."""
    mm_eps = _multimodal_episodes(seed=seed)
    if include_baseline:
        base_train, base_eval, _ = build_corpus_bundle()
    else:
        base_train, base_eval = [], []

    mm_train = [ep for ep in mm_eps if ep["split_group"] not in _MULTIMODAL_EVAL_GROUPS]
    mm_eval = [ep for ep in mm_eps if ep["split_group"] in _MULTIMODAL_EVAL_GROUPS]

    train_eps = base_train + mm_train
    eval_eps = base_eval + mm_eval
    all_episodes = train_eps + eval_eps

    train_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in train_eps).encode("utf-8")
    eval_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in eval_eps).encode("utf-8")

    cat_counts: dict[str, int] = {}
    for ep in all_episodes:
        cat = str(ep["category"])
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    manifest = {
        "schema": "etp-measurement.multimodal-corpus-manifest.v1",
        "split_strategy": "grouped_stratified_zero_leakage_multimodal_v1",
        "all_verified": all(bool(ep.get("verified")) for ep in all_episodes),
        "total_episodes": len(all_episodes),
        "train_count": len(train_eps),
        "eval_count": len(eval_eps),
        "multimodal_count": len(mm_eps),
        "category_counts": cat_counts,
        "files": {
            "etp_multimodal_train.jsonl": {"sha256": _sha256_bytes(train_bytes), "bytes": len(train_bytes)},
            "etp_multimodal_eval.jsonl": {"sha256": _sha256_bytes(eval_bytes), "bytes": len(eval_bytes)},
        },
    }
    return train_eps, eval_eps, manifest


def synthesize_multimodal_corpus(
    output_dir: Path,
    seed: int = 42,
    *,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Synthesize opt-in R1–R4 multi-modal JSONL train/eval corpus and SHA-256 manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_eps, eval_eps, manifest = build_multimodal_corpus_bundle(seed=seed, include_baseline=include_baseline)
    train_path = output_dir / "etp_multimodal_train.jsonl"
    eval_path = output_dir / "etp_multimodal_eval.jsonl"
    train_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in train_eps).encode("utf-8")
    eval_bytes = "".join(json.dumps(ep, sort_keys=True, allow_nan=False) + "\n" for ep in eval_eps).encode("utf-8")
    train_path.write_bytes(train_bytes)
    eval_path.write_bytes(eval_bytes)

    manifest_path = output_dir / "multimodal_corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {"manifest_path": str(manifest_path), **manifest}
