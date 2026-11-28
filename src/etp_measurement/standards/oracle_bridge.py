"""Read-only oracle bridge binding HaDukeNN v1.5.0 liquid modules & Holdfast Cimarron 4-H witness."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

V150_SRC_DIR = Path(
    os.environ.get("ETP_V150_SRC_DIR", str(Path.home() / "HaDukeNN_LLM-v1.5.0-liquid-measurement-scene" / "src"))
)
HOLDFAST_DIR = Path(os.environ.get("ETP_HOLDFAST_DIR", str(Path.home() / "holdfast")))


def ensure_v150_on_path() -> Path:
    """Insert unpacked v1.5.0 `src` directory on sys.path without mutating upstream files."""
    resolved = str(V150_SRC_DIR.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)
    return V150_SRC_DIR


ensure_v150_on_path()

from sheaf_verify import api11_1, liquid_adapter, liquid_scene_ops  # noqa: E402

__all__ = [
    "HOLDFAST_DIR",
    "V150_SRC_DIR",
    "api11_1",
    "build_cimarron_4h_witness_adapter",
    "ensure_v150_on_path",
    "get_liquid_engine_bridge",
    "liquid_adapter",
    "liquid_scene_ops",
    "verify_holdfast_cimarron_parity",
]


def get_liquid_engine_bridge():
    """Lazily import `hadukenn_core.liquid_engine_bridge` (optional `numpy` dependency)."""
    ensure_v150_on_path()
    from hadukenn_core import liquid_engine_bridge

    return liquid_engine_bridge


def _half_away_cents(value: float) -> int:
    """Round to integer 0.01 bbl cents using commercial half-away-from-zero semantics."""
    sign = -1 if value < 0 else 1
    scaled = abs(value) * 100.0
    cents = int(scaled + 0.5 + 1e-12)
    return sign * cents


def build_cimarron_4h_witness_adapter(
    *,
    settlement_manifest: api11_1.AdapterManifest | None = None,
) -> liquid_adapter.LiquidMeasurementAdapter:
    """Construct Holdfast's Cimarron 4-H operating day inside `LiquidMeasurementAdapter`."""
    rules = liquid_adapter.ValidationRuleSet.create(
        ruleset_id="cimarron-crude-v1",
        version="1.0.0",
        min_temp_f=32.0,
        max_temp_f=180.0,
        max_pressure_psig=1440.0,
        max_bsw_pct=3.0,
        unaccounted_balance_threshold_pct=0.5,
    )
    adapter = liquid_adapter.LiquidMeasurementAdapter(
        adapter_id="cimarron-4h-witness",
        ruleset=rules,
        settlement_manifest=settlement_manifest,
        hierarchy={"SYS-CIMARRON-4H": []},
        clock_time="2026-11-27T06:00:00Z",
    )

    strap = api11_1.StrappingTable.create(
        strapping_id="STRAP-T101",
        asset_id="T-101",
        points=[(0.0, 0.0), (2.0, 186.4), (4.0, 378.2), (6.0, 572.8), (8.0, 768.6), (10.0, 966.1), (12.0, 1165.4)],
        shell_expansion_per_f=0.0,
        observation_time="2026-11-26T06:00:00Z",
        ingestion_time="2026-11-26T06:00:00Z",
    )
    adapter.ingest_strapping_table(strap)

    qs = liquid_adapter.QualitySample.create(
        sample_id="Q-2026-331",
        commodity_group="crude_oil",
        api_or_density=38.2,
        density_mode="api_60",
        bsw_pct=0.4,
        applicable_assets=("SYS-CIMARRON-4H", "WH-4H", "TK-1881", "LACT-7", "T-101", "LP-4"),
        valid_from="2026-11-20T00:00:00Z",
        valid_to="2026-12-04T00:00:00Z",
        observation_time="2026-11-26T06:00:00Z",
        ingestion_time="2026-11-26T06:00:00Z",
        component_mole_pct={"N2": 0.21, "CO2": 0.18, "C1": 0.42, "C2": 0.61, "C3": 1.84, "iC4": 0.77, "nC4": 2.15, "C5+": 93.82},
    )
    adapter.ingest_quality_sample(qs)

    for fid, mid, factor, efrom, eto, ptick, pvol in (
        ("MF-WH-4H", "WH-4H", 0.9996, "2026-09-02T00:00:00Z", "2026-12-15T00:00:00Z", "PV-4418", 12.0042),
        ("MF-LACT-7", "LACT-7", 1.0018, "2026-10-01T00:00:00Z", "2027-01-15T00:00:00Z", "PV-4502", 8.5011),
        ("MF-TK-1881", "TK-1881", 1.0, "2026-11-26T14:10:00Z", "2026-11-26T15:05:00Z", "TICKET-STATED", 1.0),
        ("MF-IDENTITY-T101", "T-101", 1.0, "2020-01-01T00:00:00Z", "2099-01-01T00:00:00Z", "IDENTITY", 1.0),
        ("MF-IDENTITY-LP4", "LP-4", 1.0, "2020-01-01T00:00:00Z", "2099-01-01T00:00:00Z", "IDENTITY", 1.0),
    ):
        adapter.ingest_meter_factor(
            liquid_adapter.MeterFactor.create(
                factor_id=fid,
                meter_id=mid,
                factor=factor,
                effective_from=efrom,
                effective_to=eto,
                observation_time=efrom,
                ingestion_time=efrom,
                proving_ticket_ref=ptick,
                prover_volume=pvol,
            )
        )

    movements = [
        ("WH-4H", "Coriolis", "2026-11-27T06:00:00Z", 1264.8, 92.6, 64.0, "meter", "receipt", "MF-WH-4H", None),
        ("TK-1881", "truck_scale", "2026-11-26T14:40:00Z", 142.0, 78.0, 0.0, "truck", "receipt", "MF-TK-1881", None),
        ("LACT-7", "turbine", "2026-11-27T06:00:00Z", 1188.2, 88.1, 120.0, "meter", "delivery", "MF-LACT-7", None),
        ("T-101", "tank_gauge", "2026-11-26T06:00:00Z", None, 86.4, 0.0, "tank", "inventory_open", "MF-IDENTITY-T101", 6.2),
        ("T-101", "tank_gauge", "2026-11-27T06:00:00Z", None, 84.2, 0.0, "tank", "inventory_close", "MF-IDENTITY-T101", 8.35),
        ("LP-4", "Coriolis", "2026-11-26T06:00:00Z", 22.4, 90.1, 48.0, "meter", "inventory_open", "MF-IDENTITY-LP4", None),
        ("LP-4", "Coriolis", "2026-11-27T06:00:00Z", 21.15, 87.4, 46.0, "meter", "inventory_close", "MF-IDENTITY-LP4", None),
    ]
    for idx, (mid, mtype, obs_t, iv, t_f, p_psig, ttype, direction, mf_id, g_ft) in enumerate(movements, 1):
        rid = f"RD-{idx:02d}-{mid}"
        tid = f"TK-{idx:02d}-{mid}-{direction}"
        if g_ft is not None:
            iv_computed = strap.interpolate_bbl(g_ft)
            r_obj = liquid_adapter.SourceReading.create(
                reading_id=rid,
                meter_id=mid,
                meter_type=mtype,
                method="discrete",
                observation_time=obs_t,
                ingestion_time=obs_t,
                indicated_volume=iv_computed,
                T=t_f,
                P=p_psig,
                source_refs=(strap.content_hash,),
            )
            adapter.ingest_reading(r_obj)
            adapter.ingest_ticket(
                liquid_adapter.Ticket.create(
                    ticket_id=tid,
                    ticket_type="tank",
                    asset_id=mid,
                    system_id="SYS-CIMARRON-4H",
                    direction=direction,
                    start_time="2026-11-26T06:00:00Z",
                    end_time="2026-11-27T06:00:00Z",
                    observation_time=obs_t,
                    ingestion_time=obs_t,
                    reading_refs=(rid,),
                    strapping_ref="STRAP-T101",
                    open_gauge_ft=g_ft,
                    close_gauge_ft=g_ft,
                    quality_ref="Q-2026-331",
                    meter_factor_ref=mf_id,
                )
            )
        else:
            r_obj = liquid_adapter.SourceReading.create(
                reading_id=rid,
                meter_id=mid,
                meter_type=mtype,
                method="discrete",
                observation_time=obs_t,
                ingestion_time=obs_t,
                indicated_volume=iv,
                T=t_f,
                P=p_psig,
            )
            adapter.ingest_reading(r_obj)
            adapter.ingest_ticket(
                liquid_adapter.Ticket.create(
                    ticket_id=tid,
                    ticket_type=ttype,
                    asset_id=mid,
                    system_id="SYS-CIMARRON-4H",
                    direction=direction,
                    start_time="2026-11-26T06:00:00Z",
                    end_time="2026-11-27T06:00:00Z",
                    observation_time=obs_t,
                    ingestion_time=obs_t,
                    reading_refs=(rid,),
                    quality_ref="Q-2026-331",
                    meter_factor_ref=mf_id,
                )
            )
    return adapter


def verify_holdfast_cimarron_parity() -> dict[str, Any]:
    """Cross-check Python `api11_1` + `LiquidMeasurementAdapter` against Holdfast 2004 & Cimarron 4-H witnesses."""
    manifest_60 = api11_1.AdapterManifest.create(
        manifest_id="man-60f-unrounded",
        name="Cimarron 60F Commercial",
        target_base_T=60.0,
        target_base_T_unit="F",
        target_base_P=0.0,
        target_base_P_unit="psig",
        rounding_mode="unrounded_addendum2",
    )
    witness_eval = api11_1.evaluate_api11_1(
        t_obs=26.8,
        t_obs_unit="C",
        p_obs=0.0,
        p_obs_unit="psig",
        density_value=823.7,
        density_mode="observed_density_kg_m3",
        commodity_group="crude_oil",
        manifest=manifest_60,
    )
    rho60_ok = abs(witness_eval["rho_60_kg_m3"] - 832.024) < 0.01
    ctl_ok = abs(witness_eval["CTL"] - 0.989995) < 1e-5

    manifest_5dec = api11_1.AdapterManifest.create(
        manifest_id="man-60f-5dec",
        name="Holdfast 5-dec CTPL witness",
        target_base_T=60.0,
        target_base_T_unit="F",
        target_base_P=0.0,
        target_base_P_unit="psig",
        rounding_mode="printed_table_5dec",
        is_contractual_settlement_manifest=True,
    )
    adapter = build_cimarron_4h_witness_adapter()
    adapter.validate()
    adapter.correct()
    balances, _ = adapter.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")

    adapter_5dec = build_cimarron_4h_witness_adapter(settlement_manifest=manifest_5dec)
    adapter_5dec.validate()
    adapter_5dec.correct()
    balances_5dec, _ = adapter_5dec.balance(period_start="2026-11-26T06:00:00Z", period_end="2026-11-27T06:00:00Z")

    lact_ticket = adapter.tickets["TK-03-LACT-7-delivery"]
    lact_sv_unrounded = adapter.standard_volumes[lact_ticket.settlement_volume_ref]
    lact_sv_5dec = adapter_5dec.standard_volumes[adapter_5dec.tickets["TK-03-LACT-7-delivery"].settlement_volume_ref]
    bal_unrounded = balances["SYS-CIMARRON-4H"]
    bal_5dec = balances_5dec["SYS-CIMARRON-4H"]

    # Holdfast uses 5-dec CTPL and 0.01 bbl rounding per ticket ("half-away-from-zero; oil = gross - water")
    lact_nsv_holdfast_cents = _half_away_cents(lact_sv_5dec.gross_standard) - _half_away_cents(
        lact_sv_5dec.gross_standard * 0.004
    )
    lact_nsv_5dec_rounded = lact_nsv_holdfast_cents / 100.0
    lact_parity_ok = abs(lact_nsv_5dec_rounded - 1169.95) <= 0.02
    lg_parity_ok = abs(bal_5dec.gain_loss_nsv - (-2.77)) <= 0.05

    return {
        "passed": rho60_ok and ctl_ok and lact_parity_ok and lg_parity_ok,
        "api11_1_2004_witness": {
            "rho_60_kg_m3": round(witness_eval["rho_60_kg_m3"], 6),
            "expected_rho_60_kg_m3": 832.024,
            "ctl": round(witness_eval["CTL"], 6),
            "expected_ctl": 0.989995,
            "rho60_ok": rho60_ok,
            "ctl_ok": ctl_ok,
        },
        "cimarron_4h_witness": {
            "lact_7_nsv_unrounded_bbl": round(lact_sv_unrounded.net_standard, 4),
            "lact_7_nsv_5dec_cents_bbl": lact_nsv_5dec_rounded,
            "expected_holdfast_lact_7_nsv_bbl": 1169.95,
            "system_gain_loss_unrounded_bbl": round(bal_unrounded.gain_loss_nsv, 4),
            "system_gain_loss_5dec_bbl": round(bal_5dec.gain_loss_nsv, 4),
            "expected_holdfast_gain_loss_bbl": -2.77,
            "lact_parity_ok": lact_parity_ok,
            "lg_parity_ok": lg_parity_ok,
        },
    }
