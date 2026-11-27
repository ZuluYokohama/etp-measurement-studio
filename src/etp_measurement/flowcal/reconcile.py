"""EFM/SCADA ingestion, sensor quarantine (`-999.25`/stuck/`NULL != 60 F`), and ticket reconciliation."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from typing import Any

DEAD_CHANNEL_SENTINEL = -999.25


@dataclass(frozen=True)
class ScadaScanRow:
    asset_id: str
    scan_time: str
    volume_bbl: float | None
    temp_f: float | None
    pressure_psig: float | None
    source_tag: str = "SCADA"


def _parse_opt_num(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text or text.upper() in {"NULL", "NA", "N/A", "NAN", "NONE"}:
        return None
    val = float(text)
    if abs(val - DEAD_CHANNEL_SENTINEL) < 1e-6:
        return DEAD_CHANNEL_SENTINEL
    return val


def parse_scada_csv(csv_text: str) -> list[ScadaScanRow]:
    """Parse EFM/SCADA CSV export keeping missing/null values strictly distinct from 0 or 60 F."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    rows: list[ScadaScanRow] = []
    for row in reader:
        rows.append(
            ScadaScanRow(
                asset_id=row["asset_id"].strip(),
                scan_time=row["scan_time"].strip(),
                volume_bbl=_parse_opt_num(row.get("volume_bbl")),
                temp_f=_parse_opt_num(row.get("temp_f")),
                pressure_psig=_parse_opt_num(row.get("pressure_psig")),
                source_tag=(row.get("source_tag") or "SCADA").strip(),
            )
        )
    return rows


def screen_scada_quarantine(rows: list[ScadaScanRow]) -> dict[str, list[str]]:
    """Detect NAE-style dead `-999.25` channels, missing RTDs, and zero-variance stuck transmitters."""
    by_asset: dict[str, list[ScadaScanRow]] = {}
    flags: dict[str, list[str]] = {}
    for row in rows:
        by_asset.setdefault(row.asset_id, []).append(row)

    for asset_id, series in sorted(by_asset.items()):
        asset_flags: list[str] = []
        temps: list[float] = []
        press: list[float] = []
        for s in series:
            if s.volume_bbl is None:
                asset_flags.append(f"{s.scan_time}: missing volume")
            elif abs(s.volume_bbl - DEAD_CHANNEL_SENTINEL) < 1e-6:
                asset_flags.append(f"{s.scan_time}: dead channel sentinel -999.25 on volume")
            if s.temp_f is None:
                asset_flags.append(f"{s.scan_time}: missing temperature (withheld; never default to 60 F)")
            elif abs(s.temp_f - DEAD_CHANNEL_SENTINEL) < 1e-6:
                asset_flags.append(f"{s.scan_time}: dead channel sentinel -999.25 on temperature")
            else:
                temps.append(s.temp_f)
            if s.pressure_psig is None:
                asset_flags.append(f"{s.scan_time}: missing pressure")
            elif abs(s.pressure_psig - DEAD_CHANNEL_SENTINEL) < 1e-6:
                asset_flags.append(f"{s.scan_time}: dead channel sentinel -999.25 on pressure")
            else:
                press.append(s.pressure_psig)

        if len(temps) >= 3 and max(temps) - min(temps) <= 1e-9:
            asset_flags.append(f"zero-variance stuck temperature transmitter ({temps[0]:.2f} F across {len(temps)} scans)")
        if len(press) >= 3 and max(press) - min(press) <= 1e-9 and press[0] != 0.0:
            asset_flags.append(f"zero-variance stuck pressure transmitter ({press[0]:.2f} psig across {len(press)} scans)")
        if asset_flags:
            flags[asset_id] = asset_flags
    return flags


def reconcile_tickets_vs_scada(
    *,
    tickets: list[dict[str, Any]],
    scada_rows: list[ScadaScanRow],
    tolerance_pct: float = 0.25,
) -> dict[str, Any]:
    """Compare manual/custody tickets against SCADA totals with quarantine diagnostics."""
    quarantine = screen_scada_quarantine(scada_rows)
    scada_totals: dict[str, float] = {}
    has_missing_scada: dict[str, bool] = {}
    for row in scada_rows:
        if row.volume_bbl is None or abs(row.volume_bbl - DEAD_CHANNEL_SENTINEL) < 1e-6:
            has_missing_scada[row.asset_id] = True
            continue
        scada_totals[row.asset_id] = scada_totals.get(row.asset_id, 0.0) + row.volume_bbl

    results: list[dict[str, Any]] = []
    breach_count = 0
    for tk in tickets:
        aid = tk["asset_id"]
        tk_vol = float(tk["ticket_nsv_bbl"])
        sc_vol = scada_totals.get(aid)
        q_flags = quarantine.get(aid, [])
        if sc_vol is None or has_missing_scada.get(aid):
            breach_count += 1
            results.append(
                {
                    "ticket_id": tk["ticket_id"],
                    "asset_id": aid,
                    "ticket_nsv_bbl": round(tk_vol, 4),
                    "scada_volume_bbl": round(sc_vol, 4) if sc_vol is not None else None,
                    "delta_bbl": None,
                    "delta_pct": None,
                    "within_tolerance": False,
                    "status": "QUARANTINED_SCADA_MISSING",
                    "quarantine_flags": q_flags,
                }
            )
            continue

        delta_bbl = tk_vol - sc_vol
        denom = max(abs(tk_vol), abs(sc_vol), 1e-9)
        delta_pct = (delta_bbl / denom) * 100.0
        within = abs(delta_pct) <= tolerance_pct and not q_flags
        if not within:
            breach_count += 1
        results.append(
            {
                "ticket_id": tk["ticket_id"],
                "asset_id": aid,
                "ticket_nsv_bbl": round(tk_vol, 4),
                "scada_volume_bbl": round(sc_vol, 4),
                "delta_bbl": round(delta_bbl, 4),
                "delta_pct": round(delta_pct, 4),
                "within_tolerance": within,
                "status": "RECONCILED" if within else "VARIANCE_INVESTIGATION",
                "quarantine_flags": q_flags,
            }
        )

    return {
        "tolerance_pct": tolerance_pct,
        "item_count": len(results),
        "breach_count": breach_count,
        "passed": breach_count == 0,
        "items": results,
    }
