"""EFM/SCADA ingestion, sensor quarantine (`-999.25`/stuck/`NULL != 60 F`), and ticket reconciliation."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from typing import Any

DEAD_CHANNEL_SENTINEL = -999.25


@dataclass(frozen=True)
class ScadaScanRow:
    """Single parsed EFM/SCADA telemetry scan row with explicit nullable channels."""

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
    if not math.isfinite(val):
        raise ValueError(f"non-finite SCADA numeric value: {raw!r}")
    if abs(val - DEAD_CHANNEL_SENTINEL) < 1e-6:
        return DEAD_CHANNEL_SENTINEL
    return val


def parse_scada_csv(csv_text: str) -> list[ScadaScanRow]:
    """Parse EFM/SCADA CSV export keeping missing/null values strictly distinct from 0 or 60 F."""
    stripped = csv_text.strip()
    if not stripped:
        raise ValueError("SCADA CSV input is empty")
    reader = csv.DictReader(io.StringIO(stripped))
    if not reader.fieldnames or not {"asset_id", "scan_time"}.issubset(set(reader.fieldnames)):
        raise ValueError("SCADA CSV must include 'asset_id' and 'scan_time' columns")
    rows: list[ScadaScanRow] = []
    for idx, row in enumerate(reader, start=1):
        raw_asset = row.get("asset_id")
        raw_time = row.get("scan_time")
        if raw_asset is None or not raw_asset.strip() or raw_time is None or not raw_time.strip():
            raise ValueError(f"SCADA CSV row {idx} missing required 'asset_id' or 'scan_time'")
        rows.append(
            ScadaScanRow(
                asset_id=raw_asset.strip(),
                scan_time=raw_time.strip(),
                volume_bbl=_parse_opt_num(row.get("volume_bbl")),
                temp_f=_parse_opt_num(row.get("temp_f")),
                pressure_psig=_parse_opt_num(row.get("pressure_psig")),
                source_tag=(row.get("source_tag") or "SCADA").strip(),
            )
        )
    return rows


def screen_scada_quarantine(rows: list[ScadaScanRow]) -> dict[str, list[str]]:
    """Detect NAE-style dead `-999.25` channels, non-finite values, missing RTDs, and zero-variance stuck transmitters."""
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
            elif not math.isfinite(s.volume_bbl):
                asset_flags.append(f"{s.scan_time}: non-finite volume")
            elif abs(s.volume_bbl - DEAD_CHANNEL_SENTINEL) < 1e-6:
                asset_flags.append(f"{s.scan_time}: dead channel sentinel -999.25 on volume")
            if s.temp_f is None:
                asset_flags.append(f"{s.scan_time}: missing temperature (withheld; never default to 60 F)")
            elif not math.isfinite(s.temp_f):
                asset_flags.append(f"{s.scan_time}: non-finite temperature")
            elif abs(s.temp_f - DEAD_CHANNEL_SENTINEL) < 1e-6:
                asset_flags.append(f"{s.scan_time}: dead channel sentinel -999.25 on temperature")
            else:
                temps.append(s.temp_f)
            if s.pressure_psig is None:
                asset_flags.append(f"{s.scan_time}: missing pressure")
            elif not math.isfinite(s.pressure_psig):
                asset_flags.append(f"{s.scan_time}: non-finite pressure")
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
    if (
        isinstance(tolerance_pct, bool)
        or not isinstance(tolerance_pct, (int, float))
        or not math.isfinite(float(tolerance_pct))
        or float(tolerance_pct) <= 0.0
    ):
        raise ValueError("tolerance_pct must be a finite strictly positive number")
    tol_pct = float(tolerance_pct)

    quarantine = screen_scada_quarantine(scada_rows)
    scada_totals: dict[str, float] = {}
    has_missing_scada: dict[str, bool] = {}
    for row in scada_rows:
        if row.volume_bbl is None or not math.isfinite(row.volume_bbl) or abs(row.volume_bbl - DEAD_CHANNEL_SENTINEL) < 1e-6:
            has_missing_scada[row.asset_id] = True
            continue
        scada_totals[row.asset_id] = scada_totals.get(row.asset_id, 0.0) + row.volume_bbl

    results: list[dict[str, Any]] = []
    breach_count = 0
    for tk in tickets:
        aid = tk["asset_id"]
        raw_vol = tk["ticket_nsv_bbl"]
        if isinstance(raw_vol, bool) or not isinstance(raw_vol, (int, float)) or not math.isfinite(float(raw_vol)):
            raise ValueError(f"ticket {tk.get('ticket_id')!r} ticket_nsv_bbl must be finite numeric")
        tk_vol = float(raw_vol)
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
        vol_within = abs(delta_pct) <= tol_pct
        within = vol_within and not q_flags
        if not within:
            breach_count += 1
        if within:
            status = "RECONCILED"
        elif q_flags and vol_within:
            status = "QUARANTINED_TRANSMITTER"
        elif q_flags:
            status = "QUARANTINED_AND_VARIANCE"
        else:
            status = "VARIANCE_INVESTIGATION"
        results.append(
            {
                "ticket_id": tk["ticket_id"],
                "asset_id": aid,
                "ticket_nsv_bbl": round(tk_vol, 4),
                "scada_volume_bbl": round(sc_vol, 4),
                "delta_bbl": round(delta_bbl, 4),
                "delta_pct": round(delta_pct, 4),
                "within_tolerance": within,
                "status": status,
                "quarantine_flags": q_flags,
            }
        )

    return {
        "tolerance_pct": tol_pct,
        "item_count": len(results),
        "breach_count": breach_count,
        "passed": breach_count == 0,
        "items": results,
    }
