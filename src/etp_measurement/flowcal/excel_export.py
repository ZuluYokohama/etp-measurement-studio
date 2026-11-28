"""Excel (`.xlsx` with live formulas + PivotTable-ready normalized `Ticket_Ledger`) and evaluated CSV exporter."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HEADER_FONT = Font(bold=True, color="F8FAFC")


def _require_finite_num(val: Any, name: str) -> float:
    """Validate that `val` is a finite numeric value (never bool or None) and return float."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value (got {val!r})")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {val!r})")
    return fval


def _sanitize_text_cell(val: Any) -> str:
    """Neutralize spreadsheet formula-injection prefixes (`=`, `+`, `-`, `@`, `\\t`, `\\r`)."""
    s = "" if val is None else str(val)
    if s.startswith(("\t", "\r")) or s.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + s
    return s


def _excel_quote_literal(text: str) -> str:
    """Escape double quotes inside an Excel formula string literal."""
    return text.replace('"', '""')


def _write_sheet_header(ws, headers: list[str]) -> None:
    ws.append(headers)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    ws.freeze_panes = "A2"


def export_close_workbook(
    *,
    output_xlsx: Path,
    csv_dir: Path | None = None,
    balance_rows: list[dict[str, Any]],
    ticket_rows: list[dict[str, Any]],
    exception_rows: list[dict[str, Any]],
    recon_rows: list[dict[str, Any]],
    prover_rows: list[dict[str, Any]],
    sox_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a 6-sheet `.xlsx` close workbook (with live Excel formulas and PivotTable-ready `Ticket_Ledger`) and evaluated `.csv` exports."""
    output_xlsx = Path(output_xlsx)
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)

    # Pre-compute Ticket_Ledger evaluated NSV totals so CSV exports contain zero formula strings
    nsv_by_sys_dir: dict[tuple[str, str], float] = {}
    prepared_tickets: list[tuple[str, str, str, str, float, float, float, float, float, float, str, str]] = []
    for idx, tk in enumerate(ticket_rows):
        ticket_id = _sanitize_text_cell(tk["ticket_id"])
        sid_safe = _sanitize_text_cell(tk["system_id"])
        asset_safe = _sanitize_text_cell(tk["asset_id"])
        direction_safe = _sanitize_text_cell(tk["direction"])
        ind = _require_finite_num(tk["indicated_bbl"], f"ticket_rows[{idx}].indicated_bbl")
        mf = _require_finite_num(tk["meter_factor"], f"ticket_rows[{idx}].meter_factor")
        ctpl = _require_finite_num(tk["ctpl"], f"ticket_rows[{idx}].ctpl")
        bsw = _require_finite_num(tk["bsw_pct"], f"ticket_rows[{idx}].bsw_pct")
        if ind < 0.0:
            raise ValueError(f"ticket_rows[{idx}].indicated_bbl must be non-negative (got {ind})")
        if mf <= 0.0:
            raise ValueError(f"ticket_rows[{idx}].meter_factor must be strictly positive (got {mf})")
        if ctpl <= 0.0:
            raise ValueError(f"ticket_rows[{idx}].ctpl must be strictly positive (got {ctpl})")
        if not 0.0 <= bsw <= 100.0:
            raise ValueError(f"ticket_rows[{idx}].bsw_pct must be within [0, 100] (got {bsw})")
        gsv_exact = _require_finite_num(ind * mf * ctpl, f"ticket_rows[{idx}].gsv_bbl")
        nsv_exact = _require_finite_num(gsv_exact * (1.0 - bsw / 100.0), f"ticket_rows[{idx}].nsv_bbl")
        nsv_total = _require_finite_num(
            nsv_by_sys_dir.get((sid_safe, direction_safe), 0.0) + nsv_exact,
            f"nsv_by_sys_dir[({sid_safe}, {direction_safe})]",
        )
        nsv_by_sys_dir[(sid_safe, direction_safe)] = nsv_total
        status_safe = _sanitize_text_cell(tk.get("status", "original"))
        reason_safe = _sanitize_text_cell(tk.get("reason_code", ""))
        prepared_tickets.append(
            (ticket_id, sid_safe, asset_safe, direction_safe, ind, mf, ctpl, gsv_exact, bsw, nsv_exact, status_safe, reason_safe)
        )

    csv_rows_by_sheet: dict[str, list[list[Any]]] = {}

    wb = Workbook()
    ws_bal = wb.active
    ws_bal.title = "Balance_Summary"
    bal_headers = [
        "System_ID",
        "Opening_NSV_bbl",
        "Receipts_NSV_bbl",
        "Deliveries_NSV_bbl",
        "Closing_NSV_bbl",
        "Gain_Loss_Formula_bbl",
        "GL_Pct_of_Input",
        "Threshold_Flag",
    ]
    _write_sheet_header(ws_bal, bal_headers)
    csv_bal_rows: list[list[Any]] = [bal_headers]
    for idx, row in enumerate(balance_rows, start=2):
        sid_safe = _sanitize_text_cell(row["system_id"])
        sid_expr = _excel_quote_literal(sid_safe)
        thresh_pct = _require_finite_num(row.get("threshold_pct", 0.25), f"balance_rows[{idx - 2}].threshold_pct")
        if thresh_pct <= 0.0:
            raise ValueError("threshold_pct must be strictly positive")
        thresh = thresh_pct / 100.0
        ws_bal.append(
            [
                sid_safe,
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid_expr}",Ticket_Ledger!D:D,"inventory_open")',
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid_expr}",Ticket_Ledger!D:D,"receipt")',
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid_expr}",Ticket_Ledger!D:D,"delivery")',
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid_expr}",Ticket_Ledger!D:D,"inventory_close")',
                f"=(D{idx}+E{idx})-(B{idx}+C{idx})",
                f"=IF((B{idx}+C{idx})>0,F{idx}/(B{idx}+C{idx}),0)",
                f'=IF(ABS(G{idx})>{thresh:.6f},"EXPLAIN_REQUIRED","WITHIN_LIMIT")',
            ]
        )
        for col in ("B", "C", "D", "E", "F"):
            ws_bal[f"{col}{idx}"].number_format = "#,##0.00"
        ws_bal[f"G{idx}"].number_format = "0.00%"

        open_nsv = nsv_by_sys_dir.get((sid_safe, "inventory_open"), 0.0)
        rec_nsv = nsv_by_sys_dir.get((sid_safe, "receipt"), 0.0)
        del_nsv = nsv_by_sys_dir.get((sid_safe, "delivery"), 0.0)
        close_nsv = nsv_by_sys_dir.get((sid_safe, "inventory_close"), 0.0)
        gl_bbl = _require_finite_num((del_nsv + close_nsv) - (open_nsv + rec_nsv), f"balance_rows[{idx - 2}].gl_bbl")
        input_nsv = _require_finite_num(open_nsv + rec_nsv, f"balance_rows[{idx - 2}].input_nsv")
        gl_pct = _require_finite_num((gl_bbl / input_nsv) if input_nsv > 0.0 else 0.0, f"balance_rows[{idx - 2}].gl_pct")
        flag = "EXPLAIN_REQUIRED" if abs(gl_pct) > thresh else "WITHIN_LIMIT"
        csv_bal_rows.append(
            [
                sid_safe,
                round(open_nsv, 6),
                round(rec_nsv, 6),
                round(del_nsv, 6),
                round(close_nsv, 6),
                round(gl_bbl, 6),
                round(gl_pct, 8),
                flag,
            ]
        )
    csv_rows_by_sheet["Balance_Summary"] = csv_bal_rows

    # Sheet 2: Ticket_Ledger (underlying normalized table feeding Balance_Summary SUMIFS & external PivotTables)
    ws_tk = wb.create_sheet("Ticket_Ledger")
    tk_headers = [
        "Ticket_ID",
        "System_ID",
        "Asset_ID",
        "Direction",
        "Indicated_bbl",
        "Meter_Factor",
        "CTPL_Factor",
        "GSV_bbl",
        "BSW_Pct",
        "NSV_60F_bbl",
        "Status",
        "Reason_Code",
    ]
    _write_sheet_header(ws_tk, tk_headers)
    csv_tk_rows: list[list[Any]] = [tk_headers]
    for r, item in enumerate(prepared_tickets, start=2):
        ticket_id, sid_safe, asset_safe, direction_safe, ind, mf, ctpl, gsv_exact, bsw, nsv_exact, status_safe, reason_safe = item
        ws_tk.append(
            [
                ticket_id,
                sid_safe,
                asset_safe,
                direction_safe,
                ind,
                mf,
                ctpl,
                f"=E{r}*F{r}*G{r}",
                bsw,
                f"=H{r}*(1-I{r}/100)",
                status_safe,
                reason_safe,
            ]
        )
        ws_tk[f"E{r}"].number_format = "#,##0.00"
        ws_tk[f"F{r}"].number_format = "0.0000"
        ws_tk[f"G{r}"].number_format = "0.00000"
        ws_tk[f"H{r}"].number_format = "#,##0.00"
        ws_tk[f"I{r}"].number_format = "0.000"
        ws_tk[f"J{r}"].number_format = "#,##0.00"
        csv_tk_rows.append(
            [
                ticket_id,
                sid_safe,
                asset_safe,
                direction_safe,
                ind,
                mf,
                ctpl,
                round(gsv_exact, 6),
                bsw,
                round(nsv_exact, 6),
                status_safe,
                reason_safe,
            ]
        )
    csv_rows_by_sheet["Ticket_Ledger"] = csv_tk_rows

    # Sheet 3: Exception_Queue
    ws_ex = wb.create_sheet("Exception_Queue")
    ex_headers = ["Exception_ID", "Asset_ID", "Rule", "Severity", "Diagnostic_Tag", "Message", "Status"]
    _write_sheet_header(ws_ex, ex_headers)
    csv_ex_rows: list[list[Any]] = [ex_headers]
    for row in exception_rows:
        vals = [_sanitize_text_cell(row.get(k.lower(), row.get(k, ""))) for k in ex_headers]
        ws_ex.append(vals)
        csv_ex_rows.append(vals)
    csv_rows_by_sheet["Exception_Queue"] = csv_ex_rows

    # Sheet 4: SCADA_vs_Ticket_Recon
    ws_rc = wb.create_sheet("SCADA_vs_Ticket_Recon")
    rc_headers = ["Ticket_ID", "Asset_ID", "Ticket_NSV_bbl", "SCADA_bbl", "Delta_bbl", "Delta_Pct", "Status", "Quarantine_Flags"]
    _write_sheet_header(ws_rc, rc_headers)
    csv_rc_rows: list[list[Any]] = [rc_headers]
    for idx, row in enumerate(recon_rows, start=2):
        tk_id = _sanitize_text_cell(row["ticket_id"])
        aid = _sanitize_text_cell(row["asset_id"])
        tk_nsv = _require_finite_num(row["ticket_nsv_bbl"], f"recon_rows[{idx - 2}].ticket_nsv_bbl")
        sc_val = row.get("scada_volume_bbl")
        sc_f = None if sc_val is None else _require_finite_num(sc_val, f"recon_rows[{idx - 2}].scada_volume_bbl")
        status_safe = _sanitize_text_cell(row["status"])
        qflags_safe = _sanitize_text_cell("; ".join(str(f) for f in row.get("quarantine_flags", [])))
        ws_rc.append(
            [
                tk_id,
                aid,
                tk_nsv,
                "" if sc_f is None else sc_f,
                f'=IF(D{idx}="","",C{idx}-D{idx})',
                f'=IF(D{idx}="","",E{idx}/MAX(ABS(C{idx}),ABS(D{idx}),1e-9))',
                status_safe,
                qflags_safe,
            ]
        )
        ws_rc[f"F{idx}"].number_format = "0.00%"
        if sc_f is None:
            delta_bbl: Any = ""
            delta_pct: Any = ""
        else:
            d_bbl = _require_finite_num(tk_nsv - sc_f, f"recon_rows[{idx - 2}].delta_bbl")
            d_pct = _require_finite_num(
                d_bbl / max(abs(tk_nsv), abs(sc_f), 1e-9),
                f"recon_rows[{idx - 2}].delta_pct",
            )
            delta_bbl = round(d_bbl, 6)
            delta_pct = round(d_pct, 8)
        csv_rc_rows.append(
            [
                tk_id,
                aid,
                tk_nsv,
                "" if sc_f is None else sc_f,
                delta_bbl,
                delta_pct,
                status_safe,
                qflags_safe,
            ]
        )
    csv_rows_by_sheet["SCADA_vs_Ticket_Recon"] = csv_rc_rows

    # Sheet 5: Prover_MF_History
    ws_pv = wb.create_sheet("Prover_MF_History")
    pv_headers = ["Prover_ID", "Meter_ID", "Composite_MF", "Repeatability_Pct", "Prior_MF", "MF_Shift_Pct", "Shift_Alert", "Accepted"]
    _write_sheet_header(ws_pv, pv_headers)
    csv_pv_rows: list[list[Any]] = [pv_headers]
    for idx, row in enumerate(prover_rows, start=2):
        prover_id = _sanitize_text_cell(row["prover_id"])
        meter_id = _sanitize_text_cell(row["meter_id"])
        comp_mf = _require_finite_num(row["composite_meter_factor"], f"prover_rows[{idx - 2}].composite_meter_factor")
        rep_pct = _require_finite_num(row["repeatability_pct"], f"prover_rows[{idx - 2}].repeatability_pct")
        if comp_mf <= 0.0:
            raise ValueError(f"prover_rows[{idx - 2}].composite_meter_factor must be strictly positive (got {comp_mf})")
        if rep_pct < 0.0:
            raise ValueError(f"prover_rows[{idx - 2}].repeatability_pct must be non-negative (got {rep_pct})")
        prior = row.get("prior_meter_factor")
        prior_f = None if prior is None else _require_finite_num(prior, f"prover_rows[{idx - 2}].prior_meter_factor")
        shift_alert = bool(row.get("shift_alert", False))
        accepted = bool(row.get("accepted", True))
        ws_pv.append(
            [
                prover_id,
                meter_id,
                comp_mf,
                rep_pct,
                "" if prior_f is None else prior_f,
                f'=IF(OR(E{idx}="",E{idx}<=0),"",(C{idx}-E{idx})/E{idx})',
                shift_alert,
                accepted,
            ]
        )
        ws_pv[f"F{idx}"].number_format = "0.00%"
        if prior_f is not None and prior_f > 0.0:
            mf_shift_raw = _require_finite_num(
                (comp_mf - prior_f) / prior_f,
                f"prover_rows[{idx - 2}].mf_shift_pct",
            )
            mf_shift_val: Any = round(mf_shift_raw, 8)
        else:
            mf_shift_val = ""
        csv_pv_rows.append(
            [
                prover_id,
                meter_id,
                comp_mf,
                rep_pct,
                "" if prior_f is None else prior_f,
                mf_shift_val,
                shift_alert,
                accepted,
            ]
        )
    csv_rows_by_sheet["Prover_MF_History"] = csv_pv_rows

    # Sheet 6: SOX_Audit_Seal
    ws_sox = wb.create_sheet("SOX_Audit_Seal")
    sox_headers = ["Close_ID", "Merkle_Root_SHA256", "Prior_Merkle_Root", "Approver_ID", "Segregation_Verified", "Notes"]
    _write_sheet_header(ws_sox, sox_headers)
    csv_sox_rows: list[list[Any]] = [sox_headers]
    for row in sox_rows:
        vals = [
            _sanitize_text_cell(row.get("close_id", "")),
            _sanitize_text_cell(row.get("merkle_root_sha256", "")),
            _sanitize_text_cell(row.get("prior_merkle_root_sha256", "")),
            _sanitize_text_cell(row.get("approver_id", "")),
            bool(row.get("segregation_of_duties_verified", True)),
            _sanitize_text_cell(row.get("notes", "")),
        ]
        ws_sox.append(vals)
        csv_sox_rows.append(vals)
    csv_rows_by_sheet["SOX_Audit_Seal"] = csv_sox_rows

    wb.save(output_xlsx)

    csv_paths: list[str] = []
    if csv_dir is not None:
        csv_dir = Path(csv_dir)
        csv_dir.mkdir(parents=True, exist_ok=True)
        for sheet in wb.sheetnames:
            cpath = csv_dir / f"{sheet}.csv"
            with cpath.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerows(csv_rows_by_sheet[sheet])
            csv_paths.append(str(cpath))

    return {
        "xlsx_path": str(output_xlsx),
        "sheets": list(wb.sheetnames),
        "csv_paths": csv_paths,
        "ticket_rows": len(ticket_rows),
        "balance_rows": len(balance_rows),
    }
