"""Excel (.xlsx with live formulas + PivotTable layout) and CSV workbook exporter."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

HEADER_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HEADER_FONT = Font(bold=True, color="F8FAFC")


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
    """Generate a 6-sheet PivotTable-ready `.xlsx` workbook with live Excel formulas."""
    output_xlsx = Path(output_xlsx)
    output_xlsx.parent.mkdir(parents=True, exist_ok=True)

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
    for idx, row in enumerate(balance_rows, start=2):
        sid = row["system_id"]
        thresh = float(row.get("threshold_pct", 0.25)) / 100.0
        ws_bal.append(
            [
                sid,
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid}",Ticket_Ledger!D:D,"inventory_open")',
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid}",Ticket_Ledger!D:D,"receipt")',
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid}",Ticket_Ledger!D:D,"delivery")',
                f'=SUMIFS(Ticket_Ledger!J:J,Ticket_Ledger!B:B,"{sid}",Ticket_Ledger!D:D,"inventory_close")',
                f"=(D{idx}+E{idx})-(B{idx}+C{idx})",
                f"=IF((B{idx}+C{idx})>0,F{idx}/(B{idx}+C{idx}),0)",
                f'=IF(ABS(G{idx})>{thresh:.4f},"EXPLAIN_REQUIRED","WITHIN_LIMIT")',
            ]
        )
        for col in ("B", "C", "D", "E", "F"):
            ws_bal[f"{col}{idx}"].number_format = "#,##0.00"
        ws_bal[f"G{idx}"].number_format = "0.00%"

    # Sheet 2: Ticket_Ledger (underlying normalized table feeding Balance_Summary SUMIFS & PivotTables)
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
    for r in range(2, len(ticket_rows) + 2):
        tk = ticket_rows[r - 2]
        ws_tk.append(
            [
                tk["ticket_id"],
                tk["system_id"],
                tk["asset_id"],
                tk["direction"],
                float(tk["indicated_bbl"]),
                float(tk["meter_factor"]),
                float(tk["ctpl"]),
                f"=E{r}*F{r}*G{r}",
                float(tk["bsw_pct"]),
                f"=H{r}*(1-I{r}/100)",
                tk.get("status", "original"),
                tk.get("reason_code", ""),
            ]
        )
        ws_tk[f"E{r}"].number_format = "#,##0.00"
        ws_tk[f"F{r}"].number_format = "0.0000"
        ws_tk[f"G{r}"].number_format = "0.00000"
        ws_tk[f"H{r}"].number_format = "#,##0.00"
        ws_tk[f"I{r}"].number_format = "0.000"
        ws_tk[f"J{r}"].number_format = "#,##0.00"

    # Sheet 3: Exception_Queue
    ws_ex = wb.create_sheet("Exception_Queue")
    ex_headers = ["Exception_ID", "Asset_ID", "Rule", "Severity", "Diagnostic_Tag", "Message", "Status"]
    _write_sheet_header(ws_ex, ex_headers)
    for row in exception_rows:
        ws_ex.append([row.get(k.lower(), row.get(k, "")) for k in ex_headers])

    # Sheet 4: SCADA_vs_Ticket_Recon
    ws_rc = wb.create_sheet("SCADA_vs_Ticket_Recon")
    rc_headers = ["Ticket_ID", "Asset_ID", "Ticket_NSV_bbl", "SCADA_bbl", "Delta_bbl", "Delta_Pct", "Status", "Quarantine_Flags"]
    _write_sheet_header(ws_rc, rc_headers)
    for idx, row in enumerate(recon_rows, start=2):
        sc_val = row.get("scada_volume_bbl")
        ws_rc.append(
            [
                row["ticket_id"],
                row["asset_id"],
                float(row["ticket_nsv_bbl"]),
                "" if sc_val is None else float(sc_val),
                f'=IF(D{idx}="","",C{idx}-D{idx})',
                f'=IF(D{idx}="","",E{idx}/MAX(ABS(C{idx}),ABS(D{idx}),1))',
                row["status"],
                "; ".join(row.get("quarantine_flags", [])),
            ]
        )
        ws_rc[f"F{idx}"].number_format = "0.00%"

    # Sheet 5: Prover_MF_History
    ws_pv = wb.create_sheet("Prover_MF_History")
    pv_headers = ["Prover_ID", "Meter_ID", "Composite_MF", "Repeatability_Pct", "Prior_MF", "MF_Shift_Pct", "Shift_Alert", "Accepted"]
    _write_sheet_header(ws_pv, pv_headers)
    for idx, row in enumerate(prover_rows, start=2):
        prior = row.get("prior_meter_factor")
        ws_pv.append(
            [
                row["prover_id"],
                row["meter_id"],
                float(row["composite_meter_factor"]),
                float(row["repeatability_pct"]),
                "" if prior is None else float(prior),
                f'=IF(E{idx}="","",(C{idx}-E{idx})/E{idx})',
                bool(row.get("shift_alert", False)),
                bool(row.get("accepted", True)),
            ]
        )
        ws_pv[f"F{idx}"].number_format = "0.00%"

    # Sheet 6: SOX_Audit_Seal
    ws_sox = wb.create_sheet("SOX_Audit_Seal")
    sox_headers = ["Close_ID", "Merkle_Root_SHA256", "Prior_Merkle_Root", "Approver_ID", "Segregation_Verified", "Notes"]
    _write_sheet_header(ws_sox, sox_headers)
    for row in sox_rows:
        ws_sox.append(
            [
                row.get("close_id", ""),
                row.get("merkle_root_sha256", ""),
                row.get("prior_merkle_root_sha256", ""),
                row.get("approver_id", ""),
                bool(row.get("segregation_of_duties_verified", True)),
                row.get("notes", ""),
            ]
        )

    wb.save(output_xlsx)

    csv_paths: list[str] = []
    if csv_dir is not None:
        csv_dir = Path(csv_dir)
        csv_dir.mkdir(parents=True, exist_ok=True)
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            cpath = csv_dir / f"{sheet}.csv"
            with cpath.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                for row in ws.iter_rows(values_only=True):
                    writer.writerow(list(row))
            csv_paths.append(str(cpath))

    return {
        "xlsx_path": str(output_xlsx),
        "sheets": list(wb.sheetnames),
        "csv_paths": csv_paths,
        "ticket_rows": len(ticket_rows),
        "balance_rows": len(balance_rows),
    }
