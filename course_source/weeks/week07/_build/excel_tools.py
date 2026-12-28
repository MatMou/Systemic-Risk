"""Write a formatted course workbook with a README sheet (course-builder).

Usage from a data script:

    import sys; sys.path.insert(0, "<skill>/scripts")
    from excel_tools import write_workbook
    write_workbook(
        "week03/week03_data.xlsx",
        sheets={"P3_returns": df_returns, "Case": df_case},
        readme={
            "title": "Week 3 data: portfolio variance",
            "source": "Simulated. Multivariate normal monthly returns.",
            "seed": 20260301,
            "notes": "One row per month.",
            "variables": [
                ("P3_returns", "date", "End of month", "date"),
                ("P3_returns", "r_A", "Monthly return of asset A", "decimal"),
            ],
        },
    )

The README sheet comes first. Data sheets get a bold header row, frozen
panes, sensible column widths and a numeric format. Plain functions only.
"""
import datetime as dt

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="1F3A5F")
HEADER_FONT = Font(bold=True, color="FFFFFF")


def _check_sheet_names(sheets):
    for name in sheets:
        if len(name) > 31:
            raise ValueError(f"Sheet name longer than 31 characters: {name}")
        if name == "README":
            raise ValueError("README is reserved for the documentation sheet.")


def _check_readme(readme, sheets):
    for key in ("title", "source", "variables"):
        if key not in readme:
            raise ValueError(f"readme needs the key '{key}'")
    documented = {(s, v) for s, v, _, _ in readme["variables"]}
    missing = [
        f"{s}.{c}" for s, df in sheets.items() for c in df.columns
        if (s, c) not in documented
    ]
    if missing:
        raise ValueError("Variables without a README entry: " + ", ".join(missing))


def _readme_frame(readme):
    rows = [
        ("Title", readme["title"]),
        ("Source", readme["source"]),
        ("Seed", str(readme.get("seed", "not applicable"))),
        ("Created", dt.date.today().isoformat()),
        ("Notes", readme.get("notes", "")),
    ]
    return rows


def _format_data_sheet(ws, n_cols):
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=1, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")
        letter = get_column_letter(col)
        width = max(len(str(c.value)) if c.value is not None else 0
                    for c in ws[letter][:200])
        ws.column_dimensions[letter].width = min(max(10, width + 2), 40)
    ws.freeze_panes = "B2"


def _format_numbers(ws, df, decimals):
    for j, col in enumerate(df.columns, start=1):
        if pd.api.types.is_float_dtype(df[col]):
            fmt = "0." + "0" * decimals
            for row in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                row[0].number_format = fmt
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            for row in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                row[0].number_format = "yyyy-mm-dd"


def _write_readme_sheet(ws, readme):
    ws["A1"] = readme["title"]
    ws["A1"].font = Font(bold=True, size=14)
    r = 3
    for label, value in _readme_frame(readme):
        ws.cell(row=r, column=1, value=label).font = Font(bold=True)
        ws.cell(row=r, column=2, value=value)
        r += 1
    r += 1
    ws.cell(row=r, column=1, value="Variable dictionary").font = Font(bold=True, size=12)
    r += 1
    for j, h in enumerate(["Sheet", "Variable", "Definition", "Unit"], start=1):
        c = ws.cell(row=r, column=j, value=h)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
    for sheet, var, definition, unit in readme["variables"]:
        r += 1
        for j, v in enumerate([sheet, var, definition, unit], start=1):
            ws.cell(row=r, column=j, value=v)
    for letter, width in zip("ABCD", (16, 16, 70, 14)):
        ws.column_dimensions[letter].width = width
    for row in ws.iter_rows(min_row=3, max_row=r):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")


def write_workbook(path, sheets, readme, decimals=4):
    """Write sheets (dict name -> DataFrame) plus a README sheet to path."""
    _check_sheet_names(sheets)
    _check_readme(readme, sheets)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame().to_excel(writer, sheet_name="README", index=False)
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name, index=False)
    wb = load_workbook(path)
    _write_readme_sheet(wb["README"], readme)
    for name, df in sheets.items():
        ws = wb[name]
        _format_data_sheet(ws, len(df.columns))
        _format_numbers(ws, df, decimals)
    wb.save(path)
    return path
