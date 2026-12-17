from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .formatting import format_value


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "report"


def _safe_rows(result: dict[str, Any]) -> tuple[list[str], list[list[str]]]:
    table = result.get("table") or []
    if not table:
        return [], []
    columns = list(table[0].keys())
    rows = [[format_value(column, row.get(column, "")) for column in columns] for row in table]
    return columns, rows


def export_result(result: dict[str, Any], export_format: str, export_dir: Path) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"{_slug(str(result.get('title', 'report')))}-{timestamp}"
    if export_format.lower() == "pdf":
        return _export_pdf(result, export_dir / f"{filename}.pdf")
    if export_format.lower() in {"word", "docx"}:
        return _export_docx(result, export_dir / f"{filename}.docx")
    raise ValueError(f"Unsupported export format: {export_format}")


def _export_pdf(result: dict[str, Any], path: Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    story = [Paragraph(str(result.get("title", "Report")), styles["Title"]), Spacer(1, 12)]
    headline = result.get("headline") or {}
    for label, value in headline.items():
        if not isinstance(value, (dict, list)):
            story.append(Paragraph(f"<b>{label}:</b> {format_value(str(label), value)}", styles["BodyText"]))
    basis = result.get("basis")
    if basis:
        story.extend([Spacer(1, 12), Paragraph(f"<b>Basis:</b> {basis}", styles["BodyText"])])
    columns, rows = _safe_rows(result)
    if columns:
        story.append(Spacer(1, 12))
        table_data = [columns] + rows
        # ReportLab can struggle with very wide tables; transpose if needed.
        if len(columns) > 8 and rows:
            table_data = [[columns[0]] + [row[0] for row in rows]] + [
                [columns[i]] + [row[i] for row in rows] for i in range(1, len(columns))
            ]
            col_widths = None
        else:
            col_widths = None
        table = Table(table_data, repeatRows=1, colWidths=col_widths)
        table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c4d4")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ])
        )
        story.append(table)
    caveats = result.get("caveats") or []
    if caveats:
        story.append(Spacer(1, 12))
        story.append(Paragraph("<b>Notes</b>", styles["Heading3"]))
        for caveat in caveats:
            story.append(Paragraph(str(caveat), styles["BodyText"]))
    sources = result.get("sources") or []
    if sources:
        story.append(Spacer(1, 12))
        story.append(Paragraph("<b>Sources</b>", styles["Heading3"]))
        for source in sources:
            story.append(Paragraph(str(source), styles["BodyText"]))
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36).build(story)
    return path


def _export_docx(result: dict[str, Any], path: Path) -> Path:
    from docx import Document

    document = Document()
    document.add_heading(str(result.get("title", "Report")), level=1)
    for label, value in (result.get("headline") or {}).items():
        if not isinstance(value, (dict, list)):
            document.add_paragraph(f"{label}: {format_value(str(label), value)}")
    if result.get("basis"):
        document.add_paragraph(f"Basis: {result['basis']}")
    columns, rows = _safe_rows(result)
    if columns:
        table = document.add_table(rows=1, cols=len(columns))
        table.style = "Table Grid"
        for index, column in enumerate(columns):
            table.rows[0].cells[index].text = column
        for row in rows:
            cells = table.add_row().cells
            for index, value in enumerate(row):
                cells[index].text = value
    caveats = result.get("caveats") or []
    if caveats:
        document.add_heading("Notes", level=2)
        for caveat in caveats:
            document.add_paragraph(str(caveat), style="List Bullet")
    sources = result.get("sources") or []
    if sources:
        document.add_heading("Sources", level=2)
        for source in sources:
            document.add_paragraph(str(source), style="List Bullet")
    document.save(str(path))
    return path
