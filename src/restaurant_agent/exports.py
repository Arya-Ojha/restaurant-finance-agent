from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from .formatting import format_value


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "report"


def _plain(text: Any) -> str:
    return str(text or "").replace("**", "").strip()


def _table_parts(table: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    if not table:
        return [], []
    columns = list(table[0].keys())
    rows = [[format_value(column, row.get(column, "")) for column in columns] for row in table]
    return columns, rows


def export_result(report: dict[str, Any], export_format: str, export_dir: Path) -> Path:
    """Export a report dict {title, summary, table, sql, sources} as PDF or Word."""
    export_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"{_slug(str(report.get('title', 'report')))}-{timestamp}"
    fmt = export_format.lower().strip()
    if fmt == "pdf":
        return _export_pdf(report, export_dir / f"{filename}.pdf")
    if fmt in {"word", "docx"}:
        return _export_docx(report, export_dir / f"{filename}.docx")
    raise ValueError(f"Unsupported export format: {export_format}")


def _export_pdf(report: dict[str, Any], path: Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def pdf_text(value: Any) -> str:
        # Base PDF fonts do not include the rupee glyph; use "Rs " in PDF documents.
        return escape(_plain(value).replace("₹", "Rs "))

    styles = getSampleStyleSheet()
    small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=10)

    story: list[Any] = [Paragraph(pdf_text(report.get("title", "Report")), styles["Title"]), Spacer(1, 8)]
    for line in _plain(report.get("summary")).splitlines():
        if line.strip():
            story.append(Paragraph(pdf_text(line), styles["BodyText"]))
            story.append(Spacer(1, 4))

    columns, rows = _table_parts(report.get("table") or [])
    if columns:
        story.append(Spacer(1, 8))
        table_data = [[cell.replace("₹", "Rs ") for cell in columns]] + [
            [cell.replace("₹", "Rs ") for cell in row] for row in rows
        ]
        if len(columns) > 8 and rows:
            table_data = [[columns[0]] + [row[0] for row in rows]] + [
                [columns[i]] + [row[i] for row in rows] for i in range(1, len(columns))
            ]
        table = Table(table_data, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#b8c4d4")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(table)

    sql = str(report.get("sql") or "").strip()
    if sql:
        story.extend(
            [
                Spacer(1, 10),
                Paragraph("<b>SQL query</b>", styles["BodyText"]),
                Paragraph(pdf_text(sql), small),
            ]
        )
    sources = report.get("sources") or []
    if sources:
        story.append(Spacer(1, 8))
        story.append(Paragraph("<b>Source</b>", styles["BodyText"]))
        for source in sources:
            story.append(Paragraph(pdf_text(source), small))

    SimpleDocTemplate(
        str(path), pagesize=A4, leftMargin=30, rightMargin=30, topMargin=36, bottomMargin=36
    ).build(story)
    return path


def _export_docx(report: dict[str, Any], path: Path) -> Path:
    from docx import Document

    document = Document()
    document.add_heading(_plain(report.get("title", "Report")), level=1)
    for line in _plain(report.get("summary")).splitlines():
        if line.strip():
            document.add_paragraph(line.strip())

    columns, rows = _table_parts(report.get("table") or [])
    if columns:
        table = document.add_table(rows=1, cols=len(columns))
        table.style = "Table Grid"
        for index, column in enumerate(columns):
            table.rows[0].cells[index].text = column
        for row in rows:
            cells = table.add_row().cells
            for index, value in enumerate(row):
                cells[index].text = value

    sql = str(report.get("sql") or "").strip()
    if sql:
        document.add_heading("SQL query", level=2)
        document.add_paragraph(sql)
    sources = report.get("sources") or []
    if sources:
        document.add_heading("Source", level=2)
        for source in sources:
            document.add_paragraph(str(source), style="List Bullet")
    document.save(str(path))
    return path
