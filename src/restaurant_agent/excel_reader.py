from __future__ import annotations

import re
import string
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DATE_FORMATS = [
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d-%m-%y",
    "%d/%m/%y",
    "%Y-%m-%d",
    "%d-%b-%Y",
    "%d %b %Y",
    "%d-%B-%Y",
    "%d %B %Y",
]


def read_workbook_values(path: Path) -> dict[str, list[list[Any]]]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    try:
        result: dict[str, list[list[Any]]] = {}
        for worksheet in workbook.worksheets:
            rows: list[list[Any]] = []
            for row in worksheet.iter_rows(values_only=True):
                rows.append(list(row))
            result[worksheet.title] = rows
        return result
    finally:
        workbook.close()


def read_workbook_formulas(path: Path) -> dict[str, dict[tuple[int, int], str]]:
    workbook = load_workbook(path, data_only=False, read_only=True)
    try:
        result: dict[str, dict[tuple[int, int], str]] = {}
        for worksheet in workbook.worksheets:
            formulas: dict[tuple[int, int], str] = {}
            for row in worksheet.iter_rows():
                for cell in row:
                    if isinstance(cell.value, str) and cell.value.startswith("="):
                        formulas[(cell.row, cell.column)] = cell.value
            result[worksheet.title] = formulas
        return result
    finally:
        workbook.close()


def records_from_rows(rows: list[list[Any]], header_row: int = 1) -> list[dict[str, Any]]:
    if len(rows) < header_row:
        return []
    headers = [str(value).strip() if value is not None else "" for value in rows[header_row - 1]]
    records: list[dict[str, Any]] = []
    for index in range(header_row, len(rows)):
        values = rows[index]
        if all(value is None or str(value).strip() == "" for value in values):
            continue
        record: dict[str, Any] = {"_row": index + 1}
        for col_index, header in enumerate(headers):
            if header:
                record[header] = values[col_index] if col_index < len(values) else None
        records.append(record)
    return records


def parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        numeric = float(text.replace(",", ""))
        return (datetime(1899, 12, 30) + timedelta(days=numeric)).date()
    except ValueError:
        pass
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def raw_date_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    return str(value).strip()


def parse_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    text = str(value).strip().replace(",", "").replace("₹", "")
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    if text.endswith("%"):
        text = text[:-1]
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return -amount if negative else amount


def money_or_zero(value: Any) -> Decimal:
    return parse_decimal(value) or Decimal("0")


def parse_int(value: Any) -> int | None:
    amount = parse_decimal(value)
    return int(amount) if amount is not None else None


def text_id(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    return str(value).strip()


def text_or_empty(value: Any) -> str:
    return "" if value is None else str(value).strip()


def normalize_key(value: Any) -> str:
    text = text_or_empty(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def column_letter(index: int) -> str:
    letters = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = string.ascii_uppercase[remainder] + letters
    return letters


def month_label_from_date(value: date) -> str:
    return f"{MONTH_ABBR[value.month - 1]}-{value.year}"


def month_label_from_yyyymm(value: str) -> str:
    parsed = datetime.strptime(value, "%Y-%m").date()
    return month_label_from_date(parsed)
