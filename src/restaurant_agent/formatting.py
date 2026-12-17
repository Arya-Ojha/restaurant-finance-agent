from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

_COUNT_SUFFIXES = (
    "_rows",
    "_orders",
    "_settlements",
    "_bills",
    "_vendors",
    "_invoices",
    "_transactions",
    "_days",
    "_count",
    "_seats",
    "_pax",
)
# Count columns whose names do not follow the suffix rule above.
_COUNT_NAMES = {
    "orders",
    "settlements",
    "bills",
    "vendors",
    "transactions",
    "rows",
    "count",
    "row_count",
    "pax",
    "seats",
    "source_row",
    "vendors_with_outstanding",
    "vendors_overdue",
}
_MONEY_TOKENS = {
    "sales",
    "billed",
    "amount",
    "expected",
    "received",
    "shortfall",
    "outstanding",
    "balance",
    "disbursement",
    "commission",
    "penalties",
    "penalty",
    "ads",
    "tds",
    "deposit",
    "deposits",
    "withdrawal",
    "withdrawals",
    "paid",
    "invoiced",
    "due",
    "overdue",
    "payable",
    "value",
    "cash",
    "upi",
    "card",
    "gst",
    "discount",
    "discounts",
    "loyalty",
    "resulting",
    "margin",
    "receivable",
    "petty",
    "total",
    "difference",
    "revenue",
    "cost",
    "price",
    "salary",
    "rent",
    "power",
    "net",
}
_PERCENT_MARKERS = ("share", "percent", "%", "percentage", "pct")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def to_decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value).replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def _indian_group(integer_part: str) -> str:
    sign = ""
    if integer_part.startswith("-"):
        sign = "-"
        integer_part = integer_part[1:]
    if len(integer_part) <= 3:
        return sign + integer_part
    head, tail = integer_part[:-3], integer_part[-3:]
    parts: list[str] = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return sign + ",".join(parts + [tail])


def format_inr(value: Any, decimals: int = 2) -> str:
    amount = to_decimal(value)
    if amount is None:
        return "—"
    quantized = amount.quantize(Decimal("0.01") if decimals == 2 else Decimal("1"))
    sign = "-" if quantized < 0 else ""
    text = format(abs(quantized), "f")
    if "." in text:
        whole, fraction = text.split(".", 1)
    else:
        whole, fraction = text, ""
    fraction = (fraction + "00")[:decimals] if decimals else ""
    grouped = _indian_group(whole)
    rupee = f"{sign}₹{grouped}"
    return f"{rupee}.{fraction}" if decimals else rupee


def _tokens(lower: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", lower) if token}


def _is_count_column(lower: str) -> bool:
    if lower in _COUNT_NAMES:
        return True
    return any(lower.endswith(suffix) for suffix in _COUNT_SUFFIXES)


def _is_money_column(lower: str) -> bool:
    return bool(_tokens(lower) & _MONEY_TOKENS)


def format_value(column: str, value: Any) -> str:
    if value is None or value == "":
        return "—"
    lower = column.lower()
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (datetime, date)):
        return value.strftime("%d %b %Y")
    if isinstance(value, str) and _ISO_DATE.fullmatch(value) and "date" in lower:
        try:
            return date.fromisoformat(value).strftime("%d %b %Y")
        except ValueError:
            return value
    if isinstance(value, (Decimal, int, float)):
        if any(marker in lower for marker in _PERCENT_MARKERS):
            return f"{float(value):,.2f}%"
        if _is_count_column(lower):
            if isinstance(value, float) and value.is_integer():
                return str(int(value))
            return str(value) if isinstance(value, int) else f"{value:,.0f}"
        if _is_money_column(lower):
            return format_inr(value)
        if isinstance(value, float):
            return f"{value:,.2f}"
        return str(value)
    return str(value)


def render_table(rows: list[dict[str, Any]], limit: int | None = None) -> str:
    if not rows:
        return "No rows."
    shown = rows if limit is None else rows[:limit]
    columns = list(shown[0].keys())
    rendered = [{col: format_value(col, row.get(col, "")) for col in columns} for row in shown]
    widths = {col: max(len(col), *(len(r[col]) for r in rendered)) for col in columns}
    lines = [
        " | ".join(col.ljust(widths[col]) for col in columns),
        "-+-".join("-" * widths[col] for col in columns),
    ]
    for row in rendered:
        lines.append(" | ".join(row[col].ljust(widths[col]) for col in columns))
    if limit is not None and len(rows) > limit:
        lines.append(f"… {len(rows) - limit} more row(s) omitted; ask for a PDF/Word export for the full table.")
    return "\n".join(lines)


def split_message(text: str, limit: int = 4000) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n".join(current))
            current, current_len = [], 0

    for line in text.splitlines():
        if len(line) > limit:
            flush()
            for start in range(0, len(line), limit):
                chunks.append(line[start : start + limit])
            continue
        addition = len(line) + 1
        if current and current_len + addition > limit:
            flush()
        current.append(line)
        current_len += addition
    flush()
    return chunks
