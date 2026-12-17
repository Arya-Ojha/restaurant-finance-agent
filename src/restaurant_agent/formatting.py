from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any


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
    grouped = _indian_group(("-" if sign else "") + whole)
    return f"₹{grouped}." + fraction if decimals else f"₹{grouped}"


def format_value(column: str, value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, (datetime, date)):
        return value.strftime("%d %b %Y")
    lower = column.lower()
    if isinstance(value, (Decimal, int, float)) and any(
        marker in lower
        for marker in ("share", "percent", "%", "percentage")
    ):
        return f"{float(value):,.2f}%"
    money_markers = (
        "sales", "billed", "amount", "expected", "received", "shortfall", "outstanding",
        "balance", "disbursement", "commission", "penalt", "ads", "tds", "deposit",
        "withdrawal", "paid", "invoiced", "due", "overdue", "payable", "value", "cash",
        "upi", "gst", "discount", "loyalty", "resulting", "margin",
    )
    count_markers = (
        "rows", "row count", "count", "settlements", "bills", "vendors",
        "transactions", "orders", "pax", "seats", "credit_days", "credit days",
        "days", "source rows",
    )
    has_count = any(marker in lower for marker in count_markers)
    money_exceptions = (
        lower.startswith("overdue")
        or "outstanding" in lower
        or "not_yet_due" in lower
        or "amount_due" in lower
    )
    if isinstance(value, (Decimal, int, float)) and has_count and not money_exceptions:
        return f"{float(value):,.0f}" if isinstance(value, float) else str(value)
    if isinstance(value, (Decimal, int, float)) and any(marker in lower for marker in money_markers):
        return format_inr(value)
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


def _is_money_column(column: str) -> bool:
    lower = column.lower()
    return any(
        marker in lower
        for marker in (
            "sales", "billed", "amount", "expected", "received", "shortfall", "outstanding",
            "balance", "commission", "penalt", "ads", "tds", "deposit", "withdrawal", "paid",
            "invoiced", "gst", "discount", "loyalty", "cash", "upi", "resulting",
        )
    )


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


def result_to_text(result: dict[str, Any]) -> str:
    parts: list[str] = [str(result.get("title", "Result"))]
    headline = result.get("headline") or {}
    if headline:
        parts.append("")
        for label, value in headline.items():
            if isinstance(value, (dict, list)):
                continue
            parts.append(f"{label}: {format_value(str(label), value)}")
    table = result.get("table") or []
    if table:
        display_columns = result.get("display_columns")
        display_table = table
        if display_columns:
            display_table = [
                {column: row.get(column, "") for column in display_columns} for row in table
            ]
        parts.extend(["", render_table(display_table, limit=result.get("display_row_limit", 20))])
    for section_name, section in (result.get("sections") or {}).items():
        if isinstance(section, dict) and section.get("headline"):
            parts.extend(["", str(section_name).replace("_", " ").title() + ":"])
            for label, value in section["headline"].items():
                if not isinstance(value, (dict, list)):
                    parts.append(f"  {label}: {format_value(str(label), value)}")
    basis = result.get("basis")
    if basis:
        parts.extend(["", f"Basis: {basis}"])
    caveats = result.get("caveats") or []
    if caveats:
        parts.append("Notes:")
        parts.extend(f"- {caveat}" for caveat in caveats)
    sources = result.get("sources") or []
    if sources:
        parts.append("Sources:")
        parts.extend(f"- {source}" for source in sources)
    return "\n".join(parts).strip()


def split_message(text: str, limit: int = 4000) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines():
        addition = len(line) + 1
        if current and current_len + addition > limit:
            chunks.append("\n".join(current))
            current, current_len = [], 0
        if len(line) > limit:
            chunks.append(line[:limit])
            continue
        current.append(line)
        current_len += addition
    if current:
        chunks.append("\n".join(current))
    return chunks
