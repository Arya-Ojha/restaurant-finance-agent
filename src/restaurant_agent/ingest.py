from __future__ import annotations

from collections import Counter
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import Settings, get_settings
from .db import connect_duckdb, jsonable
from .excel_reader import (
    column_letter,
    money_or_zero,
    month_label_from_date,
    normalize_key,
    parse_date,
    parse_decimal,
    parse_int,
    raw_date_text,
    read_workbook_formulas,
    read_workbook_values,
    records_from_rows,
    text_id,
    text_or_empty,
)

TABLE_DDL: dict[str, list[str]] = {
    "outlets": [
        "outlet_code VARCHAR", "outlet_name VARCHAR", "address VARCHAR", "format VARCHAR",
        "seats INTEGER", "swiggy_restaurant_id VARCHAR", "zomato_restaurant_id VARCHAR",
        "upi_mid VARCHAR", "card_mid VARCHAR", "manager VARCHAR", "cashiers VARCHAR",
        "pos VARCHAR", "source_row INTEGER",
    ],
    "daily_sales": [
        "source_row INTEGER", "sale_date DATE", "raw_date_text VARCHAR", "day_name VARCHAR",
        "month_label VARCHAR", "outlet_code VARCHAR", "outlet_name VARCHAR", "channel VARCHAR",
        "orders INTEGER", "gross_sales DECIMAL(18,2)", "discounts DECIMAL(18,2)",
        "loyalty_redeemed DECIMAL(18,2)", "net_sales DECIMAL(18,2)", "gst_sales DECIMAL(18,2)",
        "total_billed DECIMAL(18,2)", "cash_amount DECIMAL(18,2)", "upi_amount DECIMAL(18,2)",
        "card_amount DECIMAL(18,2)", "collected_by_aggregator_or_credit DECIMAL(18,2)",
        "commission DECIMAL(18,2)", "gst_on_commission DECIMAL(18,2)", "penalties DECIMAL(18,2)",
    ],
    "catering_invoices": [
        "source_row INTEGER", "invoice_no VARCHAR", "invoice_date DATE", "event_date DATE",
        "client VARCHAR", "billed_by_outlet VARCHAR", "pax INTEGER", "rate_per_plate DECIMAL(18,2)",
        "gross_amount DECIMAL(18,2)", "discount_amount DECIMAL(18,2)", "net_amount DECIMAL(18,2)",
        "gst_amount DECIMAL(18,2)", "invoice_total DECIMAL(18,2)", "credit_days INTEGER",
        "due_date DATE", "amount_received DECIMAL(18,2)", "received_on DATE",
        "balance_amount DECIMAL(18,2)", "status VARCHAR",
    ],
    "aggregator_payouts": [
        "source_row INTEGER", "settlement_id VARCHAR", "aggregator VARCHAR", "restaurant_id VARCHAR",
        "outlet_name VARCHAR", "period_from DATE", "period_to DATE", "orders INTEGER",
        "net_order_value DECIMAL(18,2)", "commission DECIMAL(18,2)", "gst_on_commission DECIMAL(18,2)",
        "penalties DECIMAL(18,2)", "ads_promotions DECIMAL(18,2)", "tds DECIMAL(18,2)",
        "payout_expected DECIMAL(18,2)", "payout_date DATE", "amount_received DECIMAL(18,2)",
        "utr VARCHAR", "difference_raw DECIMAL(18,2)", "computed_difference DECIMAL(18,2)",
        "status VARCHAR", "remarks VARCHAR",
    ],
    "vendors": [
        "source_row INTEGER", "vendor_id VARCHAR", "vendor_name VARCHAR", "category VARCHAR",
        "status VARCHAR", "gstin VARCHAR", "area VARCHAR", "credit_days INTEGER",
        "contact_person VARCHAR", "phone VARCHAR", "bank_name VARCHAR", "account_no VARCHAR",
        "onboarded_on DATE",
    ],
    "purchase_invoices": [
        "source_row INTEGER", "invoice_no VARCHAR", "invoice_date DATE", "raw_invoice_date_text VARCHAR",
        "vendor_id VARCHAR", "vendor_name_bill VARCHAR", "vendor_gstin VARCHAR", "bill_to VARCHAR",
        "category VARCHAR", "description VARCHAR", "taxable_value DECIMAL(18,2)",
        "gst_rate DECIMAL(10,4)", "cgst DECIMAL(18,2)", "sgst DECIMAL(18,2)", "igst DECIMAL(18,2)",
        "invoice_total DECIMAL(18,2)", "due_date DATE", "amount_paid DECIMAL(18,2)",
        "balance_due DECIMAL(18,2)", "payment_status VARCHAR", "payment_ref VARCHAR",
    ],
    "vendor_payables_snapshot": [
        "source_row INTEGER", "vendor_id VARCHAR", "vendor_name VARCHAR", "category VARCHAR",
        "credit_days INTEGER", "bill_count INTEGER", "invoiced_amount DECIMAL(18,2)",
        "paid_amount DECIMAL(18,2)", "outstanding_amount DECIMAL(18,2)", "not_yet_due DECIMAL(18,2)",
        "overdue_1_30 DECIMAL(18,2)", "overdue_31_60 DECIMAL(18,2)",
        "overdue_61_90 DECIMAL(18,2)", "overdue_90_plus DECIMAL(18,2)",
    ],
    "petty_cash": [
        "source_row INTEGER", "cash_date DATE", "outlet_raw VARCHAR", "outlet_name VARCHAR",
        "item VARCHAR", "paid_to VARCHAR", "amount DECIMAL(18,2)", "bill_available VARCHAR",
        "paid_by_cashier VARCHAR",
    ],
    "cash_upi_variance": [
        "source_row INTEGER", "variance_date DATE", "outlet_raw VARCHAR", "outlet_name VARCHAR",
        "cashier VARCHAR", "pos_cash DECIMAL(18,2)", "pos_upi DECIMAL(18,2)",
        "counted_cash DECIMAL(18,2)", "app_upi DECIMAL(18,2)", "cash_difference DECIMAL(18,2)",
        "upi_difference DECIMAL(18,2)", "net_difference DECIMAL(18,2)", "remarks VARCHAR",
    ],
    "bank_accounts": [
        "source_row INTEGER", "account_name VARCHAR", "bank_name VARCHAR", "branch VARCHAR",
        "account_no VARCHAR", "ifsc VARCHAR", "account_type VARCHAR", "used_for VARCHAR",
        "opening_balance DECIMAL(18,2)",
    ],
    "bank_statement": [
        "source_row INTEGER", "txn_date DATE", "value_date DATE", "narration VARCHAR",
        "ref_no VARCHAR", "withdrawal DECIMAL(18,2)", "deposit DECIMAL(18,2)", "balance DECIMAL(18,2)",
    ],
    "summary_cells": [
        "source_row INTEGER", "column_index INTEGER", "column_letter VARCHAR",
        "value_text VARCHAR", "numeric_value DECIMAL(18,2)",
    ],
    "source_formulas": [
        "sheet_name VARCHAR", "source_row INTEGER", "column_index INTEGER", "column_letter VARCHAR",
        "formula_text VARCHAR", "cached_value_text VARCHAR",
    ],
}


def _columns(table: str) -> list[str]:
    return [definition.split()[0] for definition in TABLE_DDL[table]]


def _insert(conn, table: str, rows: list[tuple[Any, ...]]) -> None:
    if not rows:
        return
    columns = _columns(table)
    placeholders = ", ".join("?" for _ in columns)
    conn.executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})",
        rows,
    )


def _create_schema(conn) -> None:
    for view in (
        "bank_daily_closing", "vendor_open_invoices", "aggregator_settlements_enriched",
        "sales_monthly_outlet_channel",
    ):
        conn.execute(f"DROP VIEW IF EXISTS {view}")
    for table, definitions in TABLE_DDL.items():
        conn.execute(f"DROP TABLE IF EXISTS {table}")
        conn.execute(f"CREATE TABLE {table} ({', '.join(definitions)})")
    conn.execute(
        """
        CREATE VIEW sales_monthly_outlet_channel AS
        SELECT date_trunc('month', sale_date) AS sale_month, month_label, outlet_name, channel,
               SUM(orders) AS orders, SUM(gross_sales) AS gross_sales,
               SUM(discounts) AS discounts, SUM(loyalty_redeemed) AS loyalty_redeemed,
               SUM(net_sales) AS net_sales, SUM(gst_sales) AS gst_sales,
               SUM(total_billed) AS total_billed, SUM(cash_amount) AS cash_amount,
               SUM(upi_amount) AS upi_amount, SUM(card_amount) AS card_amount,
               SUM(collected_by_aggregator_or_credit) AS collected_by_aggregator_or_credit,
               SUM(commission) AS commission, SUM(gst_on_commission) AS gst_on_commission,
               SUM(penalties) AS penalties
        FROM daily_sales
        GROUP BY sale_month, month_label, outlet_name, channel
        """
    )
    conn.execute(
        """
        CREATE VIEW aggregator_settlements_enriched AS
        SELECT a.*, o.outlet_code, o.upi_mid, o.card_mid, o.manager AS outlet_manager
        FROM aggregator_payouts a
        LEFT JOIN outlets o
          ON (a.aggregator = 'Swiggy' AND a.restaurant_id = o.swiggy_restaurant_id)
          OR (a.aggregator = 'Zomato' AND a.restaurant_id = o.zomato_restaurant_id)
        """
    )
    conn.execute(
        """
        CREATE VIEW vendor_open_invoices AS
        SELECT p.*, v.vendor_name AS vendor_name_master, v.status AS vendor_status,
               v.credit_days AS vendor_credit_days
        FROM purchase_invoices p
        LEFT JOIN vendors v ON p.vendor_id = v.vendor_id
        WHERE p.balance_due > 0
        """
    )
    conn.execute(
        """
        CREATE VIEW bank_daily_closing AS
        SELECT txn_date, arg_max(balance, source_row) AS closing_balance,
               SUM(deposit) AS deposits, SUM(withdrawal) AS withdrawals
        FROM bank_statement
        GROUP BY txn_date
        """
    )


def _parse_workbook(data_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    sheets = read_workbook_values(data_path)
    formulas = read_workbook_formulas(data_path)

    outlet_records = records_from_rows(sheets.get("Outlets", []))
    outlet_by_code: dict[str, str] = {}
    outlet_by_key: dict[str, str] = {}
    aggregator_outlet: dict[tuple[str, str], str] = {}
    for record in outlet_records:
        code = text_or_empty(record.get("Outlet code"))
        name = text_or_empty(record.get("Outlet"))
        if code:
            outlet_by_code[code] = name
        if name:
            outlet_by_key[normalize_key(name)] = name
        for aggregator, column in (("Swiggy", "Swiggy restaurant ID"), ("Zomato", "Zomato restaurant ID")):
            restaurant_id = text_id(record.get(column))
            if restaurant_id:
                aggregator_outlet[(aggregator.lower(), restaurant_id)] = name

    aliases = {
        "indira nagar": "Indiranagar",
        "mallaswaram": "Malleshwaram",
        "malleshwaram": "Malleshwaram",
        "kormangala": "Koramangala",
        "koramangala": "Koramangala",
    }

    def canonical_outlet(raw_name: Any = None, raw_code: Any = None) -> str:
        code = text_or_empty(raw_code)
        if code in outlet_by_code:
            return outlet_by_code[code]
        if code.upper().startswith("BLR") and code.upper() in outlet_by_code:
            return outlet_by_code[code.upper()]
        name = text_or_empty(raw_name)
        key = normalize_key(name)
        if key in aliases:
            return aliases[key]
        if key in outlet_by_key:
            return outlet_by_key[key]
        if "central kitchen" in key:
            return "Central Kitchen"
        if "staff canteen" in key:
            return "Staff Canteen (CK)"
        return name

    tables: dict[str, list[tuple[Any, ...]]] = {name: [] for name in TABLE_DDL}

    for record in outlet_records:
        tables["outlets"].append((
            text_or_empty(record.get("Outlet code")), text_or_empty(record.get("Outlet")),
            text_or_empty(record.get("Address")), text_or_empty(record.get("Format")),
            parse_int(record.get("Seats")), text_id(record.get("Swiggy restaurant ID")),
            text_id(record.get("Zomato restaurant ID")), text_or_empty(record.get("UPI MID")),
            text_or_empty(record.get("Card MID")), text_or_empty(record.get("Outlet manager")),
            text_or_empty(record.get("Cashiers")), text_or_empty(record.get("POS")),
            int(record["_row"]),
        ))

    for record in records_from_rows(sheets.get("Daily sales", [])):
        sale_date = parse_date(record.get("Date"))
        month_label = text_or_empty(record.get("Month")) or (month_label_from_date(sale_date) if sale_date else "")
        tables["daily_sales"].append((
            int(record["_row"]), sale_date, raw_date_text(record.get("Date")),
            text_or_empty(record.get("Day")), month_label,
            text_or_empty(record.get("Outlet code")),
            canonical_outlet(record.get("Outlet"), record.get("Outlet code")),
            text_or_empty(record.get("Channel")), parse_int(record.get("Orders")),
            money_or_zero(record.get("Gross sales")), money_or_zero(record.get("Discounts")),
            money_or_zero(record.get("Loyalty redeemed")), money_or_zero(record.get("Net sales")),
            money_or_zero(record.get("GST @5%")), money_or_zero(record.get("Total billed")),
            money_or_zero(record.get("Cash")), money_or_zero(record.get("UPI")),
            money_or_zero(record.get("Card")),
            money_or_zero(record.get("Collected by aggregator / on credit")),
            money_or_zero(record.get("Aggregator commission")),
            money_or_zero(record.get("GST on commission")), money_or_zero(record.get("Penalties")),
        ))

    for record in records_from_rows(sheets.get("Catering invoices", [])):
        tables["catering_invoices"].append((
            int(record["_row"]), text_or_empty(record.get("Invoice no")),
            parse_date(record.get("Invoice date")), parse_date(record.get("Event date")),
            text_or_empty(record.get("Client")), canonical_outlet(record.get("Billed by outlet")),
            parse_int(record.get("Pax")), money_or_zero(record.get("Rate per plate")),
            money_or_zero(record.get("Gross")), money_or_zero(record.get("Discount")),
            money_or_zero(record.get("Net")), money_or_zero(record.get("GST @5%")),
            money_or_zero(record.get("Invoice total")), parse_int(record.get("Credit days")),
            parse_date(record.get("Due date")), money_or_zero(record.get("Amount received")),
            parse_date(record.get("Received on")), money_or_zero(record.get("Balance")),
            text_or_empty(record.get("Status")),
        ))

    for record in records_from_rows(sheets.get("Aggregator payouts", [])):
        aggregator = text_or_empty(record.get("Aggregator"))
        restaurant_id = text_id(record.get("Restaurant ID"))
        outlet = aggregator_outlet.get((aggregator.lower(), restaurant_id), "")
        expected = money_or_zero(record.get("Payout expected"))
        received = money_or_zero(record.get("Amount received"))
        tables["aggregator_payouts"].append((
            int(record["_row"]), text_or_empty(record.get("Settlement ID")), aggregator,
            restaurant_id, outlet, parse_date(record.get("Period from")),
            parse_date(record.get("Period to")), parse_int(record.get("Orders")),
            money_or_zero(record.get("Net order value")), money_or_zero(record.get("Commission")),
            money_or_zero(record.get("GST on commission (18%)")), money_or_zero(record.get("Penalties")),
            money_or_zero(record.get("Ads / promotions")), money_or_zero(record.get("TDS 194-O")),
            expected, parse_date(record.get("Payout date")), received,
            text_or_empty(record.get("UTR")), parse_decimal(record.get("Difference")),
            received - expected, text_or_empty(record.get("Status")),
            text_or_empty(record.get("Remarks")),
        ))

    for record in records_from_rows(sheets.get("Vendors", [])):
        tables["vendors"].append((
            int(record["_row"]), text_or_empty(record.get("Vendor ID")),
            text_or_empty(record.get("Vendor name")), text_or_empty(record.get("Category")),
            text_or_empty(record.get("Status")), text_or_empty(record.get("GSTIN")),
            text_or_empty(record.get("Area")), parse_int(record.get("Credit days")),
            text_or_empty(record.get("Contact person")), text_or_empty(record.get("Phone")),
            text_or_empty(record.get("Bank")), text_or_empty(record.get("Account no")),
            parse_date(record.get("Onboarded on")),
        ))

    for record in records_from_rows(sheets.get("Purchase invoices", [])):
        tables["purchase_invoices"].append((
            int(record["_row"]), text_id(record.get("Vendor invoice no")),
            parse_date(record.get("Invoice date")), raw_date_text(record.get("Invoice date")),
            text_or_empty(record.get("Vendor ID")), text_or_empty(record.get("Vendor name (as on bill)")),
            text_or_empty(record.get("Vendor GSTIN")), text_or_empty(record.get("Bill to")),
            text_or_empty(record.get("Category")), text_or_empty(record.get("Description")),
            money_or_zero(record.get("Taxable value")), parse_decimal(record.get("GST rate")),
            money_or_zero(record.get("CGST")), money_or_zero(record.get("SGST")),
            money_or_zero(record.get("IGST")), money_or_zero(record.get("Invoice total")),
            parse_date(record.get("Due date")), money_or_zero(record.get("Amount paid")),
            money_or_zero(record.get("Balance due")), text_or_empty(record.get("Payment status")),
            text_or_empty(record.get("Payment ref")),
        ))

    for record in records_from_rows(sheets.get("Vendor payables", []), header_row=3):
        vendor_id = text_or_empty(record.get("Vendor ID"))
        if vendor_id.lower() == "total":
            continue
        tables["vendor_payables_snapshot"].append((
            int(record["_row"]), vendor_id, text_or_empty(record.get("Vendor name")),
            text_or_empty(record.get("Category")), parse_int(record.get("Credit days")),
            parse_int(record.get("No. of bills")), money_or_zero(record.get("Invoiced")),
            money_or_zero(record.get("Paid")), money_or_zero(record.get("Outstanding")),
            money_or_zero(record.get("Not yet due")), money_or_zero(record.get("Overdue 1-30 days")),
            money_or_zero(record.get("Overdue 31-60 days")), money_or_zero(record.get("Overdue 61-90 days")),
            money_or_zero(record.get("Overdue 90+ days")),
        ))

    for record in records_from_rows(sheets.get("Petty cash", [])):
        tables["petty_cash"].append((
            int(record["_row"]), parse_date(record.get("Date")), text_or_empty(record.get("Outlet")),
            canonical_outlet(record.get("Outlet")), text_or_empty(record.get("Item")),
            text_or_empty(record.get("Paid to")), money_or_zero(record.get("Amount")),
            text_or_empty(record.get("Bill available")), text_or_empty(record.get("Paid by (cashier)")),
        ))

    for record in records_from_rows(sheets.get("Cash-UPI variance", [])):
        tables["cash_upi_variance"].append((
            int(record["_row"]), parse_date(record.get("Date")), text_or_empty(record.get("Outlet")),
            canonical_outlet(record.get("Outlet")), text_or_empty(record.get("Cashier")),
            money_or_zero(record.get("Cash as per POS")), money_or_zero(record.get("UPI as per POS")),
            money_or_zero(record.get("Cash counted at closing")),
            money_or_zero(record.get("UPI as per payment app report")),
            money_or_zero(record.get("Cash difference")), money_or_zero(record.get("UPI difference")),
            money_or_zero(record.get("Net difference")), text_or_empty(record.get("Cashier remarks")),
        ))

    for record in records_from_rows(sheets.get("Bank accounts", [])):
        tables["bank_accounts"].append((
            int(record["_row"]), text_or_empty(record.get("Account")), text_or_empty(record.get("Bank")),
            text_or_empty(record.get("Branch")), text_or_empty(record.get("Account no")),
            text_or_empty(record.get("IFSC")), text_or_empty(record.get("Type")),
            text_or_empty(record.get("Used for")), parse_decimal(record.get("Opening balance 1 Sep 2026")),
        ))

    for record in records_from_rows(sheets.get("Bank statement", [])):
        tables["bank_statement"].append((
            int(record["_row"]), parse_date(record.get("Txn date")), parse_date(record.get("Value date")),
            text_or_empty(record.get("Narration")), text_or_empty(record.get("Ref no")),
            money_or_zero(record.get("Withdrawal (Dr)")), money_or_zero(record.get("Deposit (Cr)")),
            money_or_zero(record.get("Balance")),
        ))

    for row_index, row in enumerate(sheets.get("Summary", []), start=1):
        for col_index, value in enumerate(row, start=1):
            if value is None or str(value).strip() == "":
                continue
            tables["summary_cells"].append((
                row_index, col_index, column_letter(col_index), text_id(value), parse_decimal(value),
            ))

    for sheet_name, sheet_formulas in formulas.items():
        sheet_rows = sheets.get(sheet_name, [])
        for (row_number, col_number), formula in sheet_formulas.items():
            cached = ""
            if 1 <= row_number <= len(sheet_rows) and 1 <= col_number <= len(sheet_rows[row_number - 1]):
                cached = text_id(sheet_rows[row_number - 1][col_number - 1])
            tables["source_formulas"].append((
                sheet_name, row_number, col_number, column_letter(col_number), formula, cached,
            ))

    return tables


def _bucket_totals(rows: list[tuple], asof) -> dict[str, Decimal]:
    totals = {
        "outstanding": Decimal("0"), "not_yet_due": Decimal("0"), "overdue": Decimal("0"),
        "overdue_1_30": Decimal("0"), "overdue_31_60": Decimal("0"),
        "overdue_61_90": Decimal("0"), "overdue_90_plus": Decimal("0"),
    }
    for amount, due in rows:
        amount = Decimal(amount)
        if amount <= 0 or due is None:
            continue
        totals["outstanding"] += amount
        if due >= asof:
            totals["not_yet_due"] += amount
        else:
            totals["overdue"] += amount
            if due >= asof - timedelta(days=30):
                totals["overdue_1_30"] += amount
            elif due >= asof - timedelta(days=60):
                totals["overdue_31_60"] += amount
            elif due >= asof - timedelta(days=90):
                totals["overdue_61_90"] += amount
            else:
                totals["overdue_90_plus"] += amount
    return totals


def quality_checks(conn) -> dict[str, Any]:
    counts = {}
    for table in TABLE_DDL:
        counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

    daily_errors = int(conn.execute(
        """
        SELECT COUNT(*) FROM daily_sales
        WHERE ABS(gross_sales - discounts - loyalty_redeemed - net_sales) > 0.015
           OR ABS(net_sales + gst_sales - total_billed) > 0.015
           OR ABS(cash_amount + upi_amount + card_amount + collected_by_aggregator_or_credit - total_billed) > 0.015
        """
    ).fetchone()[0])

    settlement_mismatches = 0
    settlements = conn.execute(
        "SELECT outlet_name, aggregator, period_from, period_to, net_order_value, orders, "
        "commission, gst_on_commission, penalties FROM aggregator_payouts ORDER BY settlement_id"
    ).fetchall()
    for outlet, channel, period_from, period_to, net_value, orders, commission, gst_commission, penalties in settlements:
        row = conn.execute(
            """
            SELECT COALESCE(SUM(net_sales),0), COALESCE(SUM(orders),0), COALESCE(SUM(commission),0),
                   COALESCE(SUM(gst_on_commission),0), COALESCE(SUM(penalties),0)
            FROM daily_sales
            WHERE outlet_name = ? AND channel = ? AND sale_date BETWEEN ? AND ?
            """,
            [outlet, channel, period_from, period_to],
        ).fetchone()
        expected = [Decimal(str(x)) for x in (net_value, orders, commission, gst_commission, penalties)]
        actual = [Decimal(str(x)) for x in row]
        if any(abs(a - e) > Decimal("0.015") for a, e in zip(actual, expected)):
            settlement_mismatches += 1

    asof_row = conn.execute("SELECT MAX(txn_date) FROM bank_statement").fetchone()
    asof = asof_row[0]
    payables_mismatches = 0
    snapshots = conn.execute(
        "SELECT vendor_id, outstanding_amount, not_yet_due, overdue_1_30, overdue_31_60, "
        "overdue_61_90, overdue_90_plus FROM vendor_payables_snapshot"
    ).fetchall()
    for vendor_id, outstanding, not_due, od1, od2, od3, od4 in snapshots:
        rows = conn.execute(
            "SELECT balance_due, due_date FROM purchase_invoices WHERE vendor_id = ? AND balance_due > 0",
            [vendor_id],
        ).fetchall()
        computed = _bucket_totals(rows, asof)
        expected_values = [Decimal(str(x)) for x in (outstanding, not_due, od1, od2, od3, od4)]
        computed_values = [
            computed["outstanding"], computed["not_yet_due"], computed["overdue_1_30"],
            computed["overdue_31_60"], computed["overdue_61_90"], computed["overdue_90_plus"],
        ]
        if any(abs(a - e) > Decimal("0.02") for a, e in zip(computed_values, expected_values)):
            payables_mismatches += 1

    bank_errors = 0
    previous_balance = None
    for withdrawal, deposit, balance in conn.execute(
        "SELECT withdrawal, deposit, balance FROM bank_statement ORDER BY source_row"
    ).fetchall():
        if previous_balance is not None:
            expected = previous_balance - Decimal(str(withdrawal)) + Decimal(str(deposit))
            if abs(expected - Decimal(str(balance))) > Decimal("0.015"):
                bank_errors += 1
        previous_balance = Decimal(str(balance))

    vendor_name_variants = int(conn.execute(
        """
        SELECT COUNT(*) FROM purchase_invoices p JOIN vendors v ON p.vendor_id = v.vendor_id
        WHERE TRIM(p.vendor_name_bill) <> TRIM(v.vendor_name)
        """
    ).fetchone()[0])

    return jsonable({
        "counts": counts,
        "daily_arithmetic_error_rows": daily_errors,
        "settlement_daily_tie_mismatches": settlement_mismatches,
        "vendor_payables_snapshot_mismatch_vendors": payables_mismatches,
        "bank_balance_sequence_errors": bank_errors,
        "purchase_vendor_name_variants": vendor_name_variants,
    })


def ingest_workbook(settings: Settings) -> dict[str, Any]:
    settings.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    tables = _parse_workbook(settings.data_path)
    if settings.duckdb_path.exists():
        settings.duckdb_path.unlink()
    conn = connect_duckdb(settings.duckdb_path)
    try:
        _create_schema(conn)
        for table, rows in tables.items():
            _insert(conn, table, rows)
        checks = quality_checks(conn)
        return {"database": str(settings.duckdb_path), "source": str(settings.data_path), "quality_checks": checks}
    finally:
        conn.close()


def main() -> None:
    settings = get_settings()
    result = ingest_workbook(settings)
    print(result)
    print(Counter({k: v for k, v in result["quality_checks"]["counts"].items()}))


if __name__ == "__main__":
    main()
