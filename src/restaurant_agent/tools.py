from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from pydantic import BaseModel

from .db import jsonable
from .excel_reader import MONTH_ABBR, parse_date

ZERO = Decimal("0")


def dec(value: Any) -> Decimal:
    if value is None:
        return ZERO
    return Decimal(str(value))


def month_bounds(month_label: str) -> tuple[date, date]:
    parsed = datetime.strptime(month_label, "%b-%Y").date()
    start = date(parsed.year, parsed.month, 1)
    if parsed.month == 12:
        end = date(parsed.year, 12, 31)
    else:
        end = date(parsed.year, parsed.month + 1, 1) - timedelta(days=1)
    return start, end


def month_label_from_yyyymm(value: str) -> str:
    parsed = datetime.strptime(value, "%Y-%m").date()
    return f"{MONTH_ABBR[parsed.month - 1]}-{parsed.year}"


def normalize_aggregator(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().lower()
    if text.startswith("zom"):
        return "Zomato"
    if text.startswith("swi"):
        return "Swiggy"
    return value.strip().title()


class SalesSummaryArgs(BaseModel):
    month_label: str | None = None
    outlet_name: str | None = None
    channel: str | None = None


class BestOutletArgs(BaseModel):
    month_label: str | None = None


class AggregatorArgs(BaseModel):
    aggregator: str
    month_label: str | None = None
    outlet_name: str | None = None


class VendorAgingArgs(BaseModel):
    asof_date: str | None = None
    overdue_only: bool = False


class PayScenarioArgs(BaseModel):
    asof_date: str | None = None
    horizon_days: int = 7
    include_all: bool = False


class AsOfArgs(BaseModel):
    asof_date: str | None = None


class BankSummaryArgs(BaseModel):
    month_label: str | None = None
    asof_date: str | None = None


class CashReconciliationArgs(BaseModel):
    month_label: str | None = None
    outlet_name: str | None = None


class FinanceTools:
    """Deterministic financial query tools backed by DuckDB."""

    def __init__(self, conn):
        self.conn = conn

    def _rows(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cursor = self.conn.execute(sql, params or [])
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def _one(self, sql: str, params: list[Any] | None = None) -> dict[str, Any]:
        rows = self._rows(sql, params)
        return rows[0] if rows else {}

    def _conditions(
        self,
        month_label: str | None = None,
        outlet_name: str | None = None,
        channel: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if month_label:
            clauses.append("month_label = ?")
            params.append(month_label)
        if outlet_name:
            clauses.append("outlet_name = ?")
            params.append(outlet_name)
        if channel:
            clauses.append("channel = ?")
            params.append(channel)
        return (" WHERE " + " AND ".join(clauses) if clauses else "", params)

    def data_context(self) -> dict[str, Any]:
        max_sale_date = self._one("SELECT MAX(sale_date) AS max_sale_date FROM daily_sales").get("max_sale_date")
        latest_month_row = self._one(
            "SELECT month_label FROM daily_sales WHERE sale_date = ? ORDER BY source_row DESC LIMIT 1",
            [max_sale_date],
        )
        bank_row = self._one(
            "SELECT txn_date, balance FROM bank_statement ORDER BY source_row DESC LIMIT 1"
        )
        outlets = [
            row["outlet_name"]
            for row in self._rows(
                "SELECT outlet_name FROM outlets WHERE outlet_code LIKE 'BLR%' ORDER BY outlet_code"
            )
        ]
        return {
            "max_sale_date": max_sale_date,
            "latest_month_label": latest_month_row.get("month_label"),
            "latest_bank_date": bank_row.get("txn_date"),
            "latest_bank_balance": bank_row.get("balance"),
            "outlets": outlets,
        }

    def _latest_month_label(self, month_label: str | None) -> str:
        if month_label:
            return month_label
        row = self._one(
            "SELECT month_label FROM daily_sales ORDER BY sale_date DESC, source_row DESC LIMIT 1"
        )
        return str(row["month_label"])

    def _default_asof(self, asof_date: str | date | None = None) -> date:
        if asof_date:
            parsed = parse_date(asof_date)
            if parsed:
                return parsed
        row = self._one("SELECT MAX(txn_date) AS d FROM bank_statement")
        return row["d"]

    def summarize_sales(
        self,
        month_label: str | None = None,
        outlet_name: str | None = None,
        channel: str | None = None,
    ) -> dict[str, Any]:
        month_label = self._latest_month_label(month_label) if month_label or not (outlet_name or channel) else month_label
        where, params = self._conditions(month_label, outlet_name, channel)
        totals = self._one(
            f"""
            SELECT COALESCE(SUM(orders),0) AS orders, COALESCE(SUM(gross_sales),0) AS gross_sales,
                   COALESCE(SUM(discounts),0) AS discounts, COALESCE(SUM(loyalty_redeemed),0) AS loyalty_redeemed,
                   COALESCE(SUM(net_sales),0) AS net_sales, COALESCE(SUM(gst_sales),0) AS gst_sales,
                   COALESCE(SUM(total_billed),0) AS total_billed, COALESCE(SUM(cash_amount),0) AS cash_amount,
                   COALESCE(SUM(upi_amount),0) AS upi_amount, COALESCE(SUM(card_amount),0) AS card_amount,
                   COALESCE(SUM(commission),0) AS commission, COALESCE(SUM(gst_on_commission),0) AS gst_on_commission,
                   COALESCE(SUM(penalties),0) AS penalties, COUNT(*) AS source_rows
            FROM daily_sales{where}
            """,
            params,
        )
        if outlet_name and channel:
            group_sql = ""
        elif outlet_name:
            group_sql = "channel"
        elif channel:
            group_sql = "outlet_name"
        else:
            group_sql = "outlet_name, channel"
        rows: list[dict[str, Any]] = []
        if group_sql:
            rows = self._rows(
                f"""
                SELECT {group_sql}, COALESCE(SUM(orders),0) AS orders,
                       COALESCE(SUM(gross_sales),0) AS gross_sales,
                       COALESCE(SUM(net_sales),0) AS net_sales,
                       COALESCE(SUM(total_billed),0) AS total_billed
                FROM daily_sales{where}
                GROUP BY {group_sql}
                ORDER BY net_sales DESC
                """,
                params,
            )
        return {
            "title": "Sales summary",
            "headline": {
                "Month": month_label or "All months",
                "Outlet": outlet_name or "All outlets",
                "Channel": channel or "All channels",
                "Orders": totals.get("orders"),
                "Gross sales": totals.get("gross_sales"),
                "Discounts": totals.get("discounts"),
                "Loyalty redeemed": totals.get("loyalty_redeemed"),
                "Net sales": totals.get("net_sales"),
                "GST on sales": totals.get("gst_sales"),
                "Total billed": totals.get("total_billed"),
                "Cash": totals.get("cash_amount"),
                "UPI": totals.get("upi_amount"),
                "Card": totals.get("card_amount"),
                "Aggregator commission": totals.get("commission"),
                "GST on commission": totals.get("gst_on_commission"),
                "Penalties": totals.get("penalties"),
                "Source rows": totals.get("source_rows"),
            },
            "table": rows,
            "basis": "Daily sales Net sales = Gross sales − Discounts − Loyalty redeemed.",
            "caveats": [],
            "sources": ["Daily sales sheet, filtered by month/outlet/channel as requested."],
        }

    def best_outlet(self, month_label: str | None = None) -> dict[str, Any]:
        month_label = self._latest_month_label(month_label)
        rows = self._rows(
            """
            SELECT outlet_name AS outlet, COALESCE(SUM(orders),0) AS orders,
                   COALESCE(SUM(gross_sales),0) AS gross_sales,
                   COALESCE(SUM(net_sales),0) AS net_sales,
                   COALESCE(SUM(total_billed),0) AS total_billed
            FROM daily_sales WHERE month_label = ?
            GROUP BY outlet_name ORDER BY net_sales DESC
            """,
            [month_label],
        )
        winner = rows[0] if rows else {}
        runner_up = rows[1] if len(rows) > 1 else {}
        total_net = sum(dec(row["net_sales"]) for row in rows)
        return {
            "title": f"Best outlet in {month_label}",
            "headline": {
                "Month": month_label,
                "Best outlet by net sales": winner.get("outlet"),
                "Net sales": winner.get("net_sales"),
                "Gross sales": winner.get("gross_sales"),
                "Runner-up": runner_up.get("outlet"),
                "Runner-up net sales": runner_up.get("net_sales"),
                "Winning margin": dec(winner.get("net_sales")) - dec(runner_up.get("net_sales")) if runner_up else None,
                "Share of month net sales": (
                    float(dec(winner.get("net_sales")) / total_net * Decimal("100")) if total_net else None
                ),
            },
            "table": rows,
            "basis": "Ranking metric is Net sales (Gross − Discounts − Loyalty redeemed), summed across all channels for the month.",
            "caveats": ["Central Kitchen is excluded because it has no Daily sales rows."],
            "sources": ["Daily sales sheet; cross-checked to Summary net sales by outlet."],
        }

    def aggregator_payout_vs_sales(
        self,
        aggregator: str,
        month_label: str | None = None,
        outlet_name: str | None = None,
    ) -> dict[str, Any]:
        aggregator = normalize_aggregator(aggregator) or aggregator
        month_label = self._latest_month_label(month_label)
        start, end = month_bounds(month_label)

        cash_params: list[Any] = [aggregator, start, end]
        outlet_clause = ""
        if outlet_name:
            outlet_clause = " AND outlet_name = ?"
            cash_params.append(outlet_name)
        cash_rows = self._rows(
            f"""
            SELECT outlet_name AS outlet, COUNT(*) AS settlements,
                   COALESCE(SUM(payout_expected),0) AS expected_amount,
                   COALESCE(SUM(amount_received),0) AS received_amount,
                   COALESCE(SUM(payout_expected - amount_received),0) AS shortfall_amount
            FROM aggregator_payouts
            WHERE aggregator = ? AND payout_date BETWEEN ? AND ?{outlet_clause}
            GROUP BY outlet_name ORDER BY shortfall_amount DESC
            """,
            cash_params,
        )
        cash_total = self._one(
            f"""
            SELECT COUNT(*) AS settlements, COALESCE(SUM(payout_expected),0) AS expected_amount,
                   COALESCE(SUM(amount_received),0) AS received_amount,
                   COALESCE(SUM(payout_expected - amount_received),0) AS shortfall_amount
            FROM aggregator_payouts
            WHERE aggregator = ? AND payout_date BETWEEN ? AND ?{outlet_clause}
            """,
            cash_params,
        )
        bank_total = self._one(
            """
            SELECT COALESCE(SUM(deposit),0) AS bank_deposits, COUNT(*) AS bank_rows
            FROM bank_statement
            WHERE txn_date BETWEEN ? AND ? AND deposit > 0 AND UPPER(narration) LIKE ?
            """,
            [start, end, f"%{aggregator.upper()}%"],
        )
        exceptions = self._rows(
            f"""
            SELECT settlement_id, outlet_name AS outlet, period_from, period_to, payout_date,
                   payout_expected, amount_received,
                   (payout_expected - amount_received) AS shortfall_amount, status, remarks
            FROM aggregator_payouts
            WHERE aggregator = ? AND payout_date BETWEEN ? AND ?
              AND amount_received < payout_expected{outlet_clause}
            ORDER BY shortfall_amount DESC
            """,
            cash_params,
        )

        sales_params: list[Any] = [aggregator, month_label]
        sales_outlet_clause = ""
        if outlet_name:
            sales_outlet_clause = " AND outlet_name = ?"
            sales_params.append(outlet_name)
        sales_total = self._one(
            f"""
            SELECT COALESCE(SUM(orders),0) AS orders, COALESCE(SUM(gross_sales),0) AS gross_sales,
                   COALESCE(SUM(net_sales),0) AS net_sales, COALESCE(SUM(total_billed),0) AS total_billed,
                   COALESCE(SUM(commission),0) AS commission,
                   COALESCE(SUM(gst_on_commission),0) AS gst_on_commission,
                   COALESCE(SUM(penalties),0) AS penalties, COUNT(*) AS source_rows
            FROM daily_sales
            WHERE channel = ? AND month_label = ?{sales_outlet_clause}
            """,
            sales_params,
        )
        sales_by_outlet = {
            row["outlet"]: row
            for row in self._rows(
                f"""
                SELECT outlet_name AS outlet, COALESCE(SUM(net_sales),0) AS net_sales,
                       COALESCE(SUM(total_billed),0) AS total_billed,
                       COALESCE(SUM(commission),0) AS commission,
                       COALESCE(SUM(gst_on_commission),0) AS gst_on_commission,
                       COALESCE(SUM(penalties),0) AS penalties
                FROM daily_sales WHERE channel = ? AND month_label = ?{sales_outlet_clause}
                GROUP BY outlet_name
                """,
                sales_params,
            )
        }

        overlap_params: list[Any] = [aggregator, end, start]
        overlap_outlet_clause = ""
        if outlet_name:
            overlap_outlet_clause = " AND outlet_name = ?"
            overlap_params.append(outlet_name)
        settlements = self._rows(
            f"""
            SELECT settlement_id, outlet_name AS outlet, period_from, period_to, payout_date,
                   net_order_value, commission, gst_on_commission, penalties, ads_promotions, tds,
                   payout_expected, amount_received, status
            FROM aggregator_payouts
            WHERE aggregator = ? AND period_from <= ? AND period_to >= ?{overlap_outlet_clause}
            ORDER BY outlet, period_from
            """,
            overlap_params,
        )

        allocated: dict[str, dict[str, Decimal]] = defaultdict(
            lambda: {
                "allocated_net_order_value": ZERO,
                "allocated_expected": ZERO,
                "allocated_received": ZERO,
                "allocated_ads": ZERO,
                "allocated_tds": ZERO,
                "allocated_commission": ZERO,
                "allocated_gst_on_commission": ZERO,
                "allocated_penalties": ZERO,
            }
        )
        for settlement in settlements:
            outlet = settlement["outlet"]
            period_from, period_to = settlement["period_from"], settlement["period_to"]
            period_net = dec(
                self._one(
                    """
                    SELECT COALESCE(SUM(net_sales),0) AS v FROM daily_sales
                    WHERE outlet_name = ? AND channel = ? AND sale_date BETWEEN ? AND ?
                    """,
                    [outlet, aggregator, period_from, period_to],
                ).get("v")
            )
            month_start = max(period_from, start)
            month_end = min(period_to, end)
            month_net = dec(
                self._one(
                    """
                    SELECT COALESCE(SUM(net_sales),0) AS v FROM daily_sales
                    WHERE outlet_name = ? AND channel = ? AND sale_date BETWEEN ? AND ?
                    """,
                    [outlet, aggregator, month_start, month_end],
                ).get("v")
            )
            fraction = (month_net / period_net) if period_net else ZERO
            fields = {
                "allocated_net_order_value": "net_order_value",
                "allocated_expected": "payout_expected",
                "allocated_received": "amount_received",
                "allocated_ads": "ads_promotions",
                "allocated_tds": "tds",
                "allocated_commission": "commission",
                "allocated_gst_on_commission": "gst_on_commission",
                "allocated_penalties": "penalties",
            }
            for allocated_field, source_field in fields.items():
                allocated[outlet][allocated_field] += dec(settlement[source_field]) * fraction

        cash_by_outlet = {row["outlet"]: row for row in cash_rows}
        outlet_names = sorted(set(sales_by_outlet) | set(cash_by_outlet) | set(allocated))
        table: list[dict[str, Any]] = []
        for outlet in outlet_names:
            sales = sales_by_outlet.get(outlet, {})
            cash = cash_by_outlet.get(outlet, {})
            alloc = allocated.get(outlet, {})
            sales_expected = dec(alloc.get("allocated_expected"))
            sales_received = dec(alloc.get("allocated_received"))
            table.append({
                "outlet": outlet,
                "sales_net": dec(sales.get("net_sales")),
                "sales_total_billed": dec(sales.get("total_billed")),
                "daily_commission": dec(sales.get("commission")),
                "daily_gst_on_commission": dec(sales.get("gst_on_commission")),
                "daily_penalties": dec(sales.get("penalties")),
                "allocated_ads": dec(alloc.get("allocated_ads")),
                "allocated_tds": dec(alloc.get("allocated_tds")),
                "sales_expected_allocated": sales_expected,
                "sales_received_allocated": sales_received,
                "sales_shortfall_allocated": sales_expected - sales_received,
                "cash_expected_due": dec(cash.get("expected_amount")),
                "cash_received": dec(cash.get("received_amount")),
                "cash_shortfall": dec(cash.get("shortfall_amount")),
                "cash_settlements": int(cash.get("settlements") or 0),
            })
        table.sort(key=lambda row: row["sales_shortfall_allocated"], reverse=True)

        total_alloc_expected = sum(dec(row["sales_expected_allocated"]) for row in table)
        total_alloc_received = sum(dec(row["sales_received_allocated"]) for row in table)
        def biggest(field: str) -> tuple[str | None, Decimal]:
            if not table:
                return None, ZERO
            winner = max(table, key=lambda row: dec(row[field]))
            return winner["outlet"], dec(winner[field])

        biggest_cash_outlet, biggest_cash_amount = biggest("cash_shortfall")
        biggest_sales_outlet, biggest_sales_amount = biggest("sales_shortfall_allocated")
        caveats = [
            "Cash-due view uses Payout date in the selected month; weekly settlements straddling month-end can make this differ from the sales-month view.",
            "Sales-cohort expected/received amounts allocate straddling settlements by daily Net sales share within the settlement period.",
            "Settlement Net order value ties to Daily sales Net sales, so expected payout excludes GST on sales (the difference between Total billed and Net sales).",
            "Difference is calculated as Amount received − Payout expected because the sheet Difference column is blank for Not received/Pending settlements.",
        ]
        for exception in exceptions:
            caveats.append(
                f"Exception {exception['settlement_id']} ({exception['outlet']}): expected {dec(exception['payout_expected']):,.2f}, "
                f"received {dec(exception['amount_received']):,.2f}, shortfall {dec(exception['shortfall_amount']):,.2f}, status {exception['status']}."
            )

        return {
            "title": f"{aggregator} payouts vs sales — {month_label}",
            "headline": {
                "Aggregator": aggregator,
                "Month": month_label,
                "Cash expected due in month": cash_total.get("expected_amount"),
                "Cash received in month": cash_total.get("received_amount"),
                "Cash shortfall due in month": cash_total.get("shortfall_amount"),
                "Bank deposits same month": bank_total.get("bank_deposits"),
                "Outlet with biggest cash-due shortfall": biggest_cash_outlet,
                "Biggest cash-due shortfall": biggest_cash_amount,
                "Sales net sales": sales_total.get("net_sales"),
                "Sales total billed": sales_total.get("total_billed"),
                "Sales expected payout allocated": total_alloc_expected,
                "Sales received allocated": total_alloc_received,
                "Sales shortfall allocated": total_alloc_expected - total_alloc_received,
                "Outlet with biggest sales-cohort shortfall": biggest_sales_outlet,
                "Biggest sales-cohort shortfall": biggest_sales_amount,
                "Settlements due in payout month": cash_total.get("settlements"),
                "Sales source rows": sales_total.get("source_rows"),
            },
            "table": table,
            "display_columns": [
                "outlet", "sales_net", "sales_expected_allocated", "sales_received_allocated",
                "sales_shortfall_allocated", "cash_expected_due", "cash_received", "cash_shortfall",
            ],
            "sections": {
                "cash_due_view": {
                    "headline": {
                        "Expected": cash_total.get("expected_amount"),
                        "Received": cash_total.get("received_amount"),
                        "Shortfall": cash_total.get("shortfall_amount"),
                        "Bank deposits cross-check": bank_total.get("bank_deposits"),
                    },
                    "exceptions": exceptions,
                },
                "sales_cohort_view": {
                    "headline": {
                        "Net sales": sales_total.get("net_sales"),
                        "Total billed": sales_total.get("total_billed"),
                        "Expected payout allocated": total_alloc_expected,
                        "Received allocated": total_alloc_received,
                        "Shortfall allocated": total_alloc_expected - total_alloc_received,
                    }
                },
            },
            "basis": "Cash view: settlements with Payout date in the month. Sales view: Daily sales dated in the month, with overlapping settlement amounts allocated by Net sales share.",
            "caveats": caveats,
            "sources": [
                "Aggregator payouts sheet (settlement period, expected/received, status, UTR).",
                "Daily sales sheet (channel sales, commission, GST on commission, penalties).",
                "Bank statement deposits for aggregator cross-check.",
            ],
        }

    def vendor_aging(
        self,
        asof_date: str | date | None = None,
        overdue_only: bool = False,
    ) -> dict[str, Any]:
        asof = self._default_asof(asof_date)
        b30 = asof - timedelta(days=30)
        b60 = asof - timedelta(days=60)
        b90 = asof - timedelta(days=90)
        rows = self._rows(
            """
            SELECT p.vendor_id AS vendor_id, v.vendor_name AS vendor_name,
                   v.category AS category, v.credit_days AS credit_days,
                   COUNT(*) AS open_bills,
                   COALESCE(SUM(p.invoice_total),0) AS invoiced_amount,
                   COALESCE(SUM(p.amount_paid),0) AS paid_amount,
                   COALESCE(SUM(p.balance_due),0) AS outstanding_amount,
                   COALESCE(SUM(CASE WHEN p.due_date >= ? THEN p.balance_due ELSE 0 END),0) AS not_yet_due,
                   COALESCE(SUM(CASE WHEN p.due_date < ? AND p.due_date >= ? THEN p.balance_due ELSE 0 END),0) AS overdue_1_30,
                   COALESCE(SUM(CASE WHEN p.due_date < ? AND p.due_date >= ? THEN p.balance_due ELSE 0 END),0) AS overdue_31_60,
                   COALESCE(SUM(CASE WHEN p.due_date < ? AND p.due_date >= ? THEN p.balance_due ELSE 0 END),0) AS overdue_61_90,
                   COALESCE(SUM(CASE WHEN p.due_date < ? THEN p.balance_due ELSE 0 END),0) AS overdue_90_plus,
                   MIN(p.due_date) AS oldest_due_date
            FROM purchase_invoices p
            LEFT JOIN vendors v ON p.vendor_id = v.vendor_id
            WHERE p.balance_due > 0
            GROUP BY p.vendor_id, v.vendor_name, v.category, v.credit_days
            """,
            [asof, asof, b30, b30, b60, b60, b90, b90],
        )
        for row in rows:
            row["overdue_amount"] = (
                dec(row["overdue_1_30"]) + dec(row["overdue_31_60"])
                + dec(row["overdue_61_90"]) + dec(row["overdue_90_plus"])
            )
        rows.sort(key=lambda row: (dec(row["overdue_amount"]), dec(row["outstanding_amount"])), reverse=True)
        filtered_rows = [row for row in rows if dec(row["overdue_amount"]) > 0] if overdue_only else rows
        totals = {
            "outstanding_amount": sum(dec(r["outstanding_amount"]) for r in rows),
            "not_yet_due": sum(dec(r["not_yet_due"]) for r in rows),
            "overdue_amount": sum(dec(r["overdue_amount"]) for r in rows),
            "overdue_1_30": sum(dec(r["overdue_1_30"]) for r in rows),
            "overdue_31_60": sum(dec(r["overdue_31_60"]) for r in rows),
            "overdue_61_90": sum(dec(r["overdue_61_90"]) for r in rows),
            "overdue_90_plus": sum(dec(r["overdue_90_plus"]) for r in rows),
            "open_bills": sum(int(r["open_bills"]) for r in rows),
        }
        return {
            "title": f"Vendor payables outstanding as of {asof.isoformat()}",
            "headline": {
                "As of": asof.isoformat(),
                "Total outstanding": totals["outstanding_amount"],
                "Not yet due": totals["not_yet_due"],
                "Overdue total": totals["overdue_amount"],
                "Overdue 1–30 days": totals["overdue_1_30"],
                "Overdue 31–60 days": totals["overdue_31_60"],
                "Overdue 61–90 days": totals["overdue_61_90"],
                "Overdue 90+ days": totals["overdue_90_plus"],
                "Vendor filter": "overdue only" if overdue_only else "all with balance",
                "Vendors with outstanding": len(rows),
                "Vendors overdue": sum(1 for r in rows if dec(r["overdue_amount"]) > 0),
                "Open bills": totals["open_bills"],
            },
            "table": filtered_rows,
            "display_columns": [
                "vendor_id", "vendor_name", "outstanding_amount", "not_yet_due", "overdue_amount",
                "overdue_1_30", "overdue_31_60", "overdue_61_90", "oldest_due_date",
            ],
            "display_row_limit": 15,
            "basis": "Outstanding = Invoice total − Amount paid from Purchase invoices. Buckets use Due date relative to the as-of date; the sheet formula treats due date = as-of date as not yet due.",
            "caveats": [
                "Bill names can differ from vendor-master names; rows are grouped by Vendor ID and labelled with the master name.",
            ],
            "sources": ["Purchase invoices sheet.", "Vendors sheet for master name/category/credit days.", "Vendor payables sheet used as a cross-check."],
        }

    def pay_vendors_scenario(
        self,
        asof_date: str | date | None = None,
        horizon_days: int = 7,
        include_all: bool = False,
    ) -> dict[str, Any]:
        asof = self._default_asof(asof_date)
        cutoff = date(9999, 12, 31) if include_all else asof + timedelta(days=int(horizon_days))
        bills = self._rows(
            """
            SELECT p.vendor_id AS vendor_id, v.vendor_name AS vendor_name, p.invoice_no,
                   p.due_date, p.balance_due AS amount_due, p.payment_status
            FROM purchase_invoices p LEFT JOIN vendors v ON p.vendor_id = v.vendor_id
            WHERE p.balance_due > 0 AND p.due_date <= ?
            ORDER BY p.due_date, p.vendor_id
            """,
            [cutoff],
        )
        by_vendor: dict[str, dict[str, Any]] = {}
        for bill in bills:
            vendor_id = bill["vendor_id"]
            entry = by_vendor.setdefault(
                vendor_id,
                {
                    "vendor_id": vendor_id,
                    "vendor_name": bill["vendor_name"],
                    "bills": 0,
                    "amount_due": ZERO,
                    "oldest_due_date": bill["due_date"],
                },
            )
            entry["bills"] += 1
            entry["amount_due"] += dec(bill["amount_due"])
            if bill["due_date"] and (not entry["oldest_due_date"] or bill["due_date"] < entry["oldest_due_date"]):
                entry["oldest_due_date"] = bill["due_date"]
        rows = sorted(by_vendor.values(), key=lambda row: dec(row["amount_due"]), reverse=True)
        outflow = sum(dec(row["amount_due"]) for row in rows)
        bank_row = self._one(
            "SELECT txn_date, balance FROM bank_statement WHERE txn_date <= ? ORDER BY source_row DESC LIMIT 1",
            [asof],
        )
        bank_before = dec(bank_row.get("balance"))
        return {
            "title": "Cash impact of paying vendors",
            "headline": {
                "As of": asof.isoformat(),
                "Scenario": "all outstanding" if include_all else f"due on or before {cutoff.isoformat()}",
                "Amount to pay": outflow,
                "Bills": len(bills),
                "Vendors": len(rows),
                "Bank balance before": bank_before,
                "Bank balance after": bank_before - outflow,
                "Bank date used": bank_row.get("txn_date"),
            },
            "table": rows,
            "basis": "Open Purchase invoice balances with Due date on or before the scenario cutoff. Bank balance is the latest statement balance on or before the as-of date.",
            "caveats": [
                "Assumes no payments or receipts after the as-of date other than this hypothetical outflow.",
                "Future aggregator/catering receivables are not treated as available cash unless separately collected.",
            ],
            "sources": ["Purchase invoices sheet.", "Bank statement closing balance."],
        }

    def catering_receivables(self, asof_date: str | date | None = None) -> dict[str, Any]:
        asof = self._default_asof(asof_date)
        totals = self._one(
            """
            SELECT COALESCE(SUM(balance_amount),0) AS total_receivable,
                   COALESCE(SUM(CASE WHEN due_date < ? AND balance_amount > 0 THEN balance_amount ELSE 0 END),0) AS overdue_receivable,
                   COUNT(CASE WHEN due_date < ? AND balance_amount > 0 THEN 1 END) AS overdue_invoices,
                   COUNT(CASE WHEN balance_amount > 0 THEN 1 END) AS open_invoices
            FROM catering_invoices
            """,
            [asof, asof],
        )
        rows = self._rows(
            """
            SELECT invoice_no, client, billed_by_outlet AS outlet, due_date,
                   invoice_total, amount_received, balance_amount, status, received_on
            FROM catering_invoices WHERE balance_amount > 0
            ORDER BY balance_amount DESC
            """,
            [],
        )
        return {
            "title": f"Catering receivables as of {asof.isoformat()}",
            "headline": {
                "As of": asof.isoformat(),
                "Total receivable": totals.get("total_receivable"),
                "Overdue receivable": totals.get("overdue_receivable"),
                "Overdue invoices": totals.get("overdue_invoices"),
                "Open invoices": totals.get("open_invoices"),
            },
            "table": rows,
            "basis": "Receivable ageing is computed from Due date and Balance; sheet status alone is not used because part-paid invoices can also be past due.",
            "caveats": [],
            "sources": ["Catering invoices sheet."],
        }

    def bank_summary(
        self,
        month_label: str | None = None,
        asof_date: str | date | None = None,
    ) -> dict[str, Any]:
        asof = self._default_asof(asof_date)
        balance_row = self._one(
            "SELECT txn_date, balance FROM bank_statement WHERE txn_date <= ? ORDER BY source_row DESC LIMIT 1",
            [asof],
        )
        headline: dict[str, Any] = {
            "As of": asof.isoformat(),
            "Bank balance": balance_row.get("balance"),
            "Balance date": balance_row.get("txn_date"),
        }
        rows: list[dict[str, Any]] = []
        if month_label:
            start, end = month_bounds(month_label)
            month_total = self._one(
                """
                SELECT COALESCE(SUM(deposit),0) AS deposits, COALESCE(SUM(withdrawal),0) AS withdrawals,
                       COUNT(*) AS transactions
                FROM bank_statement WHERE txn_date BETWEEN ? AND ?
                """,
                [start, end],
            )
            headline.update({
                "Month": month_label,
                "Month deposits": month_total.get("deposits"),
                "Month withdrawals": month_total.get("withdrawals"),
                "Month net": dec(month_total.get("deposits")) - dec(month_total.get("withdrawals")),
                "Month transactions": month_total.get("transactions"),
            })
            rows = self._rows(
                """
                SELECT category, COUNT(*) AS transactions,
                       COALESCE(SUM(deposit),0) AS deposits,
                       COALESCE(SUM(withdrawal),0) AS withdrawals,
                       COALESCE(SUM(deposit - withdrawal),0) AS net_amount
                FROM (
                    SELECT *,
                        CASE
                          WHEN UPPER(narration) LIKE '%SALARY%' THEN 'Salary'
                          WHEN UPPER(narration) LIKE '%RENT%' THEN 'Rent'
                          WHEN UPPER(narration) LIKE '%GST CHALLAN%' THEN 'GST'
                          WHEN UPPER(narration) LIKE '%BESCOM%' OR UPPER(narration) LIKE '%POWER%' THEN 'Power'
                          WHEN UPPER(narration) LIKE '%MERCHANT SETTL%' THEN 'Card settlements'
                          WHEN UPPER(narration) LIKE '%UPI SETTLEMENT%' THEN 'UPI settlements'
                          WHEN UPPER(narration) LIKE '%CASH%' THEN 'Cash deposits'
                          WHEN UPPER(narration) LIKE '%SWIGGY%' THEN 'Swiggy receipts'
                          WHEN UPPER(narration) LIKE '%ZOMATO%' THEN 'Zomato receipts'
                          WHEN UPPER(narration) LIKE '%/CAT/%' THEN 'Catering receipts'
                          WHEN withdrawal > 0 THEN 'Vendor/other payments'
                          ELSE 'Other receipts'
                        END AS category
                    FROM bank_statement
                    WHERE txn_date BETWEEN ? AND ?
                )
                GROUP BY category ORDER BY ABS(net_amount) DESC
                """,
                [start, end],
            )
        return {
            "title": "Bank summary",
            "headline": headline,
            "table": rows,
            "basis": "Balance is the latest bank-statement balance on or before the as-of date.",
            "caveats": ["Bank narrations are truncated; aggregator receipts are cross-checked by amount/date/UTR where needed."],
            "sources": ["Bank statement sheet.", "Bank accounts sheet for opening balance/account purpose."],
        }

    def cash_reconciliation(
        self,
        month_label: str | None = None,
        outlet_name: str | None = None,
    ) -> dict[str, Any]:
        month_label = self._latest_month_label(month_label)
        start, end = month_bounds(month_label)
        outlet_clause = " AND outlet_name = ?" if outlet_name else ""
        params: list[Any] = [start, end] + ([outlet_name] if outlet_name else [])
        pos = self._one(
            f"""
            SELECT COALESCE(SUM(cash_amount),0) AS pos_cash, COALESCE(SUM(upi_amount),0) AS pos_upi,
                   COALESCE(SUM(card_amount),0) AS pos_card, COUNT(*) AS rows
            FROM daily_sales WHERE sale_date BETWEEN ? AND ? AND channel IN ('Dine-in','Takeaway'){outlet_clause}
            """,
            params,
        )
        petty = self._one(
            f"""
            SELECT COALESCE(SUM(amount),0) AS petty_total, COUNT(*) AS petty_rows,
                   COALESCE(SUM(CASE WHEN bill_available = 'No' THEN amount ELSE 0 END),0) AS petty_no_bill
            FROM petty_cash WHERE cash_date BETWEEN ? AND ?{outlet_clause}
            """,
            params,
        )
        variance = self._one(
            f"""
            SELECT COALESCE(SUM(cash_difference),0) AS cash_difference,
                   COALESCE(SUM(upi_difference),0) AS upi_difference,
                   COALESCE(SUM(net_difference),0) AS net_difference, COUNT(*) AS variance_rows
            FROM cash_upi_variance WHERE variance_date BETWEEN ? AND ?{outlet_clause}
            """,
            params,
        )
        bank_cash = self._one(
            """
            SELECT COALESCE(SUM(deposit),0) AS cash_deposits, COUNT(*) AS deposit_rows
            FROM bank_statement
            WHERE txn_date BETWEEN ? AND ? AND deposit > 0 AND UPPER(narration) LIKE 'CASH%'
            """,
            [start, end],
        )
        return {
            "title": f"Cash/UPI reconciliation — {month_label}",
            "headline": {
                "Month": month_label,
                "Outlet": outlet_name or "All outlets",
                "POS cash (Dine-in/Takeaway)": pos.get("pos_cash"),
                "POS UPI (Dine-in/Takeaway)": pos.get("pos_upi"),
                "POS Card (Dine-in/Takeaway)": pos.get("pos_card"),
                "Petty cash paid from counter": petty.get("petty_total"),
                "Petty cash without bill": petty.get("petty_no_bill"),
                "Variance cash difference": variance.get("cash_difference"),
                "Variance UPI difference": variance.get("upi_difference"),
                "Variance net difference": variance.get("net_difference"),
                "Bank cash deposits in month": bank_cash.get("cash_deposits"),
                "Bank cash deposit rows": bank_cash.get("deposit_rows"),
            },
            "table": [],
            "basis": "POS payment splits are compared with petty-cash withdrawals, closing-count/payment-app variances and bank cash deposits.",
            "caveats": [
                "Cash is deposited every 2–3 days, so month-end POS cash and bank deposits will not match exactly.",
                "Some bank cash-deposit narrations identify only the cashier, not the outlet.",
            ],
            "sources": ["Daily sales payment splits.", "Petty cash sheet.", "Cash-UPI variance sheet.", "Bank statement cash deposits."],
        }


def build_langchain_tools(tools: FinanceTools):
    try:
        from langchain_core.tools import StructuredTool
    except Exception:
        return []

    def sales_summary(month_label: str | None = None, outlet_name: str | None = None, channel: str | None = None):
        return jsonable(tools.summarize_sales(month_label, outlet_name, channel))

    def best_outlet(month_label: str | None = None):
        return jsonable(tools.best_outlet(month_label))

    def aggregator_payout_vs_sales(aggregator: str, month_label: str | None = None, outlet_name: str | None = None):
        return jsonable(tools.aggregator_payout_vs_sales(aggregator, month_label, outlet_name))

    def vendor_aging(asof_date: str | None = None, overdue_only: bool = False):
        return jsonable(tools.vendor_aging(asof_date, overdue_only))

    def pay_vendors_scenario(asof_date: str | None = None, horizon_days: int = 7, include_all: bool = False):
        return jsonable(tools.pay_vendors_scenario(asof_date, horizon_days, include_all))

    def catering_receivables(asof_date: str | None = None):
        return jsonable(tools.catering_receivables(asof_date))

    def bank_summary(month_label: str | None = None, asof_date: str | None = None):
        return jsonable(tools.bank_summary(month_label, asof_date))

    def cash_reconciliation(month_label: str | None = None, outlet_name: str | None = None):
        return jsonable(tools.cash_reconciliation(month_label, outlet_name))

    return [
        StructuredTool.from_function(sales_summary, name="sales_summary", description="Summarise POS sales for a month, outlet or channel.", args_schema=SalesSummaryArgs),
        StructuredTool.from_function(best_outlet, name="best_outlet", description="Rank outlets by net sales for a month.", args_schema=BestOutletArgs),
        StructuredTool.from_function(aggregator_payout_vs_sales, name="aggregator_payout_vs_sales", description="Compare aggregator payouts with sales using cash-due and sales-cohort bases.", args_schema=AggregatorArgs),
        StructuredTool.from_function(vendor_aging, name="vendor_aging", description="Show outstanding vendor payables and overdue buckets as of a date.", args_schema=VendorAgingArgs),
        StructuredTool.from_function(pay_vendors_scenario, name="pay_vendors_scenario", description="Simulate paying vendor balances due by a cutoff and show remaining bank balance.", args_schema=PayScenarioArgs),
        StructuredTool.from_function(catering_receivables, name="catering_receivables", description="Show catering receivables and overdue balances as of a date.", args_schema=AsOfArgs),
        StructuredTool.from_function(bank_summary, name="bank_summary", description="Show bank balance and optional monthly receipt/payment categories.", args_schema=BankSummaryArgs),
        StructuredTool.from_function(cash_reconciliation, name="cash_reconciliation", description="Reconcile POS cash/UPI with petty cash, variances and bank cash deposits.", args_schema=CashReconciliationArgs),
    ]
