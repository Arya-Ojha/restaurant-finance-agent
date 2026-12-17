"""Curated DuckDB views for the restaurant finance agent.

Each view encodes a metric definition that is easy to get wrong in ad-hoc SQL
(payout-date month vs sales-cohort month, vendor ageing boundaries, etc.).
The LLM queries these views with a single guarded read-only SQL tool.
"""
from __future__ import annotations

from typing import Any

# Views from the previous multi-tool design that should be dropped on re-ingest.
DROP_VIEWS = [
    "aggregator_outlet_monthly",
    "aggregator_monthly_summary",
    "aggregator_sales_cohort_monthly",
    "aggregator_cash_due_monthly",
    "aggregator_shortfall_settlements",
    "bank_aggregator_deposits_monthly",
    "sales_monthly_outlet",
    "sales_monthly_outlet_channel",
    "aggregator_settlements_enriched",
    "vendor_open_invoices",
    "vendor_ageing_by_vendor",
    "vendor_payable_totals",
    "vendor_cash_scenarios",
    "vendor_pay_all_scenario",
    "catering_open_invoices",
    "catering_receivable_totals",
    "bank_daily_closing",
    "bank_latest_balance",
    "bank_monthly_summary",
    "bank_monthly_categories",
    "cash_reconciliation_monthly",
    "bank_cash_deposits_monthly",
]

VIEW_SQL: dict[str, str] = {
    "sales_monthly_outlet_channel": """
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
    """,
    "sales_monthly_outlet": """
        SELECT sale_month, month_label, outlet_name,
               SUM(orders) AS orders, SUM(gross_sales) AS gross_sales,
               SUM(discounts) AS discounts, SUM(loyalty_redeemed) AS loyalty_redeemed,
               SUM(net_sales) AS net_sales, SUM(gst_sales) AS gst_sales,
               SUM(total_billed) AS total_billed, SUM(cash_amount) AS cash_amount,
               SUM(upi_amount) AS upi_amount, SUM(card_amount) AS card_amount,
               SUM(commission) AS commission, SUM(gst_on_commission) AS gst_on_commission,
               SUM(penalties) AS penalties,
               SUM(net_sales) / NULLIF(SUM(SUM(net_sales)) OVER (PARTITION BY month_label), 0) * 100
                   AS share_of_month_net_sales_pct
        FROM sales_monthly_outlet_channel
        GROUP BY sale_month, month_label, outlet_name
    """,
    "aggregator_settlements_enriched": """
        SELECT a.*, o.outlet_code, o.upi_mid, o.card_mid, o.manager AS outlet_manager
        FROM aggregator_payouts a
        LEFT JOIN outlets o
          ON (a.aggregator = 'Swiggy' AND a.restaurant_id = o.swiggy_restaurant_id)
          OR (a.aggregator = 'Zomato' AND a.restaurant_id = o.zomato_restaurant_id)
    """,
    "aggregator_cash_due_monthly": """
        SELECT aggregator,
               date_trunc('month', payout_date) AS payout_month,
               strftime(payout_date, '%b-%Y') AS month_label,
               outlet_name AS outlet,
               COUNT(*) AS settlements,
               SUM(payout_expected) AS expected_due,
               SUM(amount_received) AS received,
               SUM(payout_expected - amount_received) AS shortfall,
               SUM(CASE WHEN amount_received < payout_expected THEN 1 ELSE 0 END) AS shortfall_settlements
        FROM aggregator_payouts
        WHERE payout_date IS NOT NULL
        GROUP BY aggregator, payout_month, month_label, outlet
    """,
    "aggregator_shortfall_settlements": """
        SELECT settlement_id, aggregator, outlet_name AS outlet, period_from, period_to, payout_date,
               strftime(payout_date, '%b-%Y') AS month_label,
               net_order_value, payout_expected, amount_received,
               payout_expected - amount_received AS shortfall, status, remarks
        FROM aggregator_payouts
        WHERE amount_received < payout_expected
    """,
    "bank_aggregator_deposits_monthly": """
        SELECT CASE WHEN UPPER(narration) LIKE '%ZOMATO%' THEN 'Zomato' ELSE 'Swiggy' END AS aggregator,
               date_trunc('month', txn_date) AS payout_month,
               strftime(txn_date, '%b-%Y') AS month_label,
               SUM(deposit) AS bank_deposits,
               COUNT(*) AS deposit_rows
        FROM bank_statement
        WHERE deposit > 0
          AND (UPPER(narration) LIKE '%ZOMATO%' OR UPPER(narration) LIKE '%SWIGGY%')
        GROUP BY aggregator, payout_month, month_label
    """,
    "aggregator_sales_cohort_monthly": """
        WITH settlement_days AS (
            SELECT e.settlement_id, e.aggregator, e.outlet_name AS outlet, d.sale_date, d.net_sales
            FROM aggregator_settlements_enriched e
            JOIN daily_sales d
              ON d.outlet_name = e.outlet_name
             AND d.channel = e.aggregator
             AND d.sale_date BETWEEN e.period_from AND e.period_to
        ),
        period_totals AS (
            SELECT settlement_id, SUM(net_sales) AS period_net_sales
            FROM settlement_days
            GROUP BY settlement_id
        ),
        monthly AS (
            SELECT settlement_id, date_trunc('month', sale_date) AS sale_month,
                   SUM(net_sales) AS month_net_sales
            FROM settlement_days
            GROUP BY settlement_id, sale_month
        ),
        settlement_meta AS (
            SELECT settlement_id, aggregator, outlet_name AS outlet, net_order_value, commission,
                   gst_on_commission, penalties, ads_promotions, tds, payout_expected, amount_received
            FROM aggregator_settlements_enriched
        ),
        shares AS (
            SELECT sm.*, m.sale_month,
                   m.month_net_sales / NULLIF(pt.period_net_sales, 0) AS share
            FROM monthly m
            JOIN period_totals pt ON pt.settlement_id = m.settlement_id
            JOIN settlement_meta sm ON sm.settlement_id = m.settlement_id
        )
        SELECT aggregator, sale_month, strftime(sale_month, '%b-%Y') AS month_label, outlet,
               COUNT(DISTINCT settlement_id) AS overlapping_settlements,
               SUM(share * net_order_value) AS allocated_net_order_value,
               SUM(share * commission) AS allocated_commission,
               SUM(share * gst_on_commission) AS allocated_gst_on_commission,
               SUM(share * penalties) AS allocated_penalties,
               SUM(share * ads_promotions) AS allocated_ads,
               SUM(share * tds) AS allocated_tds,
               SUM(share * payout_expected) AS expected_allocated,
               SUM(share * amount_received) AS received_allocated,
               SUM(share * (payout_expected - amount_received)) AS shortfall_allocated
        FROM shares
        GROUP BY aggregator, sale_month, month_label, outlet
    """,
    "aggregator_outlet_monthly": """
        WITH keys AS (
            SELECT DISTINCT channel AS aggregator, month_label, outlet_name AS outlet
            FROM sales_monthly_outlet_channel
            WHERE channel IN ('Zomato', 'Swiggy')
            UNION
            SELECT DISTINCT aggregator, month_label, outlet FROM aggregator_cash_due_monthly
            UNION
            SELECT DISTINCT aggregator, month_label, outlet FROM aggregator_sales_cohort_monthly
        ),
        sales AS (
            SELECT channel AS aggregator, month_label, outlet_name AS outlet,
                   orders AS sales_orders, gross_sales, discounts, loyalty_redeemed,
                   net_sales AS sales_net, gst_sales AS sales_gst, total_billed AS sales_total_billed,
                   commission AS daily_commission, gst_on_commission AS daily_gst_on_commission,
                   penalties AS daily_penalties
            FROM sales_monthly_outlet_channel
            WHERE channel IN ('Zomato', 'Swiggy')
        )
        SELECT k.aggregator, k.month_label, k.outlet,
               COALESCE(s.sales_orders, 0) AS sales_orders,
               COALESCE(s.gross_sales, 0) AS gross_sales,
               COALESCE(s.discounts, 0) AS discounts,
               COALESCE(s.loyalty_redeemed, 0) AS loyalty_redeemed,
               COALESCE(s.sales_net, 0) AS sales_net,
               COALESCE(s.sales_gst, 0) AS sales_gst,
               COALESCE(s.sales_total_billed, 0) AS sales_total_billed,
               COALESCE(s.daily_commission, 0) AS daily_commission,
               COALESCE(s.daily_gst_on_commission, 0) AS daily_gst_on_commission,
               COALESCE(s.daily_penalties, 0) AS daily_penalties,
               COALESCE(c.overlapping_settlements, 0) AS overlapping_settlements,
               COALESCE(c.allocated_ads, 0) AS allocated_ads,
               COALESCE(c.allocated_tds, 0) AS allocated_tds,
               COALESCE(c.expected_allocated, 0) AS expected_allocated,
               COALESCE(c.received_allocated, 0) AS received_allocated,
               COALESCE(c.shortfall_allocated, 0) AS shortfall_allocated,
               COALESCE(cd.settlements, 0) AS cash_settlements,
               COALESCE(cd.expected_due, 0) AS cash_expected_due,
               COALESCE(cd.received, 0) AS cash_received,
               COALESCE(cd.shortfall, 0) AS cash_shortfall
        FROM keys k
        LEFT JOIN sales s
          ON s.aggregator = k.aggregator AND s.month_label = k.month_label AND s.outlet = k.outlet
        LEFT JOIN aggregator_sales_cohort_monthly c
          ON c.aggregator = k.aggregator AND c.month_label = k.month_label AND c.outlet = k.outlet
        LEFT JOIN aggregator_cash_due_monthly cd
          ON cd.aggregator = k.aggregator AND cd.month_label = k.month_label AND cd.outlet = k.outlet
    """,
    "aggregator_monthly_summary": """
        WITH outlet AS (
            SELECT aggregator, month_label,
                   SUM(sales_net) AS sales_net, SUM(sales_total_billed) AS sales_total_billed,
                   SUM(daily_commission) AS daily_commission,
                   SUM(daily_gst_on_commission) AS daily_gst_on_commission,
                   SUM(daily_penalties) AS daily_penalties,
                   SUM(allocated_ads) AS allocated_ads, SUM(allocated_tds) AS allocated_tds,
                   SUM(expected_allocated) AS expected_allocated,
                   SUM(received_allocated) AS received_allocated,
                   SUM(shortfall_allocated) AS shortfall_allocated,
                   SUM(cash_settlements) AS cash_settlements,
                   SUM(cash_expected_due) AS cash_expected_due,
                   SUM(cash_received) AS cash_received,
                   SUM(cash_shortfall) AS cash_shortfall
            FROM aggregator_outlet_monthly
            GROUP BY aggregator, month_label
        )
        SELECT o.aggregator, o.month_label, o.sales_net, o.sales_total_billed,
               o.daily_commission, o.daily_gst_on_commission, o.daily_penalties,
               o.allocated_ads, o.allocated_tds,
               o.expected_allocated, o.received_allocated, o.shortfall_allocated,
               o.cash_settlements, o.cash_expected_due, o.cash_received, o.cash_shortfall,
               COALESCE(b.bank_deposits, 0) AS bank_deposits
        FROM outlet o
        LEFT JOIN bank_aggregator_deposits_monthly b
          ON b.aggregator = o.aggregator AND b.month_label = o.month_label
    """,
    "vendor_open_invoices": """
        WITH a AS (SELECT MAX(txn_date) AS asof_date FROM bank_statement)
        SELECT p.source_row, p.invoice_no, p.invoice_date, p.vendor_id,
               COALESCE(v.vendor_name, p.vendor_name_bill) AS vendor_name,
               p.vendor_name_bill, p.category, p.description,
               p.invoice_total, p.amount_paid, p.balance_due, p.due_date,
               p.payment_status, p.payment_ref, a.asof_date,
               (p.due_date < a.asof_date) AS is_overdue,
               CASE WHEN p.due_date < a.asof_date THEN a.asof_date - p.due_date ELSE 0 END AS days_past_due
        FROM purchase_invoices p
        CROSS JOIN a
        LEFT JOIN vendors v ON p.vendor_id = v.vendor_id
        WHERE p.balance_due > 0
    """,
    "vendor_ageing_by_vendor": """
        WITH a AS (SELECT MAX(txn_date) AS asof_date FROM bank_statement)
        SELECT p.vendor_id,
               COALESCE(v.vendor_name, MAX(p.vendor_name_bill)) AS vendor_name,
               v.category, v.credit_days, a.asof_date,
               COUNT(*) AS open_bills,
               SUM(p.invoice_total) AS invoiced_amount,
               SUM(p.amount_paid) AS paid_amount,
               SUM(p.balance_due) AS outstanding_amount,
               SUM(CASE WHEN p.due_date >= a.asof_date THEN p.balance_due ELSE 0 END) AS not_yet_due,
               SUM(CASE WHEN p.due_date < a.asof_date AND p.due_date >= a.asof_date - 30
                        THEN p.balance_due ELSE 0 END) AS overdue_1_30,
               SUM(CASE WHEN p.due_date < a.asof_date - 30 AND p.due_date >= a.asof_date - 60
                        THEN p.balance_due ELSE 0 END) AS overdue_31_60,
               SUM(CASE WHEN p.due_date < a.asof_date - 60 AND p.due_date >= a.asof_date - 90
                        THEN p.balance_due ELSE 0 END) AS overdue_61_90,
               SUM(CASE WHEN p.due_date < a.asof_date - 90 THEN p.balance_due ELSE 0 END)
                   AS overdue_90_plus,
               SUM(CASE WHEN p.due_date < a.asof_date THEN p.balance_due ELSE 0 END) AS overdue_amount,
               MIN(p.due_date) AS oldest_due_date,
               MIN(CASE WHEN p.due_date < a.asof_date THEN p.due_date END) AS oldest_overdue_due_date
        FROM purchase_invoices p
        CROSS JOIN a
        LEFT JOIN vendors v ON p.vendor_id = v.vendor_id
        WHERE p.balance_due > 0
        GROUP BY p.vendor_id, v.vendor_name, v.category, v.credit_days, a.asof_date
    """,
    "vendor_payable_totals": """
        SELECT asof_date,
               SUM(outstanding_amount) AS total_outstanding,
               SUM(not_yet_due) AS not_yet_due,
               SUM(overdue_amount) AS overdue_total,
               SUM(overdue_1_30) AS overdue_1_30,
               SUM(overdue_31_60) AS overdue_31_60,
               SUM(overdue_61_90) AS overdue_61_90,
               SUM(overdue_90_plus) AS overdue_90_plus,
               COUNT(*) AS vendors_with_outstanding,
               SUM(CASE WHEN overdue_amount > 0 THEN 1 ELSE 0 END) AS vendors_overdue,
               SUM(open_bills) AS open_bills
        FROM vendor_ageing_by_vendor
        GROUP BY asof_date
    """,
    "vendor_cash_scenarios": """
        WITH a AS (SELECT MAX(txn_date) AS asof_date FROM bank_statement),
        b AS (SELECT balance AS bank_balance FROM bank_statement ORDER BY source_row DESC LIMIT 1),
        horizons AS (SELECT * FROM (VALUES (0), (7), (14), (30)) AS h(horizon_days)),
        bills AS (
            SELECT h.horizon_days, p.vendor_id, p.balance_due
            FROM horizons h
            CROSS JOIN a
            JOIN purchase_invoices p
              ON p.balance_due > 0
             AND p.due_date <= a.asof_date + h.horizon_days
        )
        SELECT hl.horizon_days,
               'due on or before as-of date + ' || hl.horizon_days || ' days' AS scenario,
               a.asof_date,
               a.asof_date + hl.horizon_days AS cutoff_date,
               COUNT(bl.vendor_id) AS bills,
               COUNT(DISTINCT bl.vendor_id) AS vendors,
               COALESCE(SUM(bl.balance_due), 0) AS amount_to_pay,
               b.bank_balance AS bank_balance_before,
               b.bank_balance - COALESCE(SUM(bl.balance_due), 0) AS bank_balance_after
        FROM horizons hl
        CROSS JOIN a
        CROSS JOIN b
        LEFT JOIN bills bl ON bl.horizon_days = hl.horizon_days
        GROUP BY hl.horizon_days, a.asof_date, b.bank_balance
    """,
    "vendor_pay_all_scenario": """
        WITH t AS (
            SELECT SUM(balance_due) AS amount_to_pay, COUNT(*) AS bills,
                   COUNT(DISTINCT vendor_id) AS vendors
            FROM purchase_invoices
            WHERE balance_due > 0
        ),
        b AS (
            SELECT txn_date AS balance_date, balance AS bank_balance_before
            FROM bank_statement ORDER BY source_row DESC LIMIT 1
        )
        SELECT b.balance_date, t.bills, t.vendors, t.amount_to_pay, b.bank_balance_before,
               b.bank_balance_before - t.amount_to_pay AS bank_balance_after
        FROM t CROSS JOIN b
    """,
    "catering_open_invoices": """
        WITH a AS (SELECT MAX(txn_date) AS asof_date FROM bank_statement)
        SELECT i.source_row, i.invoice_no, i.client, i.billed_by_outlet AS outlet,
               i.invoice_date, i.event_date, i.invoice_total, i.amount_received,
               i.balance_amount, i.due_date, i.status, i.received_on, a.asof_date,
               (i.due_date < a.asof_date) AS is_overdue,
               CASE WHEN i.due_date < a.asof_date THEN a.asof_date - i.due_date ELSE 0 END AS days_past_due
        FROM catering_invoices i
        CROSS JOIN a
        WHERE i.balance_amount > 0
    """,
    "catering_receivable_totals": """
        SELECT asof_date,
               SUM(balance_amount) AS total_receivable,
               SUM(CASE WHEN is_overdue THEN balance_amount ELSE 0 END) AS overdue_receivable,
               COUNT(CASE WHEN is_overdue THEN 1 END) AS overdue_invoices,
               COUNT(*) AS open_invoices
        FROM catering_open_invoices
        GROUP BY asof_date
    """,
    "bank_daily_closing": """
        SELECT txn_date, arg_max(balance, source_row) AS closing_balance,
               SUM(deposit) AS deposits, SUM(withdrawal) AS withdrawals
        FROM bank_statement
        GROUP BY txn_date
    """,
    "bank_latest_balance": """
        SELECT txn_date AS balance_date, balance, deposit, withdrawal, narration, ref_no
        FROM bank_statement
        ORDER BY source_row DESC
        LIMIT 1
    """,
    "bank_monthly_summary": """
        SELECT date_trunc('month', txn_date) AS txn_month,
               strftime(txn_date, '%b-%Y') AS month_label,
               COUNT(*) AS transactions,
               SUM(deposit) AS deposits,
               SUM(withdrawal) AS withdrawals,
               SUM(deposit - withdrawal) AS net_amount
        FROM bank_statement
        GROUP BY txn_month, month_label
    """,
    "bank_monthly_categories": """
        SELECT date_trunc('month', txn_date) AS txn_month,
               strftime(txn_date, '%b-%Y') AS month_label,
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
               END AS category,
               COUNT(*) AS transactions,
               SUM(deposit) AS deposits,
               SUM(withdrawal) AS withdrawals,
               SUM(deposit - withdrawal) AS net_amount
        FROM bank_statement
        GROUP BY txn_month, month_label, category
    """,
    "cash_reconciliation_monthly": """
        WITH pos AS (
            SELECT month_label, outlet_name,
                   SUM(cash_amount) AS pos_cash, SUM(upi_amount) AS pos_upi,
                   SUM(card_amount) AS pos_card, COUNT(*) AS pos_rows
            FROM daily_sales
            WHERE channel IN ('Dine-in', 'Takeaway')
            GROUP BY month_label, outlet_name
        ),
        petty AS (
            SELECT strftime(cash_date, '%b-%Y') AS month_label, outlet_name,
                   SUM(amount) AS petty_total,
                   SUM(CASE WHEN bill_available = 'No' THEN amount ELSE 0 END) AS petty_no_bill,
                   COUNT(*) AS petty_rows
            FROM petty_cash
            GROUP BY month_label, outlet_name
        ),
        variance AS (
            SELECT strftime(variance_date, '%b-%Y') AS month_label, outlet_name,
                   SUM(cash_difference) AS variance_cash_difference,
                   SUM(upi_difference) AS variance_upi_difference,
                   SUM(net_difference) AS variance_net_difference,
                   COUNT(*) AS variance_rows
            FROM cash_upi_variance
            GROUP BY month_label, outlet_name
        ),
        keys AS (
            SELECT month_label, outlet_name FROM pos
            UNION
            SELECT month_label, outlet_name FROM petty
            UNION
            SELECT month_label, outlet_name FROM variance
        )
        SELECT k.month_label, k.outlet_name,
               COALESCE(p.pos_cash, 0) AS pos_cash, COALESCE(p.pos_upi, 0) AS pos_upi,
               COALESCE(p.pos_card, 0) AS pos_card, COALESCE(p.pos_rows, 0) AS pos_rows,
               COALESCE(pe.petty_total, 0) AS petty_total,
               COALESCE(pe.petty_no_bill, 0) AS petty_no_bill,
               COALESCE(pe.petty_rows, 0) AS petty_rows,
               COALESCE(v.variance_cash_difference, 0) AS variance_cash_difference,
               COALESCE(v.variance_upi_difference, 0) AS variance_upi_difference,
               COALESCE(v.variance_net_difference, 0) AS variance_net_difference,
               COALESCE(v.variance_rows, 0) AS variance_rows
        FROM keys k
        LEFT JOIN pos p ON p.month_label = k.month_label AND p.outlet_name = k.outlet_name
        LEFT JOIN petty pe ON pe.month_label = k.month_label AND pe.outlet_name = k.outlet_name
        LEFT JOIN variance v ON v.month_label = k.month_label AND v.outlet_name = k.outlet_name
    """,
    "bank_cash_deposits_monthly": """
        SELECT strftime(txn_date, '%b-%Y') AS month_label,
               SUM(deposit) AS cash_deposits, COUNT(*) AS deposit_rows
        FROM bank_statement
        WHERE deposit > 0 AND UPPER(narration) LIKE 'CASH%'
        GROUP BY month_label
    """,
}

VIEW_DESCRIPTIONS: dict[str, str] = {
    "sales_monthly_outlet_channel": "Monthly POS sales by outlet and channel (Dine-in, Takeaway, Zomato, Swiggy, Catering). net_sales = gross_sales - discounts - loyalty_redeemed; total_billed = net_sales + gst_sales.",
    "sales_monthly_outlet": "Monthly sales by outlet across all channels, with share_of_month_net_sales_pct. Use for best/top outlet rankings (default metric: net_sales).",
    "aggregator_settlements_enriched": "Aggregator payouts (settlement grain) enriched with outlet code and IDs.",
    "aggregator_cash_due_monthly": "Aggregator settlements grouped by PAYOUT-date month and outlet. Cash-due view: expected_due, received, shortfall = expected_due - received.",
    "aggregator_shortfall_settlements": "Individual settlements where amount_received < payout_expected (not fully paid). Includes status and remarks.",
    "bank_aggregator_deposits_monthly": "Bank deposits whose narration mentions Zomato/Swiggy, by month. Cross-check against aggregator cash received.",
    "aggregator_sales_cohort_monthly": "Aggregator settlements allocated to SALES-date months by outlet. Straddling weekly settlements are split by each day's share of Net sales in the settlement period. Compare with sales_monthly_outlet_channel; expected_allocated/received_allocated/shortfall_allocated are estimates by allocation.",
    "aggregator_outlet_monthly": "One row per aggregator, month_label and outlet combining sales, sales-cohort allocation and cash-due settlement figures. Best view for per-outlet payout-vs-sales gap questions.",
    "aggregator_monthly_summary": "One row per aggregator and month_label: totals for sales, sales-cohort allocated payout and cash-due payout, plus bank_deposits. Best view for headline payout-vs-sales questions.",
    "vendor_open_invoices": "Open purchase invoices (balance_due > 0) with vendor master name and ageing vs the latest bank date (asof_date, is_overdue, days_past_due).",
    "vendor_ageing_by_vendor": "Per-vendor outstanding payables as of the latest bank date with ageing buckets (not yet due, 1-30, 31-60, 61-90, 90+). A bill due exactly on asof_date is not yet due.",
    "vendor_payable_totals": "Totals of vendor payables: total_outstanding, not_yet_due, overdue_total and buckets, vendor/bill counts.",
    "vendor_cash_scenarios": "Precomputed cash impact of paying open vendor bills due on or before asof_date + horizon_days (horizons 0, 7, 14, 30): bills, vendors, amount_to_pay, bank_balance_before/after.",
    "vendor_pay_all_scenario": "Cash impact of paying ALL outstanding vendor bills: amount_to_pay, bills, vendors, bank balance before/after.",
    "catering_open_invoices": "Open catering invoices (balance_amount > 0) with due date, status, is_overdue (due_date < asof_date) and days_past_due. Overdue is based on due date and balance, not status text.",
    "catering_receivable_totals": "Catering receivables totals: total_receivable, overdue_receivable, overdue_invoices, open_invoices as of the latest bank date.",
    "bank_daily_closing": "Daily bank closing balance with that day's deposits and withdrawals.",
    "bank_latest_balance": "Latest single bank-statement row: balance_date and closing balance.",
    "bank_monthly_summary": "Monthly bank totals: transactions, deposits, withdrawals, net_amount.",
    "bank_monthly_categories": "Monthly bank inflows/outflows grouped by narration category (Salary, Rent, GST, Power, Card settlements, UPI settlements, Cash deposits, Swiggy/Zomato/Catering receipts, Vendor/other payments).",
    "cash_reconciliation_monthly": "Outlet-month cash/UPI reconciliation: POS cash/UPI/card (Dine-in/Takeaway), petty cash, cash-UPI count variances. Sum across outlets for the whole chain.",
    "bank_cash_deposits_monthly": "Monthly bank cash deposits (narration starts with CASH). Cash is deposited every 2-3 days, so this lags POS cash.",
}

TABLE_DESCRIPTIONS: dict[str, str] = {
    "outlets": "Outlet master: code, name, format, seats, aggregator/UPI/card IDs, manager, cashiers, POS.",
    "daily_sales": "Source Daily sales rows (one row per outlet/channel/day). Channels: Dine-in, Takeaway, Zomato, Swiggy, Catering. Includes payment splits, commission, GST on commission, penalties.",
    "catering_invoices": "Catering invoices: client, event, pax, amounts, credit days, due date, received, balance, status text.",
    "aggregator_payouts": "Source Aggregator payouts rows: settlement ID, aggregator, outlet_name, period_from/to, orders, net_order_value, commission, GST on commission, penalties, ads_promotions, tds, payout_expected, payout_date, amount_received, utr, computed_difference = amount_received - payout_expected, status, remarks.",
    "vendors": "Vendor master: vendor_id, vendor_name, category, credit_days, etc.",
    "purchase_invoices": "Purchase invoices: invoice_no, invoice_date, vendor_id, vendor_name_bill (may differ from master), invoice_total, due_date, amount_paid, balance_due, payment_status.",
    "vendor_payables_snapshot": "Excel Vendor payables sheet snapshot by vendor (cross-check; excludes the sheet Total row).",
    "petty_cash": "Petty cash paid from counter: date, outlet_name, item, amount, bill_available, cashier.",
    "cash_upi_variance": "Cash-UPI closing variance: date, outlet_name, cashier, POS vs counted/app values, cash/UPI/net differences, remarks.",
    "bank_accounts": "Bank account master with opening balances.",
    "bank_statement": "Bank statement rows: txn_date, value_date, narration, ref_no, withdrawal, deposit, balance, source_row. One account.",
    "summary_cells": "Excel Summary sheet cells (audit trail only).",
    "source_formulas": "Formula audit table: sheet, row, column, formula text, cached value (audit only).",
}


def drop_views(conn) -> None:
    for view in DROP_VIEWS:
        conn.execute(f"DROP VIEW IF EXISTS {view} CASCADE")


def create_views(conn) -> None:
    drop_views(conn)
    for name, select_sql in VIEW_SQL.items():
        conn.execute(f"CREATE OR REPLACE VIEW {name} AS {select_sql}")


def _columns(conn, relation: str) -> list[str]:
    rows = conn.execute(
        """
        SELECT column_name FROM information_schema.columns
        WHERE table_name = ? ORDER BY ordinal_position
        """,
        [relation],
    ).fetchall()
    return [row[0] for row in rows]


def describe_schema(conn) -> str:
    lines = ["CURATED VIEWS (prefer these; metric definitions are already encoded):"]
    for name, description in VIEW_DESCRIPTIONS.items():
        columns = ", ".join(_columns(conn, name))
        lines.append(f"- {name}({columns}): {description}")
    lines.append("")
    lines.append("RAW TABLES (source-row grain; use for questions not covered by the views):")
    for name, description in TABLE_DESCRIPTIONS.items():
        columns = ", ".join(_columns(conn, name))
        lines.append(f"- {name}({columns}): {description}")
    return "\n".join(lines)
