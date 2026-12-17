from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path

import pytest

from restaurant_agent.config import Settings, get_settings
from restaurant_agent.db import connect_duckdb
from restaurant_agent.exports import export_result
from restaurant_agent.graph import build_agent
from restaurant_agent.ingest import ingest_workbook, quality_checks
from restaurant_agent.tools import FinanceTools

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "Restaurant chain dummy data Sep-Nov 2026.xlsx"


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    tmp = tmp_path_factory.mktemp("restaurant-agent")
    return Settings(
        root=ROOT,
        data_path=WORKBOOK,
        duckdb_path=tmp / "restaurant.duckdb",
        checkpoint_path=tmp / "checkpoints.sqlite",
        export_dir=tmp / "exports",
    )


@pytest.fixture(scope="session")
def tools(settings) -> FinanceTools:
    ingest_workbook(settings)
    conn = connect_duckdb(settings.duckdb_path, read_only=True)
    yield FinanceTools(conn)
    conn.close()


@pytest.fixture(scope="session")
def agent(settings, tools):
    return build_agent(settings, tools, use_sqlite_checkpointer=False)


def test_ingestion_counts_and_quality(settings, tools):
    checks = quality_checks(tools.conn)
    assert checks["counts"]["daily_sales"] == 2946
    assert checks["counts"]["aggregator_payouts"] == 208
    assert checks["counts"]["purchase_invoices"] == 150
    assert checks["counts"]["vendor_payables_snapshot"] == 50
    assert checks["counts"]["bank_statement"] == 2087
    assert checks["daily_arithmetic_error_rows"] == 0
    assert checks["settlement_daily_tie_mismatches"] == 0
    assert checks["vendor_payables_snapshot_mismatch_vendors"] == 0
    assert checks["bank_balance_sequence_errors"] == 0


def test_best_outlet_november(tools):
    result = tools.best_outlet("Nov-2026")
    assert result["headline"]["Best outlet by net sales"] == "Koramangala"
    assert Decimal(str(result["headline"]["Net sales"])) == Decimal("2401319")


def test_zomato_october_cash_and_sales(tools):
    result = tools.aggregator_payout_vs_sales("Zomato", "Oct-2026")
    headline = result["headline"]
    assert Decimal(str(headline["Cash received in month"])) == Decimal("2300066.65")
    assert Decimal(str(headline["Cash expected due in month"])) == Decimal("2420192.77")
    assert Decimal(str(headline["Cash shortfall due in month"])) == Decimal("120126.12")
    assert Decimal(str(headline["Bank deposits same month"])) == Decimal("2300066.65")
    assert Decimal(str(headline["Sales net sales"])) == Decimal("2883611")

    by_outlet = {row["outlet"]: row for row in result["table"]}
    assert Decimal(str(by_outlet["Whitefield"]["cash_shortfall"])) == Decimal("64964.27")
    assert abs(float(by_outlet["Malleshwaram"]["sales_shortfall_allocated"]) - 33349.97) < 1.0


def test_vendor_aging_and_pay_scenario(tools):
    aging = tools.vendor_aging("2026-11-30")
    assert Decimal(str(aging["headline"]["Total outstanding"])) == Decimal("4211215.5")
    assert Decimal(str(aging["headline"]["Not yet due"])) == Decimal("2351132.8")
    assert Decimal(str(aging["headline"]["Overdue total"])) == Decimal("1860082.7")

    scenario = tools.pay_vendors_scenario("2026-11-30", horizon_days=7)
    assert Decimal(str(scenario["headline"]["Amount to pay"])) == Decimal("2852913.7")
    assert Decimal(str(scenario["headline"]["Bank balance after"])) == Decimal("16312118.25")


def test_agent_followup_and_export(agent, settings):
    chat_id = "pytest-followup"
    first = asyncio.run(agent.ask(chat_id, "Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?"))
    assert "Zomato" in first["answer"]
    assert first["intent"]["action"] == "aggregator_payout_vs_sales"

    second = asyncio.run(agent.ask(chat_id, "What about September?"))
    assert "Sep-2026" in second["answer"]

    third = asyncio.run(agent.ask(chat_id, "Send that as a PDF"))
    assert third["export_path"]
    assert Path(third["export_path"]).exists()
    assert third["export_path"].endswith(".pdf")


def test_exports(tmp_path, tools):
    result = tools.best_outlet("Nov-2026")
    pdf_path = export_result(result, "pdf", tmp_path)
    docx_path = export_result(result, "word", tmp_path)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    assert docx_path.exists() and docx_path.stat().st_size > 0
