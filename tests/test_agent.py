from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from restaurant_agent.config import Settings
from restaurant_agent.db import connect_readonly
from restaurant_agent.exports import export_result
from restaurant_agent.formatting import format_inr
from restaurant_agent.graph import build_agent
from restaurant_agent.ingest import ingest_workbook, quality_checks
from restaurant_agent.sql import ReadOnlySQL, SQLToolError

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
def sql(settings) -> ReadOnlySQL:
    ingest_workbook(settings)
    conn = connect_readonly(settings.duckdb_path)
    yield ReadOnlySQL(conn)
    conn.close()


def rows(sql: ReadOnlySQL, query: str) -> list[dict[str, Any]]:
    return sql.run(query)["rows"]


def num(value: Any) -> Decimal:
    return Decimal(str(value))


def approx(actual: Any, expected: str, tolerance: Decimal = Decimal("0.01")) -> bool:
    return abs(num(actual) - Decimal(expected)) <= tolerance


class ScriptedChatModel(BaseChatModel):
    """Deterministic stand-in for a tool-calling chat model (no API key needed)."""

    script: list[Any]
    seen: list[list[Any]] = Field(default_factory=list)
    bound_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names = [tool.name for tool in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.seen.append(list(messages))
        if not self.script:
            message: AIMessage = AIMessage(content="No scripted response left.")
        else:
            item = self.script.pop(0)
            message = item(messages) if callable(item) else item
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{index}", "type": "tool_call"}
            for index, (name, args) in enumerate(calls)
        ],
    )


def payloads(messages: list[Any]) -> list[dict[str, Any]]:
    return [json.loads(message.content) for message in messages if isinstance(message, ToolMessage)]


# ---- ingestion and view reconciliation ------------------------------------


def test_ingestion_counts_and_quality(sql):
    checks = quality_checks(sql.conn)
    assert checks["counts"]["daily_sales"] == 2946
    assert checks["counts"]["aggregator_payouts"] == 208
    assert checks["counts"]["purchase_invoices"] == 150
    assert checks["counts"]["vendor_payables_snapshot"] == 50
    assert checks["counts"]["bank_statement"] == 2087
    assert checks["daily_arithmetic_error_rows"] == 0
    assert checks["settlement_daily_tie_mismatches"] == 0
    assert checks["vendor_payables_snapshot_mismatch_vendors"] == 0
    assert checks["bank_balance_sequence_errors"] == 0


def test_sales_views(sql):
    ranking = rows(
        sql,
        """
        SELECT outlet_name, net_sales, share_of_month_net_sales_pct
        FROM sales_monthly_outlet WHERE month_label = 'Nov-2026'
        ORDER BY net_sales DESC LIMIT 2
        """,
    )
    assert ranking[0]["outlet_name"] == "Koramangala"
    assert num(ranking[0]["net_sales"]) == Decimal("2401319")
    assert num(ranking[1]["net_sales"]) == Decimal("2348949")
    assert num(ranking[0]["net_sales"]) - num(ranking[1]["net_sales"]) == Decimal("52370")

    oct_zomato = rows(
        sql,
        "SELECT * FROM sales_monthly_outlet_channel WHERE month_label = 'Oct-2026' AND channel = 'Zomato'",
    )
    net = sum(num(r["net_sales"]) for r in oct_zomato)
    billed = sum(num(r["total_billed"]) for r in oct_zomato)
    assert net == Decimal("2883611.00")
    assert billed == Decimal("3027791.55")


def test_aggregator_cash_and_sales_cohort_views(sql):
    summary = rows(
        sql,
        "SELECT * FROM aggregator_monthly_summary WHERE aggregator = 'Zomato' AND month_label = 'Oct-2026'",
    )[0]
    assert approx(summary["cash_expected_due"], "2420192.77")
    assert approx(summary["cash_received"], "2300066.65")
    assert approx(summary["cash_shortfall"], "120126.12")
    assert approx(summary["bank_deposits"], "2300066.65")
    assert summary["cash_settlements"] == 40
    assert approx(summary["sales_net"], "2883611.00")
    assert approx(summary["sales_total_billed"], "3027791.55")
    assert approx(summary["expected_allocated"], "2160930.89")
    assert approx(summary["received_allocated"], "2121697.02")
    assert approx(summary["shortfall_allocated"], "39233.87")

    by_outlet = {
        r["outlet"]: r
        for r in rows(
            sql,
            "SELECT * FROM aggregator_outlet_monthly WHERE aggregator = 'Zomato' AND month_label = 'Oct-2026'",
        )
    }
    assert len(by_outlet) == 8
    assert approx(by_outlet["Whitefield"]["cash_shortfall"], "64964.27")
    assert approx(by_outlet["Whitefield"]["shortfall_allocated"], "1200.00")
    assert approx(by_outlet["Malleshwaram"]["shortfall_allocated"], "33349.97")
    assert by_outlet["Malleshwaram"]["cash_shortfall"] == pytest.approx(55161.85, abs=0.01)

    shortfalls = rows(
        sql,
        "SELECT settlement_id, shortfall, status, remarks FROM aggregator_shortfall_settlements "
        "WHERE aggregator = 'Zomato' AND month_label = 'Oct-2026' ORDER BY shortfall DESC",
    )
    assert len(shortfalls) == 3
    assert sum(num(r["shortfall"]) for r in shortfalls) == Decimal("120126.12")

    swiggy = rows(
        sql,
        "SELECT * FROM aggregator_monthly_summary WHERE aggregator = 'Swiggy' AND month_label = 'Nov-2026'",
    )[0]
    assert approx(swiggy["cash_shortfall"], "0.00")
    assert approx(swiggy["shortfall_allocated"], "526560.12")


def test_vendor_views_and_cash_scenarios(sql):
    totals = rows(sql, "SELECT * FROM vendor_payable_totals")[0]
    assert num(totals["total_outstanding"]) == Decimal("4211215.5")
    assert num(totals["not_yet_due"]) == Decimal("2351132.8")
    assert num(totals["overdue_total"]) == Decimal("1860082.7")
    assert num(totals["overdue_1_30"]) == Decimal("1257222.1")
    assert num(totals["overdue_31_60"]) == Decimal("326424.8")
    assert num(totals["overdue_61_90"]) == Decimal("276435.8")
    assert num(totals["overdue_90_plus"]) == Decimal("0.0")
    assert totals["vendors_with_outstanding"] == 41
    assert totals["vendors_overdue"] == 31
    assert totals["open_bills"] == 68

    scenarios = {
        r["horizon_days"]: r for r in rows(sql, "SELECT * FROM vendor_cash_scenarios ORDER BY horizon_days")
    }
    seven = scenarios[7]
    assert num(seven["amount_to_pay"]) == Decimal("2852913.7")
    assert seven["bills"] == 50
    assert seven["vendors"] == 38
    assert num(seven["bank_balance_before"]) == Decimal("19165031.95")
    assert num(seven["bank_balance_after"]) == Decimal("16312118.25")
    assert str(seven["cutoff_date"]) == "2026-12-07"

    pay_all = rows(sql, "SELECT * FROM vendor_pay_all_scenario")[0]
    assert num(pay_all["amount_to_pay"]) == Decimal("4211215.5")
    assert num(pay_all["bank_balance_after"]) == Decimal("14953816.45")


def test_catering_bank_and_cash_views(sql):
    catering = rows(sql, "SELECT * FROM catering_receivable_totals")[0]
    assert num(catering["total_receivable"]) == Decimal("1420172.6")
    assert num(catering["overdue_receivable"]) == Decimal("447156.5")
    assert catering["overdue_invoices"] == 7
    assert catering["open_invoices"] == 19

    bank = rows(sql, "SELECT * FROM bank_latest_balance")[0]
    assert str(bank["balance_date"]) == "2026-11-30"
    assert num(bank["balance"]) == Decimal("19165031.95")

    oct_bank = rows(sql, "SELECT * FROM bank_monthly_summary WHERE month_label = 'Oct-2026'")[0]
    assert num(oct_bank["deposits"]) == Decimal("14124039.42")
    assert num(oct_bank["withdrawals"]) == Decimal("9389155.5")
    assert num(oct_bank["net_amount"]) == Decimal("4734883.92")
    assert oct_bank["transactions"] == 733

    recon = rows(
        sql,
        """
        SELECT SUM(pos_cash) AS pos_cash, SUM(pos_upi) AS pos_upi, SUM(pos_card) AS pos_card,
               SUM(petty_total) AS petty_total, SUM(petty_no_bill) AS petty_no_bill,
               SUM(variance_cash_difference) AS variance_cash_difference,
               SUM(variance_upi_difference) AS variance_upi_difference,
               SUM(variance_net_difference) AS variance_net_difference
        FROM cash_reconciliation_monthly WHERE month_label = 'Nov-2026'
        """,
    )[0]
    assert num(recon["pos_cash"]) == Decimal("2192129")
    assert num(recon["pos_upi"]) == Decimal("4748603.2")
    assert num(recon["pos_card"]) == Decimal("1369320.6")
    assert num(recon["petty_total"]) == Decimal("32390")
    assert num(recon["petty_no_bill"]) == Decimal("13150")
    assert num(recon["variance_cash_difference"]) == Decimal("-41757")
    assert num(recon["variance_upi_difference"]) == Decimal("37577")
    assert num(recon["variance_net_difference"]) == Decimal("-4180")

    cash_deposits = rows(sql, "SELECT * FROM bank_cash_deposits_monthly WHERE month_label = 'Nov-2026'")[0]
    assert num(cash_deposits["cash_deposits"]) == Decimal("2130345")
    assert cash_deposits["deposit_rows"] == 96


def test_data_context(sql):
    context = sql.data_context()
    assert context["latest_month_label"] == "Nov-2026"
    assert context["latest_bank_date"] == "2026-11-30"
    assert context["months_available"] == ["Sep-2026", "Oct-2026", "Nov-2026"]
    assert len(context["outlets"]) == 8


# ---- guarded SQL tool -----------------------------------------------------


def test_sql_guard_blocks_unsafe_queries(sql):
    with pytest.raises(SQLToolError, match="Only read-only SELECT"):
        sql.run("DELETE FROM daily_sales")
    with pytest.raises(SQLToolError, match="single SQL statement"):
        sql.run("SELECT 1; DROP TABLE daily_sales")
    with pytest.raises(SQLToolError, match="comments"):
        sql.run("SELECT 1 -- hide")
    with pytest.raises(SQLToolError, match="not allowed"):
        sql.run("SELECT * FROM read_csv_auto('x.csv')")
    with pytest.raises(SQLToolError, match="not allowed"):
        sql.run("SELECT * FROM glob('*')")
    with pytest.raises(SQLToolError):
        sql.run("SELECT * FROM 'C:/Windows/win.ini'")
    with pytest.raises(SQLToolError, match="empty"):
        sql.run("   ;  ")


def test_sql_guard_allows_cte_literals_and_marks_truncation(sql):
    cte = sql.run("WITH x AS (SELECT 1 AS a) SELECT * FROM x;")
    assert cte["rows"] == [{"a": 1}]
    assert cte["truncated"] is False

    literal = sql.run("SELECT 'a--b; DROP TABLE x' AS v")
    assert literal["rows"] == [{"v": "a--b; DROP TABLE x"}]

    capped = sql.run("SELECT * FROM daily_sales ORDER BY source_row")
    assert capped["row_count"] == sql.max_rows == 100
    assert capped["truncated"] is True
    assert len(capped["rows"]) == 100

    with pytest.raises(SQLToolError, match="SQL error"):
        sql.run("SELECT no_such_column FROM daily_sales")


# ---- agent loop, follow-ups, export, verification -------------------------


ZOMATO_SUMMARY_SQL = """
SELECT aggregator, month_label, cash_expected_due, cash_received, cash_shortfall,
       sales_net, sales_total_billed, expected_allocated, received_allocated, shortfall_allocated, bank_deposits
FROM aggregator_monthly_summary
WHERE aggregator = 'Zomato' AND month_label = 'Oct-2026'
""".strip()

ZOMATO_OUTLETS_SQL = """
SELECT outlet, sales_net, expected_allocated, received_allocated, shortfall_allocated,
       cash_expected_due, cash_received, cash_shortfall
FROM aggregator_outlet_monthly
WHERE aggregator = 'Zomato' AND month_label = 'Oct-2026'
ORDER BY shortfall_allocated DESC
""".strip()


def zomato_narrative(messages: list[Any]) -> AIMessage:
    summary = payloads(messages)[-2]["rows"][0]
    outlets = payloads(messages)[-1]["rows"]
    cash = max(outlets, key=lambda row: row["cash_shortfall"])
    sales = max(outlets, key=lambda row: row["shortfall_allocated"])
    text = (
        f"Zomato paid {format_inr(summary['cash_received'])} in October against "
        f"{format_inr(summary['cash_expected_due'])} expected in the payout month, a cash-due shortfall of "
        f"{format_inr(summary['cash_shortfall'])}. On the October-sales cohort basis, expected payout is "
        f"{format_inr(summary['expected_allocated'])} against {format_inr(summary['received_allocated'])} received, "
        f"a shortfall of {format_inr(summary['shortfall_allocated'])}. The biggest cash-due gap is "
        f"{cash['outlet']} at {format_inr(cash['cash_shortfall'])}; the biggest sales-cohort gap is "
        f"{sales['outlet']} at {format_inr(sales['shortfall_allocated'])}."
    )
    return AIMessage(content=text)


def test_agent_tool_loop_followup_and_pdf_export(settings, sql):
    sep_summary_sql = ZOMATO_SUMMARY_SQL.replace("Oct-2026", "Sep-2026")

    def sep_narrative(messages: list[Any]) -> AIMessage:
        row = payloads(messages)[-1]["rows"][0]
        return AIMessage(
            content=(
                f"For {row['month_label']}, Zomato cash received was {format_inr(row['cash_received'])} against "
                f"{format_inr(row['cash_expected_due'])} due, a cash-due shortfall of {format_inr(row['cash_shortfall'])}. "
                f"The sales-cohort shortfall was {format_inr(row['shortfall_allocated'])}."
            )
        )

    def export_reply(messages: list[Any]) -> AIMessage:
        payload = payloads(messages)[-1]
        assert payload["ok"] is True, payload
        return AIMessage(content="Sent the September payout-vs-sales comparison as a PDF.")

    model = ScriptedChatModel(
        script=[
            tool_calls(
                ("run_sql", {"query": ZOMATO_SUMMARY_SQL, "purpose": "October Zomato totals"}),
                ("run_sql", {"query": ZOMATO_OUTLETS_SQL, "purpose": "October Zomato outlet gaps"}),
            ),
            zomato_narrative,
            tool_calls(("run_sql", {"query": sep_summary_sql, "purpose": "September Zomato totals"})),
            sep_narrative,
            tool_calls(("export_last_result", {"export_format": "pdf", "title": "Zomato payouts vs sales - Sep 2026"})),
            export_reply,
        ]
    )
    agent = build_agent(settings, sql, model=model, use_sqlite_checkpointer=True)
    assert model.bound_tool_names == ["run_sql", "export_last_result"]
    export_schema = convert_to_openai_tool(agent.langchain_tools[1])
    assert set(export_schema["function"]["parameters"]["properties"]) == {"export_format", "title"}

    chat_id = "pytest-followup"
    first = asyncio.run(agent.ask(chat_id, "Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?"))
    assert "₹1,20,126.12" in first["answer"]
    assert "₹39,233.87" in first["answer"]
    assert "Whitefield" in first["answer"] and "₹64,964.27" in first["answer"]
    assert "Malleshwaram" in first["answer"] and "₹33,349.97" in first["answer"]
    assert first["sql"] == ZOMATO_OUTLETS_SQL
    assert len(first["rows"]) == 8
    assert first["verification"]["unverified_amounts"] == []
    assert first["verification"]["checked_amounts"] >= 5
    # Both queries from the turn are shown as supporting data, in order.
    assert "Supporting data 1 of 2 (1 row(s)):" in first["answer"]
    assert "Supporting data 2 of 2 (8 row(s)):" in first["answer"]
    assert "SQL 1:" in first["answer"] and "SQL 2:" in first["answer"]
    assert first["export_path"] is None

    second = asyncio.run(agent.ask(chat_id, "What about September?"))
    assert "Sep-2026" in second["answer"]
    assert second["sql"] == sep_summary_sql
    assert second["verification"]["unverified_amounts"] == []
    # History passed to the model on the follow-up keeps the earlier Q/A but not old tool payloads.
    followup_context = model.seen[-2]
    assert any(isinstance(m, HumanMessage) and "Compare Zomato payouts" in m.content for m in followup_context)
    assert any(isinstance(m, AIMessage) and "Whitefield" in str(m.content) for m in followup_context)
    assert not any(isinstance(m, ToolMessage) for m in followup_context)

    third = asyncio.run(agent.ask(chat_id, "Send that as a PDF"))
    assert third["export_path"], third
    export_path = Path(third["export_path"])
    assert export_path.exists() and export_path.stat().st_size > 0
    assert export_path.suffix == ".pdf"
    assert third["sql"] is None and third["rows"] == []
    assert third["answer"].startswith("Sent the September payout-vs-sales comparison as a PDF.")

    # A second export in the same thread still uses the last data result and its narrative.
    model.script.extend(
        [
            tool_calls(("export_last_result", {"export_format": "word", "title": "Zomato payouts vs sales - Sep 2026"})),
            AIMessage(content="Sent the September payout-vs-sales comparison as a Word document."),
        ]
    )
    fourth = asyncio.run(agent.ask(chat_id, "Send that as Word"))
    word_path = Path(fourth["export_path"])
    assert word_path.exists() and word_path.suffix == ".docx"
    from docx import Document

    word_text = "\n".join(p.text for p in Document(str(word_path)).paragraphs)
    assert "The sales-cohort shortfall was" in word_text
    assert "Sent the September payout-vs-sales comparison as a PDF." not in word_text


def test_agent_exports_all_tables_from_multi_query_turn(sql, settings):
    model = ScriptedChatModel(
        script=[
            tool_calls(
                ("run_sql", {"query": ZOMATO_SUMMARY_SQL}),
                ("run_sql", {"query": ZOMATO_OUTLETS_SQL}),
            ),
            zomato_narrative,
            tool_calls(("export_last_result", {"export_format": "word", "title": "Zomato October payout gap"})),
            AIMessage(content="Sent the complete Zomato October analysis as a Word document."),
        ]
    )
    agent = build_agent(settings, sql, model=model, use_sqlite_checkpointer=False)
    chat_id = "pytest-multi-export"
    first = asyncio.run(agent.ask(chat_id, "Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?"))
    assert "Supporting data 1 of 2" in first["answer"] and "Supporting data 2 of 2" in first["answer"]

    second = asyncio.run(agent.ask(chat_id, "Send that as Word"))
    word_path = Path(second["export_path"])
    assert word_path.exists() and word_path.suffix == ".docx"
    from docx import Document

    document = Document(str(word_path))
    paragraphs = "\n".join(p.text for p in document.paragraphs)
    assert "SQL query 1" in paragraphs and "SQL query 2" in paragraphs
    assert "Table 1 of 2" in paragraphs and "Table 2 of 2" in paragraphs
    assert len(document.tables) == 2
    assert len(document.tables[1].rows) == 9  # header + 8 outlets
    second_table_values = [cell.text for row in document.tables[1].rows for cell in row.cells]
    assert "Whitefield" in second_table_values


def test_agent_retries_on_unverified_amount(sql, settings):
    query = (
        "SELECT outlet_name, net_sales FROM sales_monthly_outlet "
        "WHERE month_label = 'Nov-2026' ORDER BY net_sales DESC LIMIT 2"
    )
    wrong = AIMessage(
        content=(
            "Koramangala led November with net sales of ₹99,99,999.00, ahead of Indiranagar at ₹23,48,949.00."
        )
    )

    def corrected(messages: list[Any]) -> AIMessage:
        feedback = [m for m in messages if isinstance(m, SystemMessage) and "do not match" in str(m.content)]
        assert feedback, "finalize should send correction feedback before the retry"
        assert "99,99,999.00" in feedback[-1].content
        return AIMessage(
            content=(
                "Koramangala led November with net sales of ₹24,01,319.00, ahead of Indiranagar at ₹23,48,949.00."
            )
        )

    model = ScriptedChatModel(
        script=[tool_calls(("run_sql", {"query": query})), wrong, corrected]
    )
    agent = build_agent(settings, sql, model=model, use_sqlite_checkpointer=False)
    result = asyncio.run(agent.ask("pytest-retry", "Which outlet did best last month?"))
    assert len(model.seen) == 3
    assert result["verification"]["unverified_amounts"] == []
    assert result["verification"]["fallback_used"] is False
    assert "₹24,01,319.00" in result["answer"]
    assert "₹99,99,999.00" not in result["answer"]
    assert "Supporting data (2 row(s)):" in result["answer"]


def test_agent_falls_back_to_query_table_on_persistent_mismatch(sql, settings):
    query = (
        "SELECT outlet_name, net_sales FROM sales_monthly_outlet "
        "WHERE month_label = 'Nov-2026' ORDER BY net_sales DESC LIMIT 2"
    )
    wrong_one = AIMessage(content="Koramangala led with ₹11,11,111.00.")
    wrong_two = AIMessage(content="Koramangala led with ₹22,22,222.00.")
    model = ScriptedChatModel(
        script=[tool_calls(("run_sql", {"query": query})), wrong_one, wrong_two]
    )
    agent = build_agent(settings, sql, model=model, use_sqlite_checkpointer=False)
    result = asyncio.run(agent.ask("pytest-fallback", "Which outlet did best last month?"))
    assert result["verification"]["fallback_used"] is True
    assert "could not verify" in result["answer"]
    assert "₹11,11,111.00" not in result["answer"]
    assert "₹24,01,319.00" in result["answer"]
    assert "Koramangala" in result["answer"]


def test_agent_normalises_indian_digit_grouping_and_strips_markdown(sql, settings):
    query = "SELECT balance FROM bank_latest_balance"
    model = ScriptedChatModel(
        script=[
            tool_calls(("run_sql", {"query": query})),
            AIMessage(content="The latest bank balance is **₹19,16,50,31.95**, as of 30 Nov 2026."),
        ]
    )
    agent = build_agent(settings, sql, model=model, use_sqlite_checkpointer=False)
    result = asyncio.run(agent.ask("pytest-grouping", "What is our bank balance?"))
    # The numeric value is correct, so no retry is triggered; only the formatting is fixed.
    assert len(model.seen) == 2
    assert "₹1,91,65,031.95" in result["answer"]
    assert "₹19,16,50,31.95" not in result["answer"]
    assert "**" not in result["answer"]
    assert result["verification"]["unverified_amounts"] == []
    assert result["verification"]["normalized_amounts"] == [
        {"from": "₹19,16,50,31.95", "to": "₹1,91,65,031.95"}
    ]
    assert "Supporting data (1 row(s)):" in result["answer"]


def test_agent_without_llm_key_explains_configuration(sql, settings):
    agent = build_agent(settings, sql, model=None, use_sqlite_checkpointer=False)
    result = asyncio.run(agent.ask("pytest-no-llm", "Which outlet did best last month?"))
    assert "LLM is not configured" in result["answer"]
    assert result["rows"] == []


def test_formatting_column_heuristics():
    from restaurant_agent.formatting import format_value

    assert format_value("discounts", 320109.0) == "₹3,20,109.00"
    assert format_value("gross_sales", 3203720.0) == "₹32,03,720.00"
    assert format_value("overdue_invoices", 7) == "7"
    assert format_value("vendors_overdue", 31) == "31"
    assert format_value("shortfall_settlements", 3) == "3"
    assert format_value("cash_settlements", 40) == "40"
    assert format_value("is_overdue", True) == "Yes"
    assert format_value("is_overdue", False) == "No"
    assert format_value("total_receivable", 1420172.6) == "₹14,20,172.60"
    assert format_value("petty_total", 32390.0) == "₹32,390.00"
    assert format_value("petty_no_bill", 13150.0) == "₹13,150.00"
    assert format_value("pos_card", 1369320.6) == "₹13,69,320.60"
    assert format_value("variance_net_difference", -4180.0) == "-₹4,180.00"
    assert format_value("share_of_month_net_sales_pct", 16.4605) == "16.46%"
    assert format_value("due_date", "2026-11-30") == "30 Nov 2026"
    assert format_value("credit_days", 30) == "30"
    assert format_value("horizon_days", 7) == "7"
    assert format_value("orders", 7170) == "7170"
    # Unknown numeric columns are not assumed to be rupees.
    assert format_value("n", 5) == "5"
    assert format_value("ratio", 1.5) == "1.50"


def test_dotenv_loading_does_not_override_env(tmp_path, monkeypatch):
    from restaurant_agent.config import get_settings

    (tmp_path / ".env").write_text(
        "# comment\nLLM_MODEL=from-dotenv\nLLM_PROVIDER='openai'\nexport OPENAI_API_KEY=\"dotenv-key\"\n",
        encoding="utf-8",
    )
    (tmp_path / "book.xlsx").write_bytes(b"")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "real-env-provider")
    settings = get_settings(root=tmp_path)
    assert settings.llm_model == "from-dotenv"
    assert settings.openai_api_key == "dotenv-key"
    assert settings.llm_provider == "real-env-provider"
    assert settings.llm_configured is True


def test_langsmith_settings_and_env_export(tmp_path, monkeypatch):
    import os

    from restaurant_agent.config import configure_tracing, get_settings

    for var in (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_TRACING",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_ENDPOINT",
    ):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "book.xlsx").write_bytes(b"")
    (tmp_path / ".env").write_text(
        "LLM_MODEL=test-model\nLLM_API_KEY=sk-test\n"
        "LANGSMITH_TRACING=true\nLANGSMITH_API_KEY=lsv2-test-key\n"
        "LANGSMITH_PROJECT=restaurant-agent-test\nLANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com\n",
        encoding="utf-8",
    )
    settings = get_settings(root=tmp_path)
    assert settings.langsmith_tracing is True
    assert settings.langsmith_enabled is True
    assert settings.langsmith_project == "restaurant-agent-test"
    assert configure_tracing(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2-test-key"
    assert os.environ["LANGSMITH_PROJECT"] == "restaurant-agent-test"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://eu.api.smith.langchain.com"

    # A key without tracing enabled (or tracing without a key) stays disabled.
    (tmp_path / ".env").write_text(
        "LLM_MODEL=test-model\nLLM_API_KEY=sk-test\nLANGSMITH_TRACING=true\n", encoding="utf-8"
    )
    os.environ.pop("LANGSMITH_TRACING", None)
    os.environ.pop("LANGSMITH_API_KEY", None)
    os.environ.pop("LANGSMITH_PROJECT", None)
    os.environ.pop("LANGSMITH_ENDPOINT", None)
    no_key = get_settings(root=tmp_path)
    assert no_key.langsmith_tracing is True
    assert no_key.langsmith_enabled is False
    assert configure_tracing(no_key) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_langsmith_legacy_env_aliases(tmp_path, monkeypatch):
    from restaurant_agent.config import get_settings

    for var in (
        "LANGSMITH_TRACING",
        "LANGSMITH_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
    ):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "book.xlsx").write_bytes(b"")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "lsv2-legacy-key")
    monkeypatch.setenv("LANGCHAIN_PROJECT", "legacy-project")
    settings = get_settings(root=tmp_path)
    assert settings.langsmith_tracing is True
    assert settings.langsmith_enabled is True
    assert settings.langsmith_api_key == "lsv2-legacy-key"
    assert settings.langsmith_project == "legacy-project"


def test_api_health_and_ask(sql, settings):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from restaurant_agent.api import create_app

    api_settings = replace(
        settings,
        llm_model="test-model",
        llm_api_key="sk-test",
        langsmith_tracing=True,
        langsmith_api_key="lsv2-test-key",
        langsmith_project="restaurant-agent-test",
    )
    query = (
        "SELECT outlet_name, net_sales FROM sales_monthly_outlet "
        "WHERE month_label = 'Nov-2026' ORDER BY net_sales DESC LIMIT 2"
    )
    model = ScriptedChatModel(
        script=[
            tool_calls(("run_sql", {"query": query})),
            AIMessage(content="Koramangala led November with net sales of ₹24,01,319.00."),
        ]
    )
    agent = build_agent(settings, sql, model=model, use_sqlite_checkpointer=False)
    app = create_app(api_settings, agent=agent, sql=sql)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["ok"] is True
        assert health["database_ready"] is True
        assert health["views"] == 22
        assert health["langsmith_enabled"] is True
        assert health["langsmith_project"] == "restaurant-agent-test"
        assert health["llm_configured"] is True

        response = client.post("/ask", json={"chat_id": "pytest-api", "text": "Which outlet did best last month?"})
        assert response.status_code == 200
        body = response.json()
        assert "₹24,01,319.00" in body["answer"]
        assert body["verification"]["unverified_amounts"] == []
        assert set(body) == {"answer", "sql", "columns", "rows", "export_path", "verification"}

        empty = client.post("/ask", json={"chat_id": "pytest-api", "text": "   "})
        assert empty.status_code == 422


def test_exports(tmp_path):
    report = {
        "title": "Best outlet - Nov 2026",
        "summary": "Koramangala led November with net sales of ₹24,01,319.00, ahead of Indiranagar at ₹23,48,949.00.",
        "table": [
            {"outlet_name": "Koramangala", "net_sales": 2401319.0},
            {"outlet_name": "Indiranagar", "net_sales": 2348949.0},
        ],
        "sql": "SELECT outlet_name, net_sales FROM sales_monthly_outlet ORDER BY net_sales DESC LIMIT 2",
        "sources": ["test source"],
    }
    pdf_path = export_result(report, "pdf", tmp_path)
    docx_path = export_result(report, "word", tmp_path)
    assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF")
    assert docx_path.exists() and docx_path.stat().st_size > 0

    from docx import Document

    document = Document(str(docx_path))
    all_text = "\n".join(p.text for p in document.paragraphs)
    assert "Koramangala" in all_text and "₹24,01,319.00" in all_text
    assert "SQL query" in all_text
    cell_values = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    assert "₹24,01,319.00" in cell_values
    with pytest.raises(ValueError):
        export_result(report, "xlsx", tmp_path)
