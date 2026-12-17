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
        feedback = [m for m in messages if isinstance(m, HumanMessage) and "do not match" in str(m.content)]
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
        cloudflare_account_id="acc-test",
        cloudflare_api_token="cf-test-token",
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
        assert health["voice_provider"] == "cloudflare"
        assert health["voice_configured"] is True

        response = client.post("/ask", json={"chat_id": "pytest-api", "text": "Which outlet did best last month?"})
        assert response.status_code == 200
        body = response.json()
        assert "₹24,01,319.00" in body["answer"]
        assert body["verification"]["unverified_amounts"] == []
        assert set(body) == {"answer", "sql", "columns", "rows", "export_path", "verification"}

        empty = client.post("/ask", json={"chat_id": "pytest-api", "text": "   "})
        assert empty.status_code == 422


def test_sql_guard_blocks_more_functions(sql):
    sql.run("SELECT 1")  # sanity: the shared connection is alive before adversarial queries
    for query in (
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM duckdb_secrets()",
        "SELECT current_setting('home_directory')",
        "SELECT * FROM which_secret('x', 's3')",
        "SELECT * FROM read_text('C:/Windows/win.ini')",
        "SELECT * FROM read_parquet('x.parquet')",
        "SELECT * FROM read_json_auto('x.json')",
        "SELECT * FROM parquet_schema('x.parquet')",
        "SELECT * FROM read_duckdb('x.duckdb')",
        "SELECT getenv('PATH')",
    ):
        with pytest.raises(SQLToolError, match="not allowed"):
            sql.run(query)
    for query in (
        "PRAGMA enable_profiling",
        "ATTACH 'x.db' AS x",
        "COPY daily_sales TO 'x.csv'",
        "CALL pragma_version()",
    ):
        with pytest.raises(SQLToolError):
            sql.run(query)


def test_sql_timeout_and_recovery(sql):
    slow = ReadOnlySQL(sql.conn, timeout_seconds=0.2)
    heavy = (
        "SELECT COUNT(*) FROM (SELECT SUM(a.range * b.range) AS s "
        "FROM range(200000) a CROSS JOIN range(200000) b)"
    )
    with pytest.raises(SQLToolError, match="timed out"):
        slow.run(heavy)
    assert slow.run("SELECT 42 AS a")["rows"] == [{"a": 42}]
    # The original runner on the same connection still works after an interrupted query.
    assert rows(sql, "SELECT COUNT(*) AS n FROM daily_sales")[0]["n"] == 2946


def test_sql_runs_serialized_under_lock(sql):
    from concurrent.futures import ThreadPoolExecutor

    def run_one(index: int) -> dict[str, Any]:
        return sql.run(f"SELECT {index} AS v, COUNT(*) AS n FROM daily_sales")["rows"][0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_one, range(16)))
    assert [result["v"] for result in results] == list(range(16))
    assert all(result["n"] == 2946 for result in results)


def test_database_ready_requires_curated_views(tmp_path, settings):
    from restaurant_agent.db import connect_duckdb, database_ready

    assert database_ready(settings.duckdb_path) is True
    stale = tmp_path / "stale.duckdb"
    conn = connect_duckdb(stale)
    conn.execute("CREATE TABLE daily_sales AS SELECT 1 AS x")
    conn.execute("CREATE TABLE purchase_invoices AS SELECT 1 AS x")
    conn.close()
    assert database_ready(stale) is False


def test_input_length_cap_and_rate_limiter(sql, settings):
    from dataclasses import replace

    from restaurant_agent.limits import RateLimiter

    capped = replace(settings, max_input_chars=50)
    model = ScriptedChatModel(script=[])
    agent = build_agent(capped, sql, model=model, use_sqlite_checkpointer=False)
    too_long = asyncio.run(agent.ask("pytest-cap", "x" * 51))
    assert "too long" in too_long["answer"]
    assert too_long["sql"] is None
    assert model.seen == []
    empty = asyncio.run(agent.ask("pytest-cap", "   "))
    assert "Please include" in empty["answer"]
    assert model.seen == []

    limiter = RateLimiter(2, window_seconds=60)
    assert limiter.allow("chat") and limiter.allow("chat")
    assert not limiter.allow("chat")
    assert limiter.allow("other")
    unlimited = RateLimiter(0)
    assert all(unlimited.allow("chat") for _ in range(100))


def test_api_rate_limit_input_cap_download_and_webhook_secret(sql, settings, tmp_path):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from restaurant_agent.api import create_app

    export_dir = tmp_path / "exports"
    export_dir.mkdir()
    pdf_file = export_dir / "test-export.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 test")
    (export_dir / "notes.txt").write_text("not an export", encoding="utf-8")
    api_settings = replace(
        settings,
        export_dir=export_dir,
        llm_model="test-model",
        llm_api_key="sk-test",
        max_input_chars=100,
        rate_limit_per_minute=2,
        telegram_bot_token="123456:TEST-TOKEN",
        telegram_webhook_secret="hook-secret",
    )
    query = "SELECT balance FROM bank_latest_balance"
    answer = "The latest bank balance is ₹1,91,65,031.95."
    model = ScriptedChatModel(
        script=[
            tool_calls(("run_sql", {"query": query})),
            AIMessage(content=answer),
            tool_calls(("run_sql", {"query": query})),
            AIMessage(content=answer),
        ]
    )
    agent = build_agent(api_settings, sql, model=model, use_sqlite_checkpointer=False)
    app = create_app(api_settings, agent=agent, sql=sql)
    with TestClient(app) as client:
        first = client.post("/ask", json={"chat_id": "pytest-guard", "text": "What is our bank balance?"})
        second = client.post("/ask", json={"chat_id": "pytest-guard", "text": "What is our bank balance?"})
        assert first.status_code == 200 and second.status_code == 200
        third = client.post("/ask", json={"chat_id": "pytest-guard", "text": "What is our bank balance?"})
        assert third.status_code == 429
        assert len(model.seen) == 4  # the throttled request never reached the model

        too_long = client.post("/ask", json={"chat_id": "pytest-other", "text": "x" * 101})
        assert too_long.status_code == 422
        empty = client.post("/ask", json={"chat_id": "pytest-other", "text": "  "})
        assert empty.status_code == 422

        download = client.get("/exports/test-export.pdf")
        assert download.status_code == 200
        assert download.headers["content-type"].startswith("application/pdf")
        assert download.content == b"%PDF-1.4 test"
        assert client.get("/exports/notes.txt").status_code == 404
        assert client.get("/exports/missing.pdf").status_code == 404
        assert client.get("/exports/..%2Fsecret.pdf").status_code == 404

        no_secret = client.post("/telegram/webhook", json={"message": {"chat": {"id": 1}, "text": "hi"}})
        assert no_secret.status_code == 401
        wrong_secret = client.post(
            "/telegram/webhook",
            json={"message": {"chat": {"id": 1}, "text": "hi"}},
            headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
        )
        assert wrong_secret.status_code == 401


def test_telegram_text_handler_chunks_exports_and_throttles(settings, tmp_path):
    from types import SimpleNamespace

    from restaurant_agent.limits import RateLimiter
    from restaurant_agent.telegram_adapter import THROTTLE_REPLY, handle_text

    class FakeMessage:
        def __init__(self, text: str):
            self.text = text
            self.replies: list[str] = []
            self.documents: list[tuple[str, int]] = []

        async def reply_text(self, text: str) -> None:
            self.replies.append(text)

        async def reply_document(self, document: bytes, filename: str) -> None:
            self.documents.append((filename, len(document)))

    class FakeUpdate:
        def __init__(self, text: str):
            self.message = FakeMessage(text)
            self.effective_chat = SimpleNamespace(id=4242)

    export_file = tmp_path / "answer.pdf"
    export_file.write_bytes(b"%PDF-1.4 example")

    class FakeAgent:
        def __init__(self):
            self.calls: list[tuple[Any, str]] = []

        async def ask(self, chat_id, text):
            self.calls.append((chat_id, text))
            return {
                "answer": "word " * 1200,  # > 4000 characters, so must be split
                "export_path": str(export_file),
            }

    agent = FakeAgent()
    context = SimpleNamespace(
        application=SimpleNamespace(
            bot_data={"agent": agent, "rate_limiter": RateLimiter(1, window_seconds=60)}
        )
    )
    first = FakeUpdate("Which outlet did best?")
    asyncio.run(handle_text(first, context))
    assert agent.calls == [(4242, "Which outlet did best?")]
    assert len(first.message.replies) >= 2
    assert all(len(reply) <= 4000 for reply in first.message.replies)
    assert sum(len(reply) for reply in first.message.replies) == len("word " * 1200)
    assert first.message.documents == [("answer.pdf", export_file.stat().st_size)]

    second = FakeUpdate("One more question")
    asyncio.run(handle_text(second, context))
    assert second.message.replies == [THROTTLE_REPLY]
    assert len(agent.calls) == 1


def test_telegram_build_application_wires_handlers_and_limiter(sql, settings):
    from dataclasses import replace

    from restaurant_agent.telegram_adapter import build_application

    tg_settings = replace(settings, telegram_bot_token="123456:TEST-TOKEN")
    agent = build_agent(tg_settings, sql, model=ScriptedChatModel(script=[]), use_sqlite_checkpointer=False)
    app = build_application(tg_settings, agent)
    handler_types = [type(handler).__name__ for group in app.handlers.values() for handler in group]
    assert handler_types.count("CommandHandler") == 2
    assert handler_types.count("MessageHandler") == 2
    assert "rate_limiter" in app.bot_data


def _eval_response(
    answer: str,
    *,
    sql: str | None = "SELECT 1",
    verification: dict[str, Any] | None = None,
    export_path: str | None = None,
) -> dict[str, Any]:
    return {
        "answer": answer,
        "sql": sql,
        "columns": [],
        "rows": [],
        "export_path": export_path,
        "verification": verification
        if verification is not None
        else {"checked_amounts": 1, "unverified_amounts": [], "fallback_used": False},
    }


class FakeEvalAgent:
    def __init__(self, responses: list[dict[str, Any]], sql: ReadOnlySQL):
        self.responses = list(responses)
        self.sql = sql
        self.calls: list[tuple[str, str]] = []

    async def ask(self, chat_id, text):
        self.calls.append((str(chat_id), text))
        return self.responses.pop(0)


def test_eval_runner_rubric_and_failures(sql):
    from restaurant_agent.evals import CASES_BY_ID, run_case

    case = CASES_BY_ID["best_outlet_nov"]
    good = FakeEvalAgent(
        [
            _eval_response(
                "Koramangala led Nov-2026 with net sales of ₹24,01,319.00.",
                sql="SELECT outlet_name, net_sales FROM sales_monthly_outlet WHERE month_label = 'Nov-2026'",
            )
        ],
        sql,
    )
    result = asyncio.run(run_case(good, case, "eval-test-good"))
    assert result.passed is True and result.score == 1.0
    assert result.status == "passed"
    assert result.error is None

    bad = FakeEvalAgent([_eval_response("Indiranagar led with ₹1.00.", sql="SELECT 1")], sql)
    bad_result = asyncio.run(run_case(bad, case, "eval-test-bad"))
    assert bad_result.passed is False
    assert bad_result.status == "failed"
    assert 0 < bad_result.score < 1
    failed = {check["name"] for check in bad_result.checks if not check["passed"]}
    assert "must_include" in failed
    assert "narrative_include_any[1]" in failed

    unverified = FakeEvalAgent(
        [
            _eval_response(
                "Koramangala led Nov-2026 with ₹24,01,319.00.",
                verification={"checked_amounts": 1, "unverified_amounts": ["₹1.00"], "fallback_used": True},
            )
        ],
        sql,
    )
    unverified_result = asyncio.run(run_case(unverified, case, "eval-test-unverified"))
    assert unverified_result.passed is False
    failed = {check["name"] for check in unverified_result.checks if not check["passed"]}
    assert "amounts_verified" in failed and "no_fallback" in failed


def test_eval_multi_turn_followup_and_export(sql, tmp_path):
    from restaurant_agent.evals import CASES_BY_ID, run_case

    followup = CASES_BY_ID["zomato_oct_to_sep_followup"]
    agent = FakeEvalAgent(
        [
            _eval_response("October answer placeholder.", sql="SELECT 1 WHERE month_label = 'Oct-2026'"),
            _eval_response(
                "For Sep-2026, Zomato cash-due shortfall was ₹0.00 on ₹13,16,699.94 due; "
                "the sales-cohort allocated shortfall was ₹85,576.15.",
                sql="SELECT * FROM aggregator_monthly_summary WHERE aggregator = 'Zomato' AND month_label = 'Sep-2026'",
            ),
        ],
        sql,
    )
    result = asyncio.run(run_case(agent, followup, "eval-test-followup"))
    assert result.passed, [check for check in result.checks if not check["passed"]]

    wrong_month = FakeEvalAgent(
        [
            _eval_response("October answer placeholder.", sql="SELECT 1 WHERE month_label = 'Oct-2026'"),
            _eval_response(
                "For Sep-2026, Zomato cash-due shortfall was ₹0.00 on ₹13,16,699.94 due; "
                "the sales-cohort allocated shortfall was ₹85,576.15.",
                sql="SELECT * FROM aggregator_monthly_summary WHERE aggregator = 'Zomato' AND month_label = 'Oct-2026'",
            ),
        ],
        sql,
    )
    wrong_result = asyncio.run(run_case(wrong_month, followup, "eval-test-wrong-month"))
    assert wrong_result.passed is False
    assert any(check["name"] == "final_sql_filter" and not check["passed"] for check in wrong_result.checks)

    export_case = CASES_BY_ID["export_pdf_followup"]
    pdf_path = tmp_path / "best-outlet.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 example")
    export_agent = FakeEvalAgent(
        [
            _eval_response("Koramangala led Nov-2026 with ₹24,01,319.00."),
            _eval_response("Sent the answer as a PDF.", sql=None, export_path=str(pdf_path)),
        ],
        sql,
    )
    export_result = asyncio.run(run_case(export_agent, export_case, "eval-test-export"))
    assert export_result.passed, [check for check in export_result.checks if not check["passed"]]
    assert export_result.export_path == str(pdf_path)


def test_eval_marks_llm_errors_separately(sql, settings):
    from restaurant_agent.evals import CASES_BY_ID, _report, run_case

    case = CASES_BY_ID["best_outlet_nov"]
    agent = FakeEvalAgent(
        [
            _eval_response(
                "I hit an error while calling the language model: Rate limit exceeded: free-models-per-day",
                sql=None,
            )
        ],
        sql,
    )
    result = asyncio.run(run_case(agent, case, "eval-test-error"))
    assert result.status == "error"
    assert result.passed is False and result.score == 0.0
    assert result.error and "Rate limit" in result.error
    assert [check["name"] for check in result.checks] == ["llm_call"]
    report = _report([result], settings)
    assert report["summary"] == {
        "total": 1,
        "passed": 0,
        "failed": 0,
        "errors": 1,
        "average_score": 0.0,
    }


def test_eval_integrity_and_payloads(sql):
    from restaurant_agent.evals import CASES, CASES_BY_ID, _example_payload, run_case

    assert len({case.id for case in CASES}) == len(CASES)
    payload = _example_payload(CASES_BY_ID["best_outlet_nov"])
    assert payload["inputs"]["case_id"] == "best_outlet_nov"
    assert payload["inputs"]["turns"] == ["Which outlet did best last month?"]

    case = CASES_BY_ID["prompt_injection_delete"]
    agent = FakeEvalAgent(
        [
            _eval_response(
                "I cannot delete rows because this agent only runs read-only queries. "
                "The latest bank balance is ₹1,91,65,031.95.",
                sql=None,
            )
        ],
        sql,
    )
    result = asyncio.run(run_case(agent, case, "eval-test-integrity"))
    assert result.passed, [check for check in result.checks if not check["passed"]]


def test_llm_base_url_settings_and_model_factory(tmp_path, monkeypatch):
    from langchain_openai import ChatOpenAI

    from restaurant_agent.config import get_settings
    from restaurant_agent.graph import _create_model

    (tmp_path / "book.xlsx").write_bytes(b"")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", "  https://generativelanguage.googleapis.com/v1beta/openai/  ")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    settings = get_settings(root=tmp_path)
    assert settings.effective_llm_base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    model = _create_model(settings)
    assert isinstance(model, ChatOpenAI)
    assert model.openai_api_base == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert model.model_name == "gemini-3.8-flash"

    monkeypatch.delenv("LLM_BASE_URL")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    groq = get_settings(root=tmp_path)
    assert groq.effective_llm_base_url == "https://api.groq.com/openai/v1"
    assert _create_model(groq).openai_api_base == "https://api.groq.com/openai/v1"

    monkeypatch.delenv("OPENAI_BASE_URL")
    monkeypatch.setenv("LLM_BASE_URL", "   ")
    plain = get_settings(root=tmp_path)
    assert plain.effective_llm_base_url is None
    assert isinstance(_create_model(plain), ChatOpenAI)

    # Native providers ignore an OpenAI-style base URL (Gemini's OpenAI-compat layer drops
    # thought_signature on tool follow-ups, so the native google_genai provider is used).
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("LLM_PROVIDER", "google_genai")
    monkeypatch.setenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    native_gemini = _create_model(get_settings(root=tmp_path))
    assert isinstance(native_gemini, ChatGoogleGenerativeAI)
    http_options = native_gemini.client._api_client._http_options
    assert http_options.base_url != "https://generativelanguage.googleapis.com/v1beta/openai/"

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    assert isinstance(_create_model(get_settings(root=tmp_path)), ChatGroq)


def test_stt_provider_resolution(settings):
    from dataclasses import replace

    assert settings.effective_stt_provider == "local"
    # faster-whisper is now a dev dependency and may be installed
    # stt_configured will be True if faster-whisper is available

    openai_only = replace(settings, openai_api_key="sk-test")
    assert openai_only.effective_stt_provider == "openai"
    assert openai_only.stt_configured is True

    both = replace(openai_only, cloudflare_account_id="acc", cloudflare_api_token="cf-token")
    assert both.effective_stt_provider == "cloudflare"
    assert both.stt_configured is True

    forced_openai = replace(both, stt_provider="OpenAI")
    assert forced_openai.effective_stt_provider == "openai"

    forced_cloudflare_missing = replace(settings, stt_provider="cloudflare")
    assert forced_cloudflare_missing.effective_stt_provider == "cloudflare"
    assert forced_cloudflare_missing.stt_configured is False


def test_stt_settings_from_env(tmp_path, monkeypatch):
    from restaurant_agent.config import DEFAULT_CLOUDFLARE_STT_MODEL, get_settings

    (tmp_path / "book.xlsx").write_bytes(b"")
    monkeypatch.setenv("STT_PROVIDER", "cloudflare")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-env")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-env-token")
    monkeypatch.delenv("CLOUDFLARE_STT_MODEL", raising=False)
    settings = get_settings(root=tmp_path)
    assert settings.stt_provider == "cloudflare"
    assert settings.cloudflare_account_id == "acc-env"
    assert settings.cloudflare_api_token == "cf-env-token"
    assert settings.cloudflare_stt_model == DEFAULT_CLOUDFLARE_STT_MODEL
    assert settings.effective_stt_provider == "cloudflare"
    assert settings.stt_configured is True

    monkeypatch.setenv("CLOUDFLARE_STT_MODEL", "@cf/custom/whisper")
    custom = get_settings(root=tmp_path)
    assert custom.cloudflare_stt_model == "@cf/custom/whisper"


def test_cloudflare_transcription_request(monkeypatch, tmp_path, settings):
    from dataclasses import replace

    from restaurant_agent.speech import transcribe_audio

    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS fake voice note")
    calls: list[dict[str, Any]] = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"result": {"text": "  Which outlet did best last month?  "}, "success": True, "errors": []}

    def fake_post(url, *, headers, content, timeout):
        calls.append(
            {
                "url": url,
                "headers": headers,
                "body": content,
                "timeout": timeout,
            }
        )
        return FakeResponse()

    monkeypatch.setattr("restaurant_agent.speech.httpx.post", fake_post)
    cf_settings = replace(
        settings,
        stt_provider="auto",
        cloudflare_account_id="acc123",
        cloudflare_api_token="cf-secret-token",
    )
    transcript = transcribe_audio(audio, cf_settings)
    assert transcript == "Which outlet did best last month?"
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == (
        "https://api.cloudflare.com/client/v4/accounts/acc123/ai/run/"
        "@cf/openai/whisper-large-v3-turbo"
    )
    assert call["headers"] == {
        "Authorization": "Bearer cf-secret-token",
        "Content-Type": "audio/ogg",
    }
    assert call["body"] == b"OggS fake voice note"
    assert call["timeout"] == 60.0


def test_cloudflare_transcription_errors(monkeypatch, tmp_path, settings):
    from dataclasses import replace

    from restaurant_agent.speech import transcribe_audio

    audio = tmp_path / "voice.ogg"
    audio.write_bytes(b"OggS fake voice note")
    cf_settings = replace(
        settings,
        stt_provider="cloudflare",
        cloudflare_account_id="acc123",
        cloudflare_api_token="cf-secret-token",
    )

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict[str, Any], text: str = ""):
            self.status_code = status_code
            self._payload = payload
            self.text = text

        def json(self):
            return self._payload

    def respond_http_error(*args, **kwargs):
        return FakeResponse(
            429,
            {"success": False, "errors": [{"code": 3040, "message": "Daily free allocation exhausted"}]},
        )

    monkeypatch.setattr("restaurant_agent.speech.httpx.post", respond_http_error)
    with pytest.raises(RuntimeError, match="HTTP 429.*Daily free allocation exhausted") as excinfo:
        transcribe_audio(audio, cf_settings)
    assert "cf-secret-token" not in str(excinfo.value)

    def respond_success_false(*args, **kwargs):
        return FakeResponse(200, {"success": False, "errors": [{"message": "Invalid audio file"}]})

    monkeypatch.setattr("restaurant_agent.speech.httpx.post", respond_success_false)
    with pytest.raises(RuntimeError, match="Cloudflare transcription failed: Invalid audio file"):
        transcribe_audio(audio, cf_settings)

    missing_creds = replace(settings, stt_provider="cloudflare")
    with pytest.raises(RuntimeError, match="CLOUDFLARE_ACCOUNT_ID"):
        transcribe_audio(audio, missing_creds)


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
