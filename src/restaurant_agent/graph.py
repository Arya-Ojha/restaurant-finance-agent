from __future__ import annotations

import asyncio
import sqlite3
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .config import Settings
from .db import jsonable
from .exports import export_result
from .formatting import result_to_text
from .intents import Intent, parse_intent
from .tools import FinanceTools, build_langchain_tools


class AgentState(TypedDict, total=False):
    chat_id: str
    user_text: str
    intent: dict[str, Any]
    last_intent: dict[str, Any]
    tool_result: dict[str, Any]
    last_tool_result: dict[str, Any]
    answer_text: str
    export_path: str | None
    export_format: str | None
    error: str | None


def _build_checkpointer(settings: Settings, use_sqlite: bool):
    if use_sqlite:
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver

            settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(settings.checkpoint_path, check_same_thread=False)
            checkpointer = SqliteSaver(conn)
            try:
                checkpointer.setup()
            except Exception:
                pass
            return checkpointer, conn
        except Exception:
            return MemorySaver(), None
    return MemorySaver(), None


class RestaurantAgent:
    def __init__(
        self,
        settings: Settings,
        tools: FinanceTools,
        *,
        use_sqlite_checkpointer: bool = True,
    ):
        self.settings = settings
        self.tools = tools
        self.langchain_tools = build_langchain_tools(tools)
        self._checkpointer, self._checkpoint_conn = _build_checkpointer(
            settings, use_sqlite_checkpointer
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        def parse_intent_node(state: AgentState) -> AgentState:
            context = jsonable(self.tools.data_context())
            intent = parse_intent(
                state.get("user_text", ""),
                state.get("last_intent"),
                context,
                self.settings,
            )
            return {"intent": intent.model_dump(), "export_format": intent.export_format}

        def execute_tool_node(state: AgentState) -> AgentState:
            intent = Intent.model_validate(state.get("intent") or {})
            result: dict[str, Any]
            action = intent.action
            if action == "export":
                result = state.get("last_tool_result") or {
                    "title": "Nothing to export yet",
                    "headline": {"Message": "Ask a finance question first, then ask me to send it as PDF or Word."},
                    "table": [],
                    "basis": "",
                    "caveats": [],
                    "sources": [],
                }
            elif action == "greeting":
                result = {
                    "title": "Hello",
                    "headline": {"Message": "Ask me about sales, aggregator payouts, vendor dues, catering receivables or bank balance."},
                    "table": [],
                    "basis": "",
                    "caveats": [],
                    "sources": [],
                }
            elif action == "help":
                result = {
                    "title": "How to ask",
                    "headline": {
                        "Example 1": "How much did Zomato pay us in October, and does it match our sales?",
                        "Example 2": "Which vendors haven't we paid, and how much do we owe them?",
                        "Example 3": "Which outlet did best last month?",
                        "Bonus": "Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?",
                        "Cash scenario": "Which vendors are overdue, and what happens to cash if we pay them all this week?",
                        "Follow-up": "What about September? / Send that as a PDF.",
                    },
                    "table": [],
                    "basis": "",
                    "caveats": [],
                    "sources": [],
                }
            elif action == "best_outlet":
                result = self.tools.best_outlet(intent.month_label)
            elif action == "aggregator_payout_vs_sales":
                result = self.tools.aggregator_payout_vs_sales(
                    intent.aggregator or "Zomato",
                    intent.month_label,
                    intent.outlet_name,
                )
            elif action == "vendor_aging":
                result = self.tools.vendor_aging(intent.asof_date, intent.overdue_only)
            elif action == "pay_vendors_scenario":
                result = self.tools.pay_vendors_scenario(
                    intent.asof_date,
                    intent.horizon_days,
                    intent.include_all,
                )
            elif action == "catering_receivables":
                result = self.tools.catering_receivables(intent.asof_date)
            elif action == "bank_summary":
                result = self.tools.bank_summary(intent.month_label, intent.asof_date)
            elif action == "cash_reconciliation":
                result = self.tools.cash_reconciliation(intent.month_label, intent.outlet_name)
            else:
                result = self.tools.summarize_sales(
                    intent.month_label,
                    intent.outlet_name,
                    intent.channel,
                )
            result = jsonable(result)
            return {
                "tool_result": result,
                "last_tool_result": result,
                "last_intent": intent.model_dump(),
            }

        def verify_result_node(state: AgentState) -> AgentState:
            result = dict(state.get("tool_result") or {})
            if not result.get("title"):
                result["title"] = "Result"
            if "headline" not in result:
                result["headline"] = {}
            if "sources" not in result:
                result["sources"] = []
            return {"tool_result": result, "last_tool_result": result}

        def compose_answer_node(state: AgentState) -> AgentState:
            return {"answer_text": result_to_text(state.get("tool_result") or {})}

        def export_result_node(state: AgentState) -> AgentState:
            intent = Intent.model_validate(state.get("intent") or {})
            export_format = intent.export_format or state.get("export_format")
            if not export_format:
                return {}
            result = state.get("tool_result") or state.get("last_tool_result")
            if not result:
                return {"error": "Nothing to export"}
            path = export_result(result, export_format, self.settings.export_dir)
            answer = state.get("answer_text", "")
            return {
                "export_path": str(path),
                "answer_text": f"{answer}\n\nExport created: {path.name}",
            }

        builder = StateGraph(AgentState)
        builder.add_node("parse_intent", parse_intent_node)
        builder.add_node("execute_tool", execute_tool_node)
        builder.add_node("verify_result", verify_result_node)
        builder.add_node("compose_answer", compose_answer_node)
        builder.add_node("export_result", export_result_node)
        builder.add_edge(START, "parse_intent")
        builder.add_edge("parse_intent", "execute_tool")
        builder.add_edge("execute_tool", "verify_result")
        builder.add_edge("verify_result", "compose_answer")
        builder.add_edge("compose_answer", "export_result")
        builder.add_edge("export_result", END)
        return builder.compile(checkpointer=self._checkpointer)

    async def ask(self, chat_id: str | int, text: str) -> dict[str, Any]:
        # The finance tools and SqliteSaver are synchronous; run the compiled
        # graph in a worker thread so async channels (Telegram/FastAPI) stay responsive.
        result = await asyncio.to_thread(
            self.graph.invoke,
            {"chat_id": str(chat_id), "user_text": text},
            {"configurable": {"thread_id": str(chat_id)}},
        )
        return {
            "answer": result.get("answer_text", ""),
            "intent": result.get("intent") or {},
            "tool_result": result.get("tool_result") or {},
            "export_path": result.get("export_path"),
        }


def build_agent(
    settings: Settings,
    tools: FinanceTools,
    *,
    use_sqlite_checkpointer: bool = True,
) -> RestaurantAgent:
    return RestaurantAgent(
        settings,
        tools,
        use_sqlite_checkpointer=use_sqlite_checkpointer,
    )
