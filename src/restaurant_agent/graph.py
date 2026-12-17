from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from decimal import Decimal, InvalidOperation
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .config import Settings, configure_tracing
from .formatting import format_inr, render_table
from .prompts import build_system_prompt
from .sql import ReadOnlySQL
from .tools import build_langchain_tools
from .views import describe_schema

MONEY_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*(-?[\d,]+(?:\.\d+)?)|(-?[\d,]+(?:\.\d+)?)\s*(?:₹|Rs\.?|INR)",
    re.IGNORECASE,
)
PLAIN_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
TOLERANCE = Decimal("0.02")


class AgentState(TypedDict, total=False):
    chat_id: str
    user_text: str
    messages: Annotated[list[Any], add_messages]
    last_result: dict[str, Any] | None
    last_results: list[dict[str, Any]]
    last_narrative: str
    export_path: str | None
    answer_text: str
    turn_results: list[dict[str, Any]]
    retried: bool
    needs_retry: bool
    verification: dict[str, Any]


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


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


def _create_model(settings: Settings):
    if not settings.llm_configured:
        return None
    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "model_provider": settings.llm_provider,
        "api_key": settings.effective_llm_key,
        "temperature": 0,
    }
    # base_url is an OpenAI-compatible override; native providers (google_genai, groq, ...)
    # build their own endpoints and ignore/reject an OpenAI-style base URL.
    if settings.effective_llm_base_url and settings.llm_provider.strip().lower() == "openai":
        kwargs["base_url"] = settings.effective_llm_base_url
    return init_chat_model(**kwargs)


def _to_decimal(text: Any) -> Decimal | None:
    if text is None:
        return None
    cleaned = str(text).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _numbers_in_rows(rows: list[dict[str, Any]]) -> set[Decimal]:
    values: set[Decimal] = set()
    for row in rows:
        for value in (row or {}).values():
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, (int, float, Decimal)):
                number = _to_decimal(value)
                if number is not None:
                    values.add(number)
            elif isinstance(value, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()):
                number = _to_decimal(value)
                if number is not None:
                    values.add(number)
    return values


def _allowed_amounts(turn_results: list[dict[str, Any]], user_text: str = "") -> set[Decimal]:
    """Figures the model may quote: SQL result values, numbers in the question, and pairwise sums/diffs."""
    base: set[Decimal] = set()
    for item in turn_results:
        result = item.get("result") or {}
        base |= _numbers_in_rows(result.get("rows") or [])
    for token in PLAIN_NUMBER_RE.findall(user_text or ""):
        number = _to_decimal(token)
        if number is not None:
            base.add(number)
    allowed = set(base)
    numbers = sorted(base)
    if len(numbers) <= 400:
        for index, first in enumerate(numbers):
            for second in numbers[index:]:
                allowed.add(abs(first - second))
                allowed.add(abs(first + second))
    return allowed


def _is_allowed(amount: Decimal, allowed: set[Decimal]) -> bool:
    target = abs(amount)
    return any(abs(target - candidate) <= TOLERANCE for candidate in allowed)


def verify_amounts(narrative: str, turn_results: list[dict[str, Any]], user_text: str = "") -> dict[str, Any]:
    """Check every ₹/Rs amount in the drafted answer against SQL tool output."""
    quoted: list[Decimal] = []
    for match in MONEY_RE.finditer(narrative or ""):
        raw = match.group(1) or match.group(2)
        number = _to_decimal(raw)
        if number is not None:
            quoted.append(number)
    allowed = _allowed_amounts(turn_results, user_text)
    unverified: list[str] = []
    for amount in quoted:
        if not _is_allowed(amount, allowed):
            formatted = format_inr(amount)
            if formatted not in unverified:
                unverified.append(formatted)
    return {"checked_amounts": len(quoted), "unverified_amounts": unverified}


def normalise_amounts(
    narrative: str, turn_results: list[dict[str, Any]], user_text: str = ""
) -> tuple[str, list[dict[str, str]]]:
    """Rewrite verified rupee amounts into canonical Indian digit grouping (e.g. ₹1,91,65,031.95).

    Models occasionally mis-group large figures (₹19,16,50,31.95) even when the numeric value is
    right; rewriting from the parsed value makes the displayed digits deterministic.
    """
    allowed = _allowed_amounts(turn_results, user_text)
    changes: list[dict[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        raw = match.group(1) or match.group(2)
        number = _to_decimal(raw)
        if number is None or not _is_allowed(number, allowed):
            return match.group(0)
        canonical = format_inr(number)
        if canonical != match.group(0) and len(changes) < 20:
            changes.append({"from": match.group(0), "to": canonical})
        return canonical

    return MONEY_RE.sub(replace, narrative or ""), changes


def _clean_narrative(text: str) -> str:
    """Remove lightweight markdown emphasis so Telegram plain-text replies stay clean."""
    return text.replace("**", "").replace("__", "").replace("`", "")


def _render_answer(narrative: str, turn_results: list[dict[str, Any]] | None) -> str:
    parts = [narrative.strip()]
    results = list(turn_results or [])
    total = len(results)
    for index, turn_result in enumerate(results, start=1):
        result = turn_result.get("result") or {}
        rows = result.get("rows") or []
        suffix = ", truncated" if result.get("truncated") else ""
        count = result.get("row_count", len(rows))
        parts.append("")
        if total == 1:
            parts.append(f"Supporting data ({count} row(s){suffix}):")
        else:
            parts.append(f"Supporting data {index} of {total} ({count} row(s){suffix}):")
        if rows:
            parts.append(render_table(rows, limit=30))
        else:
            parts.append("No rows returned.")
        parts.append("")
        label = "SQL:" if total == 1 else f"SQL {index}:"
        parts.append(f"{label} {str(turn_result.get('sql') or '').strip()}")
    return "\n".join(parts).strip()


class RestaurantAgent:
    """LangGraph tool-calling agent: LLM -> run_sql/export -> verify -> answer."""

    def __init__(
        self,
        settings: Settings,
        sql: ReadOnlySQL,
        *,
        model=None,
        use_sqlite_checkpointer: bool = True,
    ):
        self.settings = settings
        self.tracing_enabled = configure_tracing(settings)
        self.sql = sql
        self.langchain_tools = build_langchain_tools(sql, settings.export_dir)
        self.tool_map = {tool.name: tool for tool in self.langchain_tools}
        self.model = model if model is not None else _create_model(settings)
        self.bound_model = self.model.bind_tools(self.langchain_tools) if self.model is not None else None
        self.context = sql.data_context()
        self.system_prompt = build_system_prompt(describe_schema(sql.conn), self.context)
        self._checkpointer, self._checkpoint_conn = _build_checkpointer(
            settings, use_sqlite_checkpointer
        )
        self.graph = self._build_graph()

    # ---- graph nodes -------------------------------------------------
    def _agent_node(self, state: AgentState) -> dict[str, Any]:
        history = self._history_for_model(state.get("messages") or [])
        try:
            response = self.bound_model.invoke([SystemMessage(content=self.system_prompt)] + history)
        except Exception as exc:
            response = AIMessage(content=f"I hit an error while calling the language model: {exc}")
        return {"messages": [response], "needs_retry": False}

    def _history_for_model(self, messages: list[Any]) -> list[Any]:
        """Keep previous turns' Q/A text; keep tool calls/results only for the current turn."""
        last_human = -1
        for index, message in enumerate(messages):
            if isinstance(message, HumanMessage):
                last_human = index
        prior = messages[:last_human] if last_human > 0 else []
        current = messages[last_human:] if last_human >= 0 else list(messages)
        kept: list[Any] = []
        for message in prior:
            if getattr(message, "tool_calls", None):
                continue
            if isinstance(message, (HumanMessage, AIMessage)) and _message_text(message.content):
                kept.append(message)
        return kept + current

    def _tools_node(self, state: AgentState) -> dict[str, Any]:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        tool_calls = list(getattr(last, "tool_calls", None) or [])
        out_messages: list[ToolMessage] = []
        updates: dict[str, Any] = {}
        turn_results = list(state.get("turn_results") or [])
        export_path = state.get("export_path")

        for index, call in enumerate(tool_calls):
            name = str(call.get("name") or "")
            args = dict(call.get("args") or {})
            call_id = str(call.get("id") or f"call_{index}")
            tool = self.tool_map.get(name)
            if tool is None:
                content = json.dumps(
                    {"ok": False, "error": f"Unknown tool '{name}'. Use run_sql or export_last_result."}
                )
            else:
                invoke_args = dict(args)
                if name == "export_last_result":
                    export_state = dict(state)
                    if updates.get("last_result"):
                        export_state["last_result"] = updates["last_result"]
                    if turn_results:
                        export_state["last_results"] = [
                            {
                                "question": state.get("user_text") or "",
                                "sql": item.get("sql") or "",
                                **(item.get("result") or {}),
                            }
                            for item in turn_results
                        ]
                    invoke_args["state"] = export_state
                try:
                    raw_output = tool.invoke(invoke_args)
                    content = raw_output if isinstance(raw_output, str) else json.dumps(raw_output, ensure_ascii=False)
                except Exception as exc:
                    content = json.dumps({"ok": False, "error": f"Tool error: {exc}"}, ensure_ascii=False)
            try:
                payload = json.loads(content)
            except Exception:
                payload = {}
            if name == "run_sql" and payload.get("ok"):
                result = {
                    key: payload.get(key)
                    for key in ("columns", "rows", "row_count", "truncated", "max_rows")
                }
                turn_results.append({"sql": str(args.get("query") or ""), "result": result})
                updates["last_result"] = {
                    "question": state.get("user_text") or "",
                    "sql": str(args.get("query") or ""),
                    **result,
                }
            elif name == "export_last_result" and payload.get("ok") and payload.get("path"):
                export_path = payload["path"]
            out_messages.append(ToolMessage(content=content, tool_call_id=call_id, name=name or "tool"))

        updates["messages"] = out_messages
        updates["turn_results"] = turn_results
        if export_path:
            updates["export_path"] = export_path
        return updates

    def _finalize_node(self, state: AgentState) -> dict[str, Any]:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        narrative = _clean_narrative(
            _message_text(getattr(last, "content", ""))
            or "I could not produce an answer for that question. Please try rephrasing it."
        )
        turn_results = state.get("turn_results") or []
        user_text = state.get("user_text") or ""
        verification = verify_amounts(narrative, turn_results, user_text)

        if verification["unverified_amounts"] and not state.get("retried"):
            bad = ", ".join(verification["unverified_amounts"][:8])
            feedback = (
                f"Your draft answer quoted amounts that do not match the SQL tool results: {bad}. "
                "Rewrite the answer using only figures returned by run_sql (run another query if you need a "
                "different calculation). Format rupees with Indian digit grouping and two decimals, e.g. "
                "₹24,20,192.77 (19165031.95 is ₹1,91,65,031.95); do not use lakh/crore, do not round to whole "
                "rupees, do not use markdown formatting, and do not include tables."
            )
            return {
                "needs_retry": True,
                "retried": True,
                "verification": verification,
                # Human (not System) so providers that hoist system turns into a system
                # instruction (e.g. Gemini) still receive a conversation ending in a user turn.
                "messages": [HumanMessage(content=feedback)],
            }

        fallback_used = bool(verification["unverified_amounts"])
        normalized: list[dict[str, str]] = []
        if fallback_used:
            narrative = (
                "I could not verify every amount in the drafted wording against the database, so here are "
                "the exact figures returned by the query:"
            )
        else:
            narrative, normalized = normalise_amounts(narrative, turn_results, user_text)
        verification["fallback_used"] = fallback_used
        verification["normalized_amounts"] = normalized
        updates: dict[str, Any] = {
            "answer_text": _render_answer(narrative, turn_results),
            # An export-only turn must not overwrite the narrative or tables of the last data answer,
            # otherwise a later export would use "Sent the ... as a PDF" as its summary.
            "last_narrative": narrative if turn_results else (state.get("last_narrative") or narrative),
            "needs_retry": False,
            "verification": verification,
        }
        if turn_results:
            updates["last_results"] = [
                {
                    "question": user_text,
                    "sql": item.get("sql") or "",
                    **(item.get("result") or {}),
                }
                for item in turn_results
            ]
        return updates

    # ---- graph wiring ------------------------------------------------
    def _route_after_agent(self, state: AgentState) -> str:
        messages = state.get("messages") or []
        last = messages[-1] if messages else None
        return "tools" if getattr(last, "tool_calls", None) else "finalize"

    def _route_after_finalize(self, state: AgentState) -> str:
        return "agent" if state.get("needs_retry") else END

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("agent", self._agent_node)
        builder.add_node("tools", self._tools_node)
        builder.add_node("finalize", self._finalize_node)
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", self._route_after_agent, {"tools": "tools", "finalize": "finalize"})
        builder.add_edge("tools", "agent")
        builder.add_conditional_edges("finalize", self._route_after_finalize, {"agent": "agent", END: END})
        return builder.compile(checkpointer=self._checkpointer)

    # ---- public API --------------------------------------------------
    async def ask(self, chat_id: str | int, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        limit = self.settings.max_input_chars
        if not text:
            return {
                "answer": "Please include a finance question, e.g. 'Which outlet did best last month?'.",
                "sql": None,
                "columns": [],
                "rows": [],
                "export_path": None,
                "verification": {},
            }
        if len(text) > limit:
            return {
                "answer": (
                    f"Your question is too long ({len(text)} characters). "
                    f"Please keep questions to {limit} characters or fewer and try again."
                ),
                "sql": None,
                "columns": [],
                "rows": [],
                "export_path": None,
                "verification": {},
            }
        if self.bound_model is None:
            return {
                "answer": (
                    "The LLM is not configured, so I cannot interpret questions yet. Set LLM_MODEL and "
                    "OPENAI_API_KEY (or LLM_API_KEY), then restart the bot. The DuckDB views are built and ready."
                ),
                "sql": None,
                "columns": [],
                "rows": [],
                "export_path": None,
                "verification": {},
            }
        initial: AgentState = {
            "chat_id": str(chat_id),
            "user_text": text,
            "messages": [HumanMessage(content=text)],
            "answer_text": "",
            "export_path": None,
            "turn_results": [],
            "retried": False,
            "needs_retry": False,
            "verification": {},
        }
        try:
            # LangChain/LangGraph calls are synchronous; run in a worker thread so async
            # channels (Telegram/FastAPI) stay responsive.
            result = await asyncio.to_thread(
                self.graph.invoke,
                initial,
                {"configurable": {"thread_id": f"sql-agent:{chat_id}"}, "recursion_limit": 30},
            )
        except Exception as exc:
            return {
                "answer": f"I could not complete that request: {exc}",
                "sql": None,
                "columns": [],
                "rows": [],
                "export_path": None,
                "verification": {},
            }
        turn_results = result.get("turn_results") or []
        current = turn_results[-1] if turn_results else None
        current_result = current["result"] if current else {}
        return {
            "answer": result.get("answer_text") or "",
            "sql": current["sql"] if current else None,
            "columns": current_result.get("columns") or [],
            "rows": current_result.get("rows") or [],
            "export_path": result.get("export_path"),
            "verification": result.get("verification") or {},
        }


def build_agent(
    settings: Settings,
    sql: ReadOnlySQL,
    *,
    model=None,
    use_sqlite_checkpointer: bool = True,
) -> RestaurantAgent:
    return RestaurantAgent(settings, sql, model=model, use_sqlite_checkpointer=use_sqlite_checkpointer)
