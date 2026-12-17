from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

from langchain_core.tools import StructuredTool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, Field

from .exports import export_result
from .sql import ReadOnlySQL, SQLToolError


class RunSQLArgs(BaseModel):
    query: str = Field(description="A single read-only DuckDB SELECT or WITH ... SELECT query.")
    purpose: str = Field(default="", description="Optional one-line note on what this query checks.")


class ExportLastResultArgs(BaseModel):
    export_format: str = Field(description="Output format: 'pdf' or 'word'.")
    title: str | None = Field(
        default=None,
        description="Short document title, e.g. 'Zomato payouts vs sales - Sep 2026'.",
    )


SOURCE_NOTE = (
    "Restaurant chain dummy data Sep-Nov 2026.xlsx -> DuckDB curated views -> guarded read-only SQL."
)


def build_langchain_tools(sql: ReadOnlySQL, export_dir: Path) -> list[StructuredTool]:
    """The two LangChain tools bound to the chat model: one SQL tool plus export."""

    def run_sql(query: str, purpose: str = "") -> str:
        try:
            result = sql.run(query)
        except SQLToolError as exc:
            return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
        return json.dumps({"ok": True, **result}, ensure_ascii=False)

    def export_last_result(
        export_format: str,
        title: str | None = None,
        state: Annotated[dict[str, Any], InjectedState] = None,
    ) -> str:
        state = state or {}
        last_results = [item for item in (state.get("last_results") or []) if item]
        if not last_results:
            last_result = state.get("last_result")
            if last_result:
                last_results = [last_result]
        if not last_results:
            return json.dumps(
                {
                    "ok": False,
                    "error": "There is no previous query result to export. Ask a finance question first.",
                },
                ensure_ascii=False,
            )
        latest = last_results[-1]
        report = {
            "title": title or latest.get("question") or "Finance query result",
            "summary": state.get("last_narrative") or "",
            # Export every table from the last data answer, not just the final query.
            "tables": [
                {"table": item.get("rows") or [], "sql": item.get("sql") or ""}
                for item in last_results
            ],
            "sources": [SOURCE_NOTE],
        }
        try:
            path = export_result(report, export_format, export_dir)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Export failed: {exc}"}, ensure_ascii=False)
        return json.dumps(
            {"ok": True, "path": str(path), "filename": path.name, "format": export_format.lower()},
            ensure_ascii=False,
        )

    run_sql_tool = StructuredTool.from_function(
        run_sql,
        name="run_sql",
        description=(
            "Run one read-only DuckDB SELECT (or WITH ... SELECT) query against the curated views and raw tables. "
            "Returns JSON: {ok, columns, rows, row_count, truncated, max_rows} or {ok: false, error}. "
            "Only one statement per call; results are capped at 100 rows."
        ),
        args_schema=RunSQLArgs,
    )
    export_tool = StructuredTool.from_function(
        export_last_result,
        name="export_last_result",
        description=(
            "Create a PDF or Word document from the most recent SQL query result and the answer already given. "
            "Call this when the user asks to send/export/download the last answer as PDF or Word."
        ),
        args_schema=ExportLastResultArgs,
    )
    return [run_sql_tool, export_tool]
