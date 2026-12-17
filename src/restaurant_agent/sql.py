from __future__ import annotations

import re
import threading
from decimal import Decimal
from typing import Any

from .db import jsonable

DEFAULT_MAX_ROWS = 100
DEFAULT_TIMEOUT_SECONDS = 5.0


class SQLToolError(Exception):
    """Raised when an LLM-written query is rejected or fails to execute."""


# Functions/keywords that could read files, leak environment values or mutate state.
# (The connection is already read-only with external access disabled; this is a second layer.)
_BLOCKED = re.compile(
    r"\b("
    r"attach|detach|copy|install|load|pragma|call|execute|export|import|set|reset|"
    r"vacuum|checkpoint|grant|revoke|create|insert|update|delete|merge|drop|alter|truncate|"
    r"read_csv|read_csv_auto|read_single_csv_file|read_parquet|read_single_parquet_file|"
    r"read_json|read_json_auto|read_json_objects|read_json_objects_auto|"
    r"read_ndjson|read_ndjson_auto|read_ndjson_objects|read_single_json_file|"
    r"read_text|read_blob|read_xlsx|read_duckdb|glob|sniff_csv|"
    r"parquet_scan|parquet_schema|parquet_metadata|parquet_file_metadata|parquet_full_metadata|"
    r"parquet_kv_metadata|parquet_bloom_probe|parquet_page_index|"
    r"csv_scan|json_scan|sqlite_scan|postgres_scan|mysql_scan|iceberg_scan|delta_scan|"
    r"arrow_scan|pandas_scan|python_arrow_scan|copy_database|import_database|"
    r"getenv|current_setting|which_secret|duckdb_\w+"
    r")\b",
    re.IGNORECASE,
)


def _strip_string_literals(text: str) -> str:
    """Replace single-quoted SQL literals with '' and flag unterminated literals."""
    out: list[str] = []
    i = 0
    in_string = False
    while i < len(text):
        ch = text[i]
        if in_string:
            if ch == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    i += 2
                    continue
                in_string = False
                out.append("''")
            i += 1
            continue
        if ch == "'":
            in_string = True
            i += 1
            continue
        out.append(ch)
        i += 1
    if in_string:
        raise SQLToolError("Unterminated string literal in query.")
    return "".join(out)


def validate_sql(sql: str) -> str:
    if not isinstance(sql, str):
        raise SQLToolError("Query must be a string.")
    text = sql.strip()
    while text.endswith(";"):
        text = text[:-1].rstrip()
    if not text:
        raise SQLToolError("The query is empty.")
    without_literals = _strip_string_literals(text)
    if "--" in without_literals or "/*" in without_literals or "*/" in without_literals:
        raise SQLToolError("SQL comments are not allowed.")
    if ";" in without_literals:
        raise SQLToolError("Only a single SQL statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", without_literals, re.IGNORECASE):
        raise SQLToolError("Only read-only SELECT (or WITH ... SELECT) queries are allowed.")
    blocked = _BLOCKED.search(without_literals)
    if blocked:
        raise SQLToolError(f"Keyword or function not allowed in read-only queries: {blocked.group(0)}")
    return text


class ReadOnlySQL:
    """Runs one guarded SELECT at a time against the read-only DuckDB connection.

    Queries run on a short-lived cursor under a lock (the shared connection must not be used
    concurrently) and are interrupted if they exceed ``timeout_seconds``.
    """

    def __init__(
        self,
        conn,
        *,
        max_rows: int = DEFAULT_MAX_ROWS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ):
        self.conn = conn
        self.max_rows = max_rows
        self.timeout_seconds = float(timeout_seconds) if timeout_seconds and timeout_seconds > 0 else 0.0
        self._lock = threading.Lock()

    def run(self, sql: str) -> dict[str, Any]:
        text = validate_sql(sql)
        wrapped = f"SELECT * FROM ({text}) AS _sql_tool_result LIMIT {self.max_rows + 1}"
        with self._lock:
            cursor = self.conn.cursor()
            timed_out = threading.Event()
            timer: threading.Timer | None = None
            if self.timeout_seconds > 0:
                def _interrupt() -> None:
                    timed_out.set()
                    try:
                        cursor.interrupt()
                    except Exception:
                        pass

                timer = threading.Timer(self.timeout_seconds, _interrupt)
                timer.daemon = True
                timer.start()
            try:
                cursor.execute(wrapped)
                columns = [description[0] for description in (cursor.description or [])]
                raw_rows = cursor.fetchall()
            except Exception as exc:  # DuckDB Parser/Binder/Conversion errors -> back to the model
                if timed_out.is_set() or "Interrupted" in str(exc):
                    raise SQLToolError(
                        f"SQL query timed out after {self.timeout_seconds:g}s. "
                        "Simplify the query or aggregate in SQL."
                    ) from exc
                raise SQLToolError(f"SQL error: {exc}") from exc
            finally:
                if timer is not None:
                    timer.cancel()
                try:
                    cursor.close()
                except Exception:
                    pass
        truncated = len(raw_rows) > self.max_rows
        rows: list[dict[str, Any]] = []
        for raw in raw_rows[: self.max_rows]:
            rows.append({column: jsonable(value) for column, value in zip(columns, raw)})
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "max_rows": self.max_rows,
        }

    def data_context(self) -> dict[str, Any]:
        with self._lock:
            min_date, max_date, _count = self.conn.execute(
                "SELECT MIN(sale_date), MAX(sale_date), COUNT(*) FROM daily_sales"
            ).fetchone()
            months = [
                row[0]
                for row in self.conn.execute(
                    "SELECT month_label FROM daily_sales GROUP BY month_label ORDER BY MIN(sale_date)"
                ).fetchall()
            ]
            bank_row = self.conn.execute(
                "SELECT txn_date, balance FROM bank_statement ORDER BY source_row DESC LIMIT 1"
            ).fetchone()
            outlets = [
                row[0]
                for row in self.conn.execute(
                    "SELECT outlet_name FROM outlets WHERE outlet_code LIKE 'BLR%' ORDER BY outlet_code"
                ).fetchall()
            ]
            channels = [
                row[0]
                for row in self.conn.execute(
                    "SELECT DISTINCT channel FROM daily_sales ORDER BY channel"
                ).fetchall()
            ]
            aggregators = [
                row[0]
                for row in self.conn.execute(
                    "SELECT DISTINCT aggregator FROM aggregator_payouts ORDER BY aggregator"
                ).fetchall()
            ]
        return {
            "sale_date_range": [jsonable(min_date), jsonable(max_date)],
            "months_available": months,
            "latest_month_label": months[-1] if months else None,
            "latest_bank_date": jsonable(bank_row[0]) if bank_row else None,
            "latest_bank_balance": float(bank_row[1]) if bank_row and bank_row[1] is not None else None,
            "outlets": outlets,
            "channels": channels,
            "aggregators": aggregators,
        }
