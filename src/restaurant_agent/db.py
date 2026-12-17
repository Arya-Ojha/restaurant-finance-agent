from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb


def connect_duckdb(path: Path | str, read_only: bool = False, config: dict[str, Any] | None = None):
    if config:
        return duckdb.connect(str(path), read_only=read_only, config=config)
    return duckdb.connect(str(path), read_only=read_only)


def connect_readonly(path: Path | str):
    """Read-only DuckDB connection with file/external access disabled (for LLM SQL)."""
    return connect_duckdb(path, read_only=True, config={"enable_external_access": "false"})


def table_exists(conn, table: str) -> bool:
    row = conn.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
        [table],
    ).fetchone()
    return bool(row and row[0] > 0)


def database_ready(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        conn = connect_readonly(path)
        try:
            ready = table_exists(conn, "daily_sales") and table_exists(conn, "purchase_invoices")
            if not ready:
                return False
            count = conn.execute("SELECT COUNT(*) FROM daily_sales").fetchone()[0]
            if int(count) <= 0:
                return False
            # A stale database built by an older schema must be rebuilt so the curated
            # views the prompt describes actually exist.
            from .views import VIEW_SQL

            views = {
                row[0]
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_type = 'VIEW'"
                ).fetchall()
            }
            return set(VIEW_SQL).issubset(views)
        finally:
            conn.close()
    except Exception:
        return False


def ensure_database(settings, force: bool = False) -> Path:
    from .ingest import ingest_workbook

    if force or not database_ready(settings.duckdb_path):
        ingest_workbook(settings)
    return settings.duckdb_path


def jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value
