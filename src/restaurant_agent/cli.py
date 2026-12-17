from __future__ import annotations

import argparse
import asyncio
import sys

from .config import get_settings
from .db import connect_readonly, ensure_database
from .graph import build_agent
from .sql import ReadOnlySQL


async def _ask(agent, chat_id: str, text: str) -> None:
    result = await agent.ask(chat_id, text)
    print(result["answer"])
    if result.get("export_path"):
        print(f"\nExport: {result['export_path']}")


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Ask the restaurant finance agent locally.")
    parser.add_argument("question", nargs="*", help="Question to ask. Omit for interactive mode.")
    parser.add_argument("--chat-id", default="local-demo")
    parser.add_argument("--ingest", action="store_true", help="Force-rebuild the DuckDB database from the workbook")
    args = parser.parse_args()

    settings = get_settings()
    ensure_database(settings, force=args.ingest)
    conn = connect_readonly(settings.duckdb_path)
    try:
        agent = build_agent(settings, ReadOnlySQL(conn, timeout_seconds=settings.sql_timeout_seconds))
        question = " ".join(args.question).strip()
        if question:
            asyncio.run(_ask(agent, args.chat_id, question))
        else:
            print("Restaurant Finance Agent — type a question, or 'exit' to quit.")
            while True:
                try:
                    text = input("\n> ").strip()
                except EOFError:
                    break
                if text.lower() in {"exit", "quit"}:
                    break
                if text:
                    asyncio.run(_ask(agent, args.chat_id, text))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
