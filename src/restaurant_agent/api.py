from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .db import connect_readonly, ensure_database
from .formatting import split_message
from .graph import RestaurantAgent, build_agent
from .limits import RateLimiter
from .speech import transcribe_audio
from .sql import ReadOnlySQL


class AskRequest(BaseModel):
    chat_id: str = Field(default="api-demo", min_length=1, max_length=128)
    text: str


class AskResponse(BaseModel):
    answer: str
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    export_path: str | None = None
    verification: dict[str, Any] = Field(default_factory=dict)


def create_app(
    settings: Settings | None = None,
    *,
    agent: RestaurantAgent | None = None,
    sql: ReadOnlySQL | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.agent = agent
        app.state.sql = sql
        app.state._owned_conn = None
        if app.state.agent is None:
            ensure_database(settings)
            conn = connect_readonly(settings.duckdb_path)
            app.state._owned_conn = conn
            app.state.sql = ReadOnlySQL(conn, timeout_seconds=settings.sql_timeout_seconds)
            app.state.agent = build_agent(settings, app.state.sql)
        elif app.state.sql is None:
            app.state.sql = getattr(app.state.agent, "sql", None)
        yield
        if app.state._owned_conn is not None:
            app.state._owned_conn.close()

    app = FastAPI(title="Restaurant Finance Agent", lifespan=lifespan)
    app.state.settings = settings
    app.state.agent = agent
    app.state.sql = sql
    app.state._owned_conn = None
    limiter = RateLimiter(settings.rate_limit_per_minute)
    app.state.rate_limiter = limiter

    def langsmith_status() -> dict[str, Any]:
        return {
            "langsmith_enabled": settings.langsmith_enabled,
            "langsmith_project": settings.langsmith_project if settings.langsmith_enabled else None,
        }

    @app.get("/health")
    async def health() -> dict[str, Any]:
        sql_runner = getattr(app.state, "sql", None)
        if sql_runner is None:
            return {
                "ok": False,
                "database_ready": False,
                "llm_configured": settings.llm_configured,
                "voice_provider": settings.effective_stt_provider,
                "voice_configured": settings.stt_configured,
                **langsmith_status(),
            }
        try:
            rows = sql_runner.conn.execute("SELECT COUNT(*) FROM daily_sales").fetchone()[0]
            views = sql_runner.conn.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_type = 'VIEW'"
            ).fetchone()[0]
            return {
                "ok": True,
                "database_ready": True,
                "daily_sales_rows": int(rows),
                "views": int(views),
                "llm_configured": settings.llm_configured,
                "telegram_configured": bool(settings.telegram_bot_token),
                "voice_provider": settings.effective_stt_provider,
                "voice_configured": settings.stt_configured,
                **langsmith_status(),
            }
        except Exception as exc:
            return {
                "ok": False,
                "database_ready": False,
                "error": str(exc),
                "llm_configured": settings.llm_configured,
                **langsmith_status(),
            }

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest) -> AskResponse:
        agent_obj = getattr(app.state, "agent", None)
        if agent_obj is None:
            raise HTTPException(status_code=503, detail="Agent is not initialised")
        question = payload.text.strip()
        if not question:
            raise HTTPException(status_code=422, detail="text must not be empty")
        if len(question) > settings.max_input_chars:
            raise HTTPException(
                status_code=422,
                detail=f"text must be at most {settings.max_input_chars} characters",
            )
        if not limiter.allow(payload.chat_id):
            raise HTTPException(
                status_code=429,
                detail="Too many questions for this chat. Please wait a minute and try again.",
            )
        result = await agent_obj.ask(payload.chat_id, question)
        return AskResponse(**result)

    @app.get("/exports/{filename}")
    async def download_export(filename: str) -> FileResponse:
        export_dir = settings.export_dir.resolve()
        if Path(filename).name != filename or Path(filename).suffix.lower() not in {".pdf", ".docx"}:
            raise HTTPException(status_code=404, detail="Export not found")
        path = (export_dir / filename).resolve()
        if path.parent != export_dir or not path.is_file():
            raise HTTPException(status_code=404, detail="Export not found")
        media_type = (
            "application/pdf"
            if path.suffix.lower() == ".pdf"
            else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        return FileResponse(path, media_type=media_type, filename=path.name)

    @app.post("/telegram/webhook")
    async def telegram_webhook(
        request: Request,
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if settings.telegram_webhook_secret and x_telegram_bot_api_secret_token != settings.telegram_webhook_secret:
            raise HTTPException(status_code=401, detail="Invalid Telegram webhook secret")
        if not settings.telegram_bot_token:
            raise HTTPException(status_code=503, detail="TELEGRAM_BOT_TOKEN is not set")
        agent_obj = getattr(app.state, "agent", None)
        if agent_obj is None:
            raise HTTPException(status_code=503, detail="Agent is not initialised")

        update = await request.json()
        message = update.get("message") or {}
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        if chat_id is None:
            return {"ok": True, "ignored": True}
        if not limiter.allow(f"telegram:{chat_id}"):
            return {"ok": True, "throttled": True}

        text = (message.get("text") or "").strip()
        transcript_prefix = ""
        voice = message.get("voice") or message.get("audio")
        if voice and voice.get("file_id"):
            from telegram import Bot

            bot = Bot(settings.telegram_bot_token)
            telegram_file = await bot.get_file(voice["file_id"])
            suffix = ".ogg"
            mime = str(voice.get("mime_type") or "")
            if "mpeg" in mime:
                suffix = ".mp3"
            elif "wav" in mime:
                suffix = ".wav"
            tmp = NamedTemporaryFile(delete=False, suffix=suffix)
            tmp_path = Path(tmp.name)
            tmp.close()
            try:
                await telegram_file.download_to_drive(custom_path=str(tmp_path))
                text = await asyncio.to_thread(transcribe_audio, tmp_path, settings)
                transcript_prefix = f"Transcript: {text}\n\n" if text else ""
            finally:
                tmp_path.unlink(missing_ok=True)

        if not text:
            return {"ok": True, "ignored": True}

        result = await agent_obj.ask(str(chat_id), text)
        from telegram import Bot

        bot = Bot(settings.telegram_bot_token)
        answer = transcript_prefix + result.get("answer", "")
        for chunk in split_message(answer):
            await bot.send_message(chat_id=chat_id, text=chunk)
        export_path = result.get("export_path")
        if export_path and Path(export_path).exists():
            await bot.send_document(
                chat_id=chat_id,
                document=Path(export_path).read_bytes(),
                filename=Path(export_path).name,
            )
        return {"ok": True}

    return app


app = create_app()
