from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import NamedTemporaryFile

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from .config import Settings, get_settings
from .db import connect_readonly, ensure_database
from .formatting import split_message
from .graph import RestaurantAgent, build_agent
from .limits import RateLimiter
from .speech import transcribe_audio
from .sql import ReadOnlySQL

THROTTLE_REPLY = "I'm getting a lot of questions right now. Please wait a minute and try again."

HELP_TEXT = (
    "Ask me about outlet sales, Swiggy/Zomato payouts, vendor dues, catering receivables or bank balance.\n"
    "Examples:\n"
    "- How much did Zomato pay us in October, and does it match our sales?\n"
    "- Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?\n"
    "- Which vendors haven't we paid, and how much do we owe them?\n"
    "- Which vendors are overdue, and what happens to cash if we pay them all this week?\n"
    "- Which outlet did best last month?\n"
    "Follow-ups work too: 'What about September?' or 'Send that as a PDF.'"
)


async def _send_result(update: Update, result: dict) -> None:
    if not update.message:
        return
    for chunk in split_message(result.get("answer", "")):
        await update.message.reply_text(chunk)
    export_path = result.get("export_path")
    if export_path and Path(export_path).exists():
        await update.message.reply_document(
            document=Path(export_path).read_bytes(),
            filename=Path(export_path).name,
        )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Hi — ask me about outlet sales, Swiggy/Zomato payouts, vendor dues, catering receivables or bank balance. "
        "You can type or send a voice note. Try: 'How much did Zomato pay us in October?'\n"
        "Use /help for examples."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(HELP_TEXT)


def _throttled(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    limiter: RateLimiter | None = context.application.bot_data.get("rate_limiter")
    if limiter is not None and update.effective_chat is not None:
        if not limiter.allow(str(update.effective_chat.id)):
            return True
    return False


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return
    if _throttled(update, context):
        await update.message.reply_text(THROTTLE_REPLY)
        return
    agent: RestaurantAgent = context.application.bot_data["agent"]
    result = await agent.ask(update.effective_chat.id, update.message.text)
    await _send_result(update, result)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    if _throttled(update, context):
        await update.message.reply_text(THROTTLE_REPLY)
        return
    settings: Settings = context.application.bot_data["settings"]
    agent: RestaurantAgent = context.application.bot_data["agent"]
    voice = update.message.voice or update.message.audio
    if not voice:
        return
    telegram_file = await context.bot.get_file(voice.file_id)
    suffix = ".ogg"
    if update.message.audio and update.message.audio.mime_type:
        if "mpeg" in update.message.audio.mime_type:
            suffix = ".mp3"
        elif "wav" in update.message.audio.mime_type:
            suffix = ".wav"
    tmp = NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        await telegram_file.download_to_drive(custom_path=str(tmp_path))
        transcript = await asyncio.to_thread(transcribe_audio, tmp_path, settings)
        if not transcript:
            await update.message.reply_text("I couldn't transcribe that voice note. Please type the question.")
            return
        result = await agent.ask(update.effective_chat.id, transcript)
        await update.message.reply_text(f"Transcript: {transcript}")
        await _send_result(update, result)
    except Exception as exc:
        await update.message.reply_text(f"I couldn't process that voice note: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)


def build_application(settings: Settings, agent: RestaurantAgent) -> Application:
    if not settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
    application = Application.builder().token(settings.telegram_bot_token).build()
    application.bot_data["settings"] = settings
    application.bot_data["agent"] = agent
    application.bot_data["rate_limiter"] = RateLimiter(settings.rate_limit_per_minute)
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    application.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, handle_voice))
    return application


def run_polling(settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    ensure_database(settings)
    conn = connect_readonly(settings.duckdb_path)
    try:
        sql = ReadOnlySQL(conn, timeout_seconds=settings.sql_timeout_seconds)
        agent = build_agent(settings, sql)
        application = build_application(settings, agent)
        application.run_polling()
    finally:
        conn.close()


def main() -> None:
    run_polling()


if __name__ == "__main__":
    main()
