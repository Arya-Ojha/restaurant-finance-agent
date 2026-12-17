from __future__ import annotations

from pathlib import Path

from .config import Settings

_local_model = None
_local_model_name: str | None = None


def transcribe_audio(path: Path, settings: Settings) -> str:
    global _local_model, _local_model_name
    if settings.openai_api_key:
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        with open(path, "rb") as audio_file:
            result = client.audio.transcriptions.create(model="whisper-1", file=audio_file)
        text = getattr(result, "text", None)
        if text is None and isinstance(result, dict):
            text = result.get("text", "")
        return str(text or "").strip()

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Voice transcription needs OPENAI_API_KEY for the Whisper API or the optional faster-whisper package."
        ) from exc

    if _local_model is None or _local_model_name != settings.whisper_model:
        _local_model = WhisperModel(settings.whisper_model, device="auto", compute_type="auto")
        _local_model_name = settings.whisper_model
    segments, _info = _local_model.transcribe(str(path))
    return "".join(segment.text for segment in segments).strip()
