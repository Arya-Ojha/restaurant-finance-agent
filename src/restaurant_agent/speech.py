from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from .config import DEFAULT_CLOUDFLARE_STT_MODEL, Settings

CLOUDFLARE_API_BASE = "https://api.cloudflare.com/client/v4"
CLOUDFLARE_TIMEOUT_SECONDS = 60.0
_AUDIO_MIME_TYPES = {
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".webm": "audio/webm",
}
_local_model = None
_local_model_name: str | None = None


def _cloudflare_payload_error(payload: Any) -> str:
    if isinstance(payload, dict):
        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            parts: list[str] = []
            for error in errors[:3]:
                if isinstance(error, dict):
                    parts.append(str(error.get("message") or error.get("code") or error))
                else:
                    parts.append(str(error))
            return "; ".join(parts)[:300]
    return "Cloudflare reported success=false"


def _cloudflare_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip()[:200] or "no error detail"
    return _cloudflare_payload_error(payload) if isinstance(payload, dict) else "unexpected response"


def _extract_cloudflare_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    result = payload.get("result")
    if isinstance(result, dict):
        text = result.get("text")
        if text is None:
            text = result.get("response")
    elif isinstance(result, str):
        text = result
    else:
        text = payload.get("text")
    return str(text or "").strip()


def _transcribe_cloudflare(path: Path, settings: Settings) -> str:
    account_id = (settings.cloudflare_account_id or "").strip()
    api_token = (settings.cloudflare_api_token or "").strip()
    if not account_id or not api_token:
        raise RuntimeError(
            "Cloudflare transcription needs both CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN. "
            "Set them in .env (or set STT_PROVIDER=openai/local)."
        )
    model = (settings.cloudflare_stt_model or DEFAULT_CLOUDFLARE_STT_MODEL).strip()
    url = f"{CLOUDFLARE_API_BASE}/accounts/{account_id}/ai/run/{model}"
    mime_type = _AUDIO_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
    # Workers AI accepts raw audio bytes (multipart/form-data is rejected with HTTP 400).
    content = path.read_bytes()
    response = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_token}", "Content-Type": mime_type},
        content=content,
        timeout=CLOUDFLARE_TIMEOUT_SECONDS,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"Cloudflare transcription failed (HTTP {response.status_code}): "
            f"{_cloudflare_error_detail(response)}"
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Cloudflare transcription returned a non-JSON response.") from exc
    if isinstance(payload, dict) and payload.get("success") is False:
        raise RuntimeError(f"Cloudflare transcription failed: {_cloudflare_payload_error(payload)}")
    return _extract_cloudflare_text(payload)


def transcribe_audio(path: Path, settings: Settings) -> str:
    global _local_model, _local_model_name
    provider = settings.effective_stt_provider
    if provider == "cloudflare":
        return _transcribe_cloudflare(path, settings)
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("STT_PROVIDER=openai requires OPENAI_API_KEY.")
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
            "Voice transcription needs Cloudflare credentials (CLOUDFLARE_ACCOUNT_ID and "
            "CLOUDFLARE_API_TOKEN), OPENAI_API_KEY, or the optional faster-whisper package."
        ) from exc

    if _local_model is None or _local_model_name != settings.whisper_model:
        _local_model = WhisperModel(settings.whisper_model, device="auto", compute_type="auto")
        _local_model_name = settings.whisper_model
    segments, _info = _local_model.transcribe(str(path))
    return "".join(segment.text for segment in segments).strip()
