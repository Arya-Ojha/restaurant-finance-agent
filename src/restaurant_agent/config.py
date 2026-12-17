from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CLOUDFLARE_STT_MODEL = "@cf/openai/whisper-large-v3-turbo"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _find_workbook(root: Path) -> Path:
    preferred = root / "Restaurant chain dummy data Sep-Nov 2026.xlsx"
    if preferred.exists():
        return preferred
    candidates = sorted(root.glob("*.xlsx")) + sorted((root / "data").glob("*.xlsx"))
    candidates = [p for p in candidates if not p.name.startswith("~$")]
    if not candidates:
        raise FileNotFoundError(f"No .xlsx workbook found under {root} or {root / 'data'}")
    return candidates[0]


@dataclass(frozen=True)
class Settings:
    root: Path
    data_path: Path
    duckdb_path: Path
    checkpoint_path: Path
    export_dir: Path
    llm_model: str | None = None
    llm_provider: str = "openai"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    openai_api_key: str | None = None
    telegram_bot_token: str | None = None
    telegram_webhook_secret: str | None = None
    stt_provider: str = "auto"
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    cloudflare_stt_model: str = DEFAULT_CLOUDFLARE_STT_MODEL
    whisper_model: str = "base"
    langsmith_tracing: bool = False
    langsmith_api_key: str | None = None
    langsmith_project: str = "restaurant-finance-agent"
    langsmith_endpoint: str | None = None
    max_input_chars: int = 2000
    sql_timeout_seconds: float = 5.0
    rate_limit_per_minute: int = 20

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_model and (self.llm_api_key or self.openai_api_key))

    @property
    def effective_llm_key(self) -> str | None:
        return self.llm_api_key or self.openai_api_key

    @property
    def effective_llm_base_url(self) -> str | None:
        value = (self.llm_base_url or "").strip()
        return value or None

    @property
    def langsmith_enabled(self) -> bool:
        return bool(self.langsmith_tracing and self.langsmith_api_key)

    @property
    def effective_stt_provider(self) -> str:
        requested = (self.stt_provider or "auto").strip().lower()
        if requested in {"cloudflare", "openai", "local"}:
            return requested
        if self.cloudflare_account_id and self.cloudflare_api_token:
            return "cloudflare"
        if self.openai_api_key:
            return "openai"
        return "local"

    @property
    def stt_configured(self) -> bool:
        provider = self.effective_stt_provider
        if provider == "cloudflare":
            return bool(self.cloudflare_account_id and self.cloudflare_api_token)
        if provider == "openai":
            return bool(self.openai_api_key)
        return importlib.util.find_spec("faster_whisper") is not None


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value >= minimum else default


def _env_float(name: str, default: float, minimum: float = 0.0, strict: bool = False) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    if strict and value <= minimum:
        return default
    return value if value >= minimum else default


def configure_tracing(settings: Settings) -> bool:
    """Export canonical LANGSMITH_* env vars so LangChain/LangGraph runs are traced.

    LangSmith tracing is opt-in: it is enabled only when tracing is switched on AND an API key
    is present. When disabled we explicitly set LANGSMITH_TRACING=false so a dangling
    LANGSMITH_TRACING=true without a key does not cause failed trace uploads.
    """
    if settings.langsmith_enabled:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key or ""
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        if settings.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
        return True
    os.environ["LANGSMITH_TRACING"] = "false"
    return False


def _load_dotenv(path: Path) -> None:
    """Populate os.environ from a simple KEY=VALUE .env file without overriding real env vars."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def get_settings(root: Path | None = None) -> Settings:
    root = Path(root).resolve() if root else repo_root()
    _load_dotenv(root / ".env")
    data_path_env = os.getenv("DATA_PATH")
    data_path = Path(data_path_env) if data_path_env else _find_workbook(root)
    if not data_path.is_absolute():
        data_path = root / data_path

    duckdb_path = Path(os.getenv("DUCKDB_PATH", str(root / "data" / "restaurant.duckdb")))
    checkpoint_path = Path(os.getenv("CHECKPOINT_PATH", str(root / "data" / "checkpoints.sqlite")))
    export_dir = Path(os.getenv("EXPORT_DIR", str(root / "exports")))
    for path in (duckdb_path.parent, checkpoint_path.parent, export_dir):
        path.mkdir(parents=True, exist_ok=True)

    langsmith_tracing_raw = (
        os.getenv("LANGSMITH_TRACING")
        or os.getenv("LANGSMITH_TRACING_V2")
        or os.getenv("LANGCHAIN_TRACING_V2")
        or os.getenv("LANGCHAIN_TRACING")
    )
    langsmith_api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or None
    langsmith_project = (
        os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "restaurant-finance-agent"
    )
    langsmith_endpoint = os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT") or None

    return Settings(
        root=root,
        data_path=data_path,
        duckdb_path=duckdb_path,
        checkpoint_path=checkpoint_path,
        export_dir=export_dir,
        llm_model=os.getenv("LLM_MODEL") or None,
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
        llm_base_url=os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None,
        llm_api_key=os.getenv("LLM_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
        telegram_webhook_secret=os.getenv("TELEGRAM_WEBHOOK_SECRET") or None,
        stt_provider=os.getenv("STT_PROVIDER", "auto"),
        cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID") or None,
        cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN") or None,
        cloudflare_stt_model=os.getenv("CLOUDFLARE_STT_MODEL") or DEFAULT_CLOUDFLARE_STT_MODEL,
        whisper_model=os.getenv("WHISPER_MODEL", "base"),
        langsmith_tracing=_truthy(langsmith_tracing_raw),
        langsmith_api_key=langsmith_api_key,
        langsmith_project=langsmith_project,
        langsmith_endpoint=langsmith_endpoint,
        max_input_chars=_env_int("MAX_INPUT_CHARS", 2000, minimum=1),
        sql_timeout_seconds=_env_float("SQL_TIMEOUT_SECONDS", 5.0, minimum=0.0, strict=True),
        rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", 20, minimum=0),
    )
