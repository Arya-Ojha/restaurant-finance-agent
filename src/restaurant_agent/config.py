from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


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
    llm_api_key: str | None = None
    openai_api_key: str | None = None
    telegram_bot_token: str | None = None
    telegram_webhook_secret: str | None = None
    whisper_model: str = "base"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_model and (self.llm_api_key or self.openai_api_key))

    @property
    def effective_llm_key(self) -> str | None:
        return self.llm_api_key or self.openai_api_key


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

    return Settings(
        root=root,
        data_path=data_path,
        duckdb_path=duckdb_path,
        checkpoint_path=checkpoint_path,
        export_dir=export_dir,
        llm_model=os.getenv("LLM_MODEL") or None,
        llm_provider=os.getenv("LLM_PROVIDER", "openai"),
        llm_api_key=os.getenv("LLM_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
        telegram_webhook_secret=os.getenv("TELEGRAM_WEBHOOK_SECRET") or None,
        whisper_model=os.getenv("WHISPER_MODEL", "base"),
    )
