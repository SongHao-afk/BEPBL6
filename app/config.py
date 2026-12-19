"""Environment-based configuration. Loads optional .env in project directory."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"true", "1", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    models_dir: Path = ROOT / "models" / "xaiv7"  # also models/xaiv6, models/xaiv8, models/xaiv5
    device: str = "auto"
    enable_browser: bool = True
    enable_requests: bool = True
    navigation_timeout_ms: int = 20000
    requests_timeout_s: int = 12
    max_pending_scans: int = 8
    job_ttl_seconds: int = 3600
    api_key: str = ""
    cors_origins: tuple[str, ...] = ()
    brand_lookup_enabled: bool = False
    brand_lookup_base_url: str = ""
    brand_lookup_api_path: str = ""
    brand_lookup_timeout_seconds: float = 180
    brand_lookup_http_timeout_seconds: float = 15
    brand_lookup_cache_ttl_seconds: int = 86400
    # Brand Knowledge Base folder (brands/, index.json, proposals/); None = no BKB. See tools/import_bkb.py.
    bkb_dir: Path | None = None
    # Admin of the web app (BKB review). Only the PBKDF2 hash of the password is kept: python -m app.admin
    admin_username: str = "admin"
    admin_password_hash: str = field(
        default="pbkdf2_sha256$600000$wv++o25HQam6E3yfkzTgEA==$12rjAUEIAZ/HvL1dbH1X54H6XQamSkXCxjLYNW9iOJU=", repr=False)
    admin_token_secret: str = field(default="", repr=False)  # empty = a random one per process
    admin_session_seconds: int = 8 * 3600
    # Google Apps Script web app that stores each finished scan in a Drive folder (tools/drive_archive.gs).
    drive_archive_url: str = field(default="", repr=False)
    drive_archive_token: str = field(default="", repr=False)
    drive_archive_timeout_seconds: float = 60
    rag_explain_url: str = ""  # RAGCLAUDE demo server, e.g. http://127.0.0.1:8001; empty = no explanation
    rag_explain_timeout_seconds: float = 240
    # Same value as RAG_API_KEY on the RAG machine; needed when RAG runs on another machine.
    rag_explain_api_key: str = field(default="", repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        folder = Path(os.getenv("MODELS_DIR", "models/xaiv7"))
        if not folder.is_absolute():
            folder = ROOT / folder
        bkb_dir = Path(os.getenv("BKB_DIR", "data/bkb").strip() or "data/bkb")
        if not bkb_dir.is_absolute():
            bkb_dir = ROOT / bkb_dir
        return cls(
            bkb_dir=bkb_dir,
            models_dir=folder,
            device=os.getenv("UPIG_DEVICE", "auto"),
            enable_browser=_bool("ENABLE_BROWSER", True),
            enable_requests=_bool("ENABLE_REQUESTS", True),
            navigation_timeout_ms=max(1000, int(os.getenv("NAVIGATION_TIMEOUT_MS", 20000))),
            requests_timeout_s=max(2, int(os.getenv("REQUESTS_TIMEOUT_S", 12))),
            max_pending_scans=max(1, int(os.getenv("MAX_PENDING_SCANS", 8))),
            job_ttl_seconds=max(60, int(os.getenv("JOB_TTL_SECONDS", 3600))),
            api_key=os.getenv("API_KEY", ""),
            cors_origins=tuple(s.strip() for s in os.getenv("CORS_ORIGINS", "").split(",") if s.strip()),
            brand_lookup_enabled=_bool("BRAND_LOOKUP_ENABLED", False),
            brand_lookup_base_url=os.getenv("BRAND_LOOKUP_BASE_URL", "").strip(),
            brand_lookup_api_path=os.getenv("BRAND_LOOKUP_API_PATH", "").strip(),
            brand_lookup_timeout_seconds=max(.1, float(os.getenv("BRAND_LOOKUP_TIMEOUT_SECONDS", 180))),
            brand_lookup_http_timeout_seconds=max(.1, float(os.getenv("BRAND_LOOKUP_HTTP_TIMEOUT_SECONDS", 15))),
            brand_lookup_cache_ttl_seconds=max(0, int(os.getenv("BRAND_LOOKUP_CACHE_TTL_SECONDS", 86400))),
            admin_username=os.getenv("ADMIN_USERNAME", cls.admin_username).strip(),
            admin_password_hash=os.getenv("ADMIN_PASSWORD_HASH", "").strip() or cls.admin_password_hash,
            admin_token_secret=os.getenv("ADMIN_TOKEN_SECRET", "").strip(),
            admin_session_seconds=max(60, int(os.getenv("ADMIN_SESSION_SECONDS", 8 * 3600))),
            drive_archive_url=os.getenv("DRIVE_ARCHIVE_URL", "").strip(),
            drive_archive_token=os.getenv("DRIVE_ARCHIVE_TOKEN", "").strip(),
            drive_archive_timeout_seconds=max(5.0, float(os.getenv("DRIVE_ARCHIVE_TIMEOUT_SECONDS", 60))),
            rag_explain_url=os.getenv("RAG_EXPLAIN_URL", "").strip(),
            rag_explain_timeout_seconds=max(5.0, float(os.getenv("RAG_EXPLAIN_TIMEOUT_SECONDS", 240))),
            rag_explain_api_key=os.getenv("RAG_EXPLAIN_API_KEY", "").strip(),
        )
