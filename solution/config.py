"""Configuration and lightweight .env loader for the ERP support ticket assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODULES_DIR = DATA_DIR / "modules"
DEFAULT_PAST_TICKETS = DATA_DIR / "tickets" / "past_tickets.json"
INDEX_DIR = ROOT_DIR / "data_index"
CACHE_DIR = ROOT_DIR / ".cache"

VALID_MODULES = (
    "finance",
    "inventory",
    "sales",
    "procurement",
    "hr_payroll",
    "other",
)

MODULE_NOTE_IDS = {
    "finance": "MOD-FINANCE",
    "inventory": "MOD-INVENTORY",
    "sales": "MOD-SALES",
    "procurement": "MOD-PROCUREMENT",
    "hr_payroll": "MOD-HR_PAYROLL",
}

ERROR_PREFIX_TO_MODULE = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
    "SYS": "other",
    "SEC": "other",
}


def load_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from .env without overriding real environment variables."""
    path = env_path or (ROOT_DIR / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (value.startswith('"') and value.endswith('"')) or (
            value.startswith("'") and value.endswith("'")
        ):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    gemini_base_url: str
    input_price_per_m: float
    output_price_per_m: float
    embedding_price_per_m: float
    request_timeout_s: float
    max_retries: int
    top_k_tickets: int
    top_k_notes: int
    enable_cache: bool
    enable_embeddings: bool
    candidate_name: str
    index_dir: Path
    cache_dir: Path


def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_embedding_model=os.environ.get(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip(),
        gemini_base_url=os.environ.get(
            "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
        )
        .strip()
        .rstrip("/"),
        input_price_per_m=_env_float("GEMINI_INPUT_PRICE_PER_M", 0.30),
        output_price_per_m=_env_float("GEMINI_OUTPUT_PRICE_PER_M", 2.50),
        embedding_price_per_m=_env_float("GEMINI_EMBEDDING_PRICE_PER_M", 0.15),
        request_timeout_s=_env_float("GEMINI_TIMEOUT_SECONDS", 12.0),
        max_retries=_env_int("GEMINI_MAX_RETRIES", 2),
        top_k_tickets=_env_int("TOP_K_TICKETS", 6),
        top_k_notes=_env_int("TOP_K_NOTES", 2),
        enable_cache=_env_bool("ENABLE_CACHE", True),
        enable_embeddings=_env_bool("ENABLE_EMBEDDINGS", True),
        candidate_name=os.environ.get("CANDIDATE_NAME", "Candidate").strip()
        or "Candidate",
        index_dir=INDEX_DIR,
        cache_dir=CACHE_DIR,
    )
