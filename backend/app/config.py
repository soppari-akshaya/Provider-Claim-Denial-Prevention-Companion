from pathlib import Path
import os
import secrets
import tempfile
from urllib.parse import urlparse, parse_qs, unquote
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent

ENV_PATH = PROJECT_ROOT / ".env"
BACKEND_ENV_PATH = ROOT / ".env"

# Load local .env files if present (real platform env vars take precedence).
load_dotenv(ENV_PATH)
load_dotenv(BACKEND_ENV_PATH)


def _get_env(*names: str, default: str = "") -> str:
    """Return the first non-empty environment variable, else default."""
    for name in names:
        val = os.getenv(name)
        if val is not None and val != "":
            return val
    return default


def _get_int_env(*names: str, default: int) -> int:
    raw = _get_env(*names, default=str(default)).strip()
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer value for {'/'.join(names)}: {raw!r}"
        ) from exc


def _get_bool_env(*names: str, default: bool) -> bool:
    raw = _get_env(*names, default="").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


# ============================================================
# ENVIRONMENT & SERVER
# ============================================================

IS_PRODUCTION = (
    os.getenv("RENDER", "").strip().lower() == "true"
    or os.getenv("APP_ENV", "").strip().lower() == "production"
)
PORT = _get_int_env("PORT", default=8000)


# ============================================================
# DATABASE (MySQL - supports DB_*, MYSQL_*, and DATABASE_URL)
# ============================================================

DATABASE_URL = _get_env("DATABASE_URL", "MYSQL_URL", default="").strip()

_parsed_host = ""
_parsed_port = None
_parsed_user = ""
_parsed_password = ""
_parsed_name = ""
_parsed_ssl_mode = ""

if DATABASE_URL:
    _u = urlparse(DATABASE_URL)
    if _u.scheme.startswith("mysql"):
        _parsed_host = _u.hostname or ""
        _parsed_port = _u.port
        _parsed_user = unquote(_u.username or "")
        _parsed_password = unquote(_u.password or "")
        _parsed_name = (_u.path or "").lstrip("/")
        _qs = {k.lower(): v[0] for k, v in parse_qs(_u.query).items() if v}
        _parsed_ssl_mode = _qs.get("ssl-mode") or _qs.get("ssl_mode") or ""

# In production (Render), do NOT silently fall back to localhost.
_default_db_host = "" if IS_PRODUCTION else "localhost"

if DATABASE_URL and _parsed_host:
    DB_HOST = _parsed_host
    DB_PORT = int(_parsed_port or 3306)
    DB_USER = _parsed_user or _get_env("DB_USER", "MYSQL_USER", default="root")
    DB_PASSWORD = _parsed_password
    DB_NAME = _parsed_name or _get_env("DB_NAME", "MYSQL_DATABASE", default="provider_claim_system")
else:
    DB_HOST = _get_env("DB_HOST", "MYSQL_HOST", default=_default_db_host)
    DB_PORT = _get_int_env("DB_PORT", "MYSQL_PORT", default=3306)
    DB_USER = _get_env("DB_USER", "MYSQL_USER", default="root")
    DB_PASSWORD = _get_env("DB_PASSWORD", "MYSQL_PASSWORD", default="")
    DB_NAME = _get_env(
        "DB_NAME",
        "MYSQL_DATABASE",
        default="provider_claim_system",
    )

DB_SSL_MODE = _get_env("DB_SSL_MODE", "MYSQL_SSL_MODE", default=_parsed_ssl_mode).upper()
DB_SSL_CA = _get_env("DB_SSL_CA", "MYSQL_SSL_CA", default="").strip().strip('"').strip("'")
DB_SSL_CA_PEM = _get_env("DB_SSL_CA_PEM", default="").strip()

if not DB_SSL_CA and DB_SSL_CA_PEM:
    _ca_path = Path(tempfile.gettempdir()) / "claimguard_db_ca.pem"
    _ca_path.write_text(DB_SSL_CA_PEM.replace("\\n", "\n"), encoding="utf-8")
    DB_SSL_CA = str(_ca_path)

DB_SSL = _get_bool_env("DB_SSL", default=bool(DB_SSL_CA or DB_SSL_MODE in {"REQUIRED", "VERIFY_CA", "VERIFY_IDENTITY"}))
DB_SSL_VERIFY_IDENTITY = _get_bool_env(
    "DB_SSL_VERIFY_IDENTITY",
    default=bool(DB_SSL_CA and DB_SSL_MODE != "REQUIRED"),
)
DB_USE_PURE = _get_bool_env("DB_USE_PURE", default=True)

# Backwards-compatible aliases used across existing modules/scripts
MYSQL_HOST = DB_HOST
MYSQL_PORT = DB_PORT
MYSQL_USER = DB_USER
MYSQL_PASSWORD = DB_PASSWORD
MYSQL_DATABASE = DB_NAME


# ============================================================
# AI / LLM / RAG CONFIGURATION
# ============================================================

XAI_API_KEY = _get_env("XAI_API_KEY", default="").strip()
XAI_BASE_URL = _get_env("XAI_BASE_URL", default="https://api.x.ai/v1").strip().rstrip("/")
XAI_MODEL = _get_env("XAI_MODEL", default="grok-4.7").strip()

OPENAI_API_KEY = _get_env("OPENAI_API_KEY", default="").strip()
OPENAI_BASE_URL = _get_env("OPENAI_BASE_URL", default="https://api.openai.com/v1").strip().rstrip("/")
OPENAI_MODEL = _get_env("OPENAI_MODEL", default="gpt-4o-mini").strip()
OPENAI_EMBED_MODEL = _get_env("OPENAI_EMBED_MODEL", default="text-embedding-3-small").strip()

_explicit_ollama_host = _get_env("OLLAMA_HOST", default="").strip()
OLLAMA_HOST = (_explicit_ollama_host or ("" if IS_PRODUCTION else "http://127.0.0.1:11434")).rstrip("/")
OLLAMA_MODEL = _get_env("OLLAMA_MODEL", default="llama3.2").strip()
OLLAMA_EMBED_MODEL = _get_env("OLLAMA_EMBED_MODEL", default="nomic-embed-text").strip()
OLLAMA_API_KEY = _get_env("OLLAMA_API_KEY", default="").strip()

_default_ai_enabled = bool(XAI_API_KEY or OPENAI_API_KEY or _explicit_ollama_host) if IS_PRODUCTION else True
AI_ENABLED = _get_bool_env("AI_ENABLED", default=_default_ai_enabled)

_requested_provider = _get_env("AI_PROVIDER", default="").strip().lower()
if _requested_provider == "grok":
    _requested_provider = "xai"

if not AI_ENABLED:
    AI_PROVIDER = "disabled"
elif _requested_provider in {"xai", "openai", "ollama", "disabled"}:
    AI_PROVIDER = _requested_provider
elif XAI_API_KEY:
    AI_PROVIDER = "xai"
elif OPENAI_API_KEY:
    AI_PROVIDER = "openai"
elif OLLAMA_HOST:
    AI_PROVIDER = "ollama"
else:
    AI_PROVIDER = "disabled"

RAG_DB = Path(_get_env("RAG_DB_PATH", default=str(PROJECT_ROOT / "rag" / "chroma_db")))
RAG_COLLECTION = _get_env("RAG_COLLECTION", default="insurance_policy").strip()

MODEL_PATH = ROOT / "models" / "denial_risk.joblib"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
SCHEMA_PATH = ROOT / "database" / "schema.sql"

# ============================================================
# SESSION / AUTHENTICATION SECRET
# ============================================================

def _load_auth_secret() -> str:
    env_secret = _get_env("AUTH_SECRET", "SECRET_KEY", default="").strip()
    if env_secret:
        return env_secret
    secret_file = PROJECT_ROOT / ".auth_secret"
    try:
        if secret_file.is_file():
            stored = secret_file.read_text(encoding="utf-8").strip()
            if stored:
                return stored
        generated = secrets.token_hex(32)
        secret_file.write_text(generated, encoding="utf-8")
        return generated
    except OSError:
        return secrets.token_hex(32)


AUTH_SECRET = _load_auth_secret()
AUTH_COOKIE_NAME = "claimguard_session"
AUTH_TOKEN_TTL_SECONDS = _get_int_env("AUTH_TOKEN_TTL_SECONDS", default=86400 * 7)
