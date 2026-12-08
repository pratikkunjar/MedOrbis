"""Neon PostgreSQL engine configuration using SQLModel/SQLAlchemy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from config import DatabaseConfig, load_database_config, sanitize_error_message

try:
    from sqlmodel import create_engine as _sqlmodel_create_engine
except ImportError:  # pragma: no cover - deferred until sqlmodel is installed
    _sqlmodel_create_engine = None

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine
else:
    Engine = Any

create_engine = _sqlmodel_create_engine
_engine: Optional[Engine] = None

_SUPPORTED_POSTGRES_SCHEMES = (
    "postgresql",
    "postgres",
    "postgresql+psycopg",
    "postgresql+psycopg2",
    "postgresql+asyncpg",
)


def normalize_neon_database_url(database_url: str) -> str:
    """Validate a PostgreSQL DSN and normalize it for psycopg + Neon TLS."""
    raw = (database_url or "").strip()
    if not raw:
        raise ValueError("DATABASE_URL is not configured.")

    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in _SUPPORTED_POSTGRES_SCHEMES:
        raise ValueError(
            "Unsupported database scheme; only Neon PostgreSQL URLs are supported."
        )

    normalized_scheme = "postgresql+psycopg" if scheme in ("postgres", "postgresql") else scheme
    query_params = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query_params.setdefault("sslmode", "require")

    return urlunsplit(
        (
            normalized_scheme,
            parsed.netloc,
            parsed.path,
            urlencode(query_params),
            parsed.fragment,
        )
    )


def create_db_engine(config: Optional[DatabaseConfig] = None) -> Engine:
    """Create a configured SQLModel/PostgreSQL engine for Neon."""
    if create_engine is None:
        raise RuntimeError(
            "sqlmodel and psycopg[binary] must be installed to create a database engine."
        )

    cfg = config or load_database_config()
    normalized_url = normalize_neon_database_url(cfg.database_url)

    try:
        return create_engine(
            normalized_url,
            echo=cfg.echo,
            pool_pre_ping=True,
            pool_size=cfg.pool_size,
            max_overflow=cfg.max_overflow,
            pool_recycle=cfg.pool_recycle,
        )
    except Exception as exc:
        raise RuntimeError(
            sanitize_error_message(f"Failed to initialize PostgreSQL engine: {exc}")
        ) from exc


def get_engine(config: Optional[DatabaseConfig] = None) -> Engine:
    """Return a cached SQLModel engine instance, initializing it lazily."""
    global _engine
    if _engine is None:
        _engine = create_db_engine(config)
    return _engine


def dispose_engine() -> None:
    """Dispose and clear the cached engine instance."""
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None
