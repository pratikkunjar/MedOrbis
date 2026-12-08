"""Alembic migration environment configured for OctoChains SQLModel + Neon PostgreSQL."""

from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, pool
from sqlmodel import SQLModel

# Ensure Webapp root is importable regardless of the caller's working directory.
WEBAPP_DIR = Path(__file__).resolve().parents[2]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from config import load_database_config, load_environment, sanitize_error_message  # noqa: E402
from database.connection import normalize_neon_database_url  # noqa: E402
from database.models import (  # noqa: F401, E402
    AnalysisSession,
    ChatMessage,
    MedicalReport,
    SpecialistReport,
    User,
    ValidationResult,
)

# Alembic Config object providing access to values within alembic.ini.
config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = SQLModel.metadata

# Credential-free fallback dialect URL used only when generating offline SQL
# without DATABASE_URL configured.
_OFFLINE_FALLBACK_URL = "postgresql+psycopg://localhost/octochains"


def resolve_migration_database_url(*, allow_offline_fallback: bool = False) -> str:
    """Resolve and normalize the PostgreSQL migration URL from DatabaseConfig."""
    load_environment()
    db_cfg = load_database_config()
    if db_cfg.is_configured():
        return normalize_neon_database_url(db_cfg.database_url)

    ini_url = (config.get_main_option("sqlalchemy.url") or "").strip()
    if ini_url:
        return normalize_neon_database_url(ini_url)

    if allow_offline_fallback:
        return _OFFLINE_FALLBACK_URL

    raise ValueError("DATABASE_URL is not configured.")


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode without connecting to a live database."""
    url = resolve_migration_database_url(allow_offline_fallback=True)
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode using a psycopg PostgreSQL engine."""
    load_environment()
    db_cfg = load_database_config()
    url = resolve_migration_database_url(allow_offline_fallback=False)

    try:
        connectable = create_engine(
            url,
            echo=db_cfg.echo,
            poolclass=pool.NullPool,
            pool_pre_ping=True,
        )
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
                compare_server_default=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    except Exception as exc:
        raise RuntimeError(
            sanitize_error_message(f"Alembic migration failed: {exc}")
        ) from exc


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
