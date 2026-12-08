"""Mocked unit tests for Neon PostgreSQL engine configuration and session lifecycle."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import database.connection as conn_mod
import database.session as sess_mod
from config import DatabaseConfig
from database import (
    create_db_engine,
    dispose_engine,
    get_engine,
    get_session,
    normalize_neon_database_url,
    session_scope,
)


@pytest.fixture(autouse=True)
def _reset_cached_engine():
    conn_mod._engine = None
    yield
    conn_mod._engine = None


def test_normalize_neon_database_url_enforces_postgres_and_ssl():
    with pytest.raises(ValueError, match="not configured"):
        normalize_neon_database_url("")

    with pytest.raises(ValueError, match="Neon PostgreSQL"):
        normalize_neon_database_url("sqlite:///./local.db")

    normalized = normalize_neon_database_url(
        "postgres://user:secret@ep-demo.neon.tech/neondb"
    )
    assert normalized == (
        "postgresql+psycopg://user:secret@ep-demo.neon.tech/neondb?sslmode=require"
    )

    preserved = normalize_neon_database_url(
        "postgresql+psycopg://user:secret@ep-demo.neon.tech/neondb"
        "?sslmode=verify-full&channel_binding=require"
    )
    assert preserved.startswith("postgresql+psycopg://user:secret@ep-demo.neon.tech/neondb?")
    assert "sslmode=verify-full" in preserved
    assert "channel_binding=require" in preserved


def test_create_get_and_dispose_engine_uses_pool_config(monkeypatch: pytest.MonkeyPatch):
    mock_engine = MagicMock()
    mock_create = MagicMock(return_value=mock_engine)
    monkeypatch.setattr(conn_mod, "create_engine", mock_create)

    cfg = DatabaseConfig(
        database_url="postgresql://neon_user:SecretPw123@ep-demo.neon.tech/neondb",
        echo=True,
        pool_size=7,
        max_overflow=3,
        pool_recycle=180,
    )

    engine = get_engine(cfg)
    assert engine is mock_engine
    assert get_engine(cfg) is mock_engine
    mock_create.assert_called_once_with(
        "postgresql+psycopg://neon_user:SecretPw123@ep-demo.neon.tech/neondb?sslmode=require",
        echo=True,
        pool_pre_ping=True,
        pool_size=7,
        max_overflow=3,
        pool_recycle=180,
    )

    dispose_engine()
    mock_engine.dispose.assert_called_once()
    assert conn_mod._engine is None


def test_create_db_engine_redacts_dsn_password_and_handles_missing_dep(
    monkeypatch: pytest.MonkeyPatch,
):
    cfg = DatabaseConfig(
        database_url="postgresql://neon_user:NeonSecret99@ep-demo.neon.tech/neondb"
    )

    def failing_create(url: str, **_kwargs):
        raise RuntimeError(f"Connection failed for {url}")

    monkeypatch.setattr(conn_mod, "create_engine", failing_create)
    with pytest.raises(RuntimeError) as exc_info:
        create_db_engine(cfg)
    assert "NeonSecret99" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    monkeypatch.setattr(conn_mod, "create_engine", None)
    with pytest.raises(RuntimeError, match="sqlmodel"):
        create_db_engine(cfg)


def test_session_scope_commit_rollback_and_close(monkeypatch: pytest.MonkeyPatch):
    created_sessions = []

    def fake_session_cls(engine):
        s = MagicMock()
        s.bind = engine
        created_sessions.append(s)
        return s

    mock_engine = MagicMock()
    monkeypatch.setattr(sess_mod, "Session", fake_session_cls)

    with session_scope(engine=mock_engine) as s:
        assert s.bind is mock_engine
    s.commit.assert_called_once()
    s.rollback.assert_not_called()
    s.close.assert_called_once()

    with pytest.raises(RuntimeError, match="boom"):
        with session_scope(engine=mock_engine) as s_err:
            raise RuntimeError("boom")
    s_err.commit.assert_not_called()
    s_err.rollback.assert_called_once()
    s_err.close.assert_called_once()


def test_get_session_dependency_lifecycle(monkeypatch: pytest.MonkeyPatch):
    mock_engine = MagicMock()
    mock_session = MagicMock()
    monkeypatch.setattr(sess_mod, "get_engine", lambda: mock_engine)
    monkeypatch.setattr(sess_mod, "Session", MagicMock(return_value=mock_session))

    gen = get_session()
    yielded = next(gen)
    assert yielded is mock_session
    with pytest.raises(StopIteration):
        next(gen)
    mock_session.rollback.assert_not_called()
    mock_session.close.assert_called_once()

    mock_session_err = MagicMock()
    monkeypatch.setattr(sess_mod, "Session", MagicMock(return_value=mock_session_err))
    gen_err = get_session()
    next(gen_err)
    with pytest.raises(ValueError, match="handler failed"):
        gen_err.throw(ValueError("handler failed"))
    mock_session_err.rollback.assert_called_once()
    mock_session_err.close.assert_called_once()
