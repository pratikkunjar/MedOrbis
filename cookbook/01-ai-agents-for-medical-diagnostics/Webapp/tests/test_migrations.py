"""Offline Alembic configuration, metadata, and PostgreSQL SQL compilation tests."""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

WEBAPP_DIR = Path(__file__).resolve().parents[1]
ALEMBIC_INI_PATH = WEBAPP_DIR / "database" / "alembic.ini"

if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))


def _make_alembic_config() -> Config:
    return Config(str(ALEMBIC_INI_PATH))


def test_alembic_config_and_revision_tree_are_valid_without_secrets():
    ini_text = ALEMBIC_INI_PATH.read_text(encoding="utf-8")
    assert "sqlalchemy.url =" in ini_text
    assert "postgres://" not in ini_text.lower()
    assert "postgresql://" not in ini_text.lower()

    cfg = _make_alembic_config()
    script_dir = ScriptDirectory.from_config(cfg)
    heads = script_dir.get_heads()
    assert len(heads) == 1

    head_rev = script_dir.get_revision(heads[0])
    assert head_rev is not None
    assert head_rev.down_revision is None
    assert "initial_schema" in head_rev.doc


def test_offline_upgrade_and_downgrade_compile_all_six_tables(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr("config.load_environment", lambda: [])

    upgrade_buf = io.StringIO()
    cfg_up = _make_alembic_config()
    with contextlib.redirect_stdout(upgrade_buf):
        command.upgrade(cfg_up, "head", sql=True)
    upgrade_sql = upgrade_buf.getvalue()

    for table_name in (
        "users",
        "medical_reports",
        "analysis_sessions",
        "specialist_reports",
        "validation_results",
        "chat_messages",
    ):
        assert f"CREATE TABLE {table_name}" in upgrade_sql

    assert "UUID" in upgrade_sql
    assert "JSONB" in upgrade_sql
    assert "ON DELETE CASCADE" in upgrade_sql
    assert "uq_users_auth_provider_email" in upgrade_sql
    assert "uq_users_google_sub" in upgrade_sql
    assert "uq_specialist_reports_session_role" in upgrade_sql
    assert "ix_analysis_sessions_user_created" in upgrade_sql
    assert "ix_validation_results_session_layer" in upgrade_sql
    assert "ix_chat_messages_session_created" in upgrade_sql

    downgrade_buf = io.StringIO()
    cfg_down = _make_alembic_config()
    heads = ScriptDirectory.from_config(cfg_down).get_heads()
    with contextlib.redirect_stdout(downgrade_buf):
        command.downgrade(cfg_down, f"{heads[0]}:base", sql=True)
    downgrade_sql = downgrade_buf.getvalue()

    for table_name in (
        "chat_messages",
        "validation_results",
        "specialist_reports",
        "analysis_sessions",
        "medical_reports",
        "users",
    ):
        assert f"DROP TABLE {table_name}" in downgrade_sql


def test_env_uses_database_config_psycopg_and_redacts_credentials(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    secret = "SecretMigratePw99"
    monkeypatch.setattr("config.load_environment", lambda: [])
    monkeypatch.setenv("DATABASE_URL", f"postgres://neon_user:{secret}@ep-demo.neon.tech/neondb")

    captured_urls: list[str] = []

    def fake_create_engine(url: str, **_kwargs):
        captured_urls.append(url)
        raise RuntimeError(f"Simulated connection failure for {url}")

    monkeypatch.setattr("sqlalchemy.create_engine", fake_create_engine)

    cfg = _make_alembic_config()
    with pytest.raises(RuntimeError) as exc_info:
        command.upgrade(cfg, "head")

    assert len(captured_urls) == 1
    assert captured_urls[0].startswith("postgresql+psycopg://")
    assert "sslmode=require" in captured_urls[0]
    assert secret not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert secret not in caplog.text

    # Offline mode with DATABASE_URL configured must also avoid printing credentials.
    offline_buf = io.StringIO()
    with contextlib.redirect_stdout(offline_buf):
        command.upgrade(_make_alembic_config(), "head", sql=True)
    assert secret not in offline_buf.getvalue()
    assert secret not in caplog.text
