"""Offline integration tests for DB-backed GET /download_log and POST /chat."""

from __future__ import annotations

import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import List

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import auth as auth_mod  # noqa: E402
import config as cfg_mod  # noqa: E402
import main as main_mod  # noqa: E402
from database.models import ChatMessage, User  # noqa: E402
from database.repositories import (  # noqa: E402
    add_chat_message,
    create_analysis_record,
    create_local_user,
    save_completed_analysis,
    save_failed_analysis,
)
from llm_factory import BaseLLMClient  # noqa: E402
from validation import (  # noqa: E402
    FinalValidationResult,
    OverallQualitySummary,
    SpecialistValidationResult,
)


class _ChatFakeClient(BaseLLMClient):
    def __init__(self, cfg, reply_text: str = "Documented BP is 128/80 mmHg.", on_call=None):
        super().__init__(cfg)
        self._reply_text = reply_text
        self._on_call = on_call

    async def _call_provider(self, _prompt: str) -> str:
        if self._on_call is not None:
            self._on_call()
        return self._reply_text


@pytest.fixture()
def sqlite_db(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg_mod, "load_environment", lambda: [])
    monkeypatch.setattr(main_mod, "load_environment", lambda: [])
    monkeypatch.setattr(auth_mod, "load_environment", lambda: [])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "test-chat-dl-jwt-secret-key-32bytes")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
    for k, v in {
        "GEMINI_AGGREGATOR_API_KEY": "gem-agg-chat-test-key",
        "LLM_MAX_RETRIES": "1",
        "LLM_RETRY_BASE_DELAY": "0.01",
    }.items():
        monkeypatch.setenv(k, v)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    SQLModel.metadata.create_all(engine)

    lifecycle: List[str] = []

    @contextmanager
    def _test_scope():
        lifecycle.append("enter")
        session = Session(engine)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
            lifecycle.append("exit")

    with Session(engine) as db:
        user_a = create_local_user(
            db,
            email="usera@example.com",
            hashed_password=auth_mod.hash_password("UserAPass123!"),
        )
        user_a_id = user_a.id
        token_a, _ = auth_mod.create_access_token(user_a)
    headers_a = {"Authorization": f"Bearer {token_a}"}

    monkeypatch.setattr(main_mod, "session_scope", _test_scope)
    monkeypatch.setattr(auth_mod, "session_scope", _test_scope)
    yield engine, lifecycle, user_a_id, headers_a
    engine.dispose()


def _seed_completed_session(engine, *, user_id: uuid.UUID) -> uuid.UUID:
    sid = uuid.uuid4()
    with Session(engine) as db:
        save_completed_analysis(
            db,
            session_id=sid,
            user_id=user_id,
            original_data="BP 128/80 mmHg; mild exertional dyspnea.",
            filename="clinic_note.txt",
            content_type="text/plain",
            consensus_text="Overall Summary: BP 128/80 mmHg documented; mild exertional dyspnea.",
            traces_text="--- Cardiologist (gemini/gemini-2.5-flash | quality=pass) ---\nBP 128/80 mmHg.",
            compact_chat_context="[Cardiologist] BP 128/80 mmHg documented.\n[Pulmonologist] Mild exertional dyspnea.",
            provider_summary="Cardiologist=gemini:gemini-2.5-flash, MultidisciplinaryTeam=gemini:gemini-2.5-flash",
            aggregator_provider="gemini",
            aggregator_model="gemini-2.5-flash",
            specialist_results=[
                {
                    "role": "Cardiologist",
                    "status": "success",
                    "provider": "gemini",
                    "model": "gemini-2.5-flash",
                    "report_text": "Cardiovascular Findings: BP 128/80 mmHg.",
                    "elapsed_ms": 420,
                }
            ],
            specialist_validations={
                "Cardiologist": SpecialistValidationResult(
                    role="Cardiologist",
                    status="pass",
                    warning_count=0,
                    checked_fields=("required_headings",),
                    word_count=25,
                )
            },
            final_validation=FinalValidationResult(
                status="pass",
                warning_count=0,
                checked_fields=("required_headings",),
                quality_label="Quality-checked (0 warnings)",
            ),
            overall_summary=OverallQualitySummary(
                status="pass",
                warning_count=0,
                failure_count=0,
                issue_count=0,
                specialist_warning_count=0,
                specialist_failure_count=0,
                specialist_issue_count=0,
                final_warning_count=0,
                final_failure_count=0,
                final_issue_count=0,
                quality_label="Quality-checked (0 warnings)",
            ),
        )
    return sid


def test_download_log_reads_completed_session_from_db(sqlite_db):
    engine, _, user_a_id, headers_a = sqlite_db
    sid = _seed_completed_session(engine, user_id=user_a_id)

    client = TestClient(main_mod.app)
    resp = client.get(f"/download_log/{sid}", headers=headers_a)
    assert resp.status_code == 200
    assert f"attachment; filename=octochains_trace_{sid}.txt" in resp.headers["content-disposition"]
    assert "BP 128/80 mmHg; mild exertional dyspnea." in resp.text
    assert "--- Cardiologist (" in resp.text
    assert "Overall Summary: BP 128/80 mmHg documented" in resp.text
    assert "Quality-checked (0 warnings)" in resp.text


def test_download_log_missing_invalid_and_failed_or_running_sessions(sqlite_db):
    engine, lifecycle, user_a_id, headers_a = sqlite_db
    failed_sid = uuid.uuid4()
    running_sid = uuid.uuid4()
    with Session(engine) as db:
        save_failed_analysis(
            db,
            session_id=failed_sid,
            user_id=user_a_id,
            original_data="raw data",
            error_message="All specialists failed",
        )
        create_analysis_record(
            db,
            session_id=running_sid,
            user_id=user_a_id,
            original_data="raw data",
            status="running",
        )

    client = TestClient(main_mod.app)
    lifecycle.clear()

    # Invalid UUID only opens auth DB lookup, never queries analysis tables
    assert client.get("/download_log/not-a-uuid", headers=headers_a).status_code == 404
    assert lifecycle == ["enter", "exit"]

    # Missing UUID, failed session, and running session all return 404
    assert client.get(f"/download_log/{uuid.uuid4()}", headers=headers_a).status_code == 404
    assert client.get(f"/download_log/{failed_sid}", headers=headers_a).status_code == 404
    assert client.get(f"/download_log/{running_sid}", headers=headers_a).status_code == 404


def test_chat_loads_prior_messages_persists_turns_and_closes_db_before_llm(
    sqlite_db,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, lifecycle, user_a_id, headers_a = sqlite_db
    sid = _seed_completed_session(engine, user_id=user_a_id)
    with Session(engine) as db:
        add_chat_message(
            db,
            session_id=sid,
            user_id=user_a_id,
            sender_role="user",
            content="Earlier question",
        )
        add_chat_message(
            db,
            session_id=sid,
            user_id=user_a_id,
            sender_role="assistant",
            content="Earlier answer",
            provider="gemini",
            model="gemini-2.5-flash",
        )

    loaded_prior_counts: List[int] = []
    real_list = main_mod.list_chat_messages

    def spy_list_chat_messages(db_session, session_id, user_id=None):
        msgs = real_list(db_session, session_id, user_id=user_id)
        loaded_prior_counts.append(len(msgs))
        return msgs

    monkeypatch.setattr(main_mod, "list_chat_messages", spy_list_chat_messages)

    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(
            lambda cfg: _ChatFakeClient(
                cfg,
                reply_text="Recorded BP is 128/80 mmHg.",
                on_call=lambda: lifecycle.append("llm:call"),
            )
        ),
    )

    client = TestClient(main_mod.app)
    lifecycle.clear()
    resp = client.post(
        "/chat",
        headers=headers_a,
        data={"session_id": str(sid), "message": "What was my blood pressure?"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"reply": "Recorded BP is 128/80 mmHg."}
    assert loaded_prior_counts == [2]

    # Auth + DB read sessions closed BEFORE LLM call, then short-lived session persists messages AFTER LLM
    assert lifecycle == ["enter", "exit", "enter", "exit", "llm:call", "enter", "exit"]

    with Session(engine) as db:
        messages = list(
            db.exec(
                select(ChatMessage)
                .where(ChatMessage.session_id == sid)
                .order_by(ChatMessage.created_at)
            ).all()
        )
        assert len(messages) == 4
        assert all(m.user_id == user_a_id for m in messages)
        assert messages[2].sender_role == "user"
        assert messages[2].content == "What was my blood pressure?"
        assert messages[3].sender_role == "assistant"
        assert messages[3].content == "Recorded BP is 128/80 mmHg."
        assert messages[3].provider == "gemini"
        assert messages[3].model == cfg_mod.DEFAULT_MODELS["gemini"]


def test_session_ownership_isolation_blocks_other_user_records(
    sqlite_db,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, _, _, headers_a = sqlite_db
    with Session(engine) as db:
        other_user = create_local_user(
            db,
            email="private@example.com",
            hashed_password=auth_mod.hash_password("OtherPass123!"),
        )
        other_user_id = other_user.id

    private_sid = _seed_completed_session(engine, user_id=other_user_id)

    llm_called = False

    def fake_create(cfg):
        nonlocal llm_called
        llm_called = True
        return _ChatFakeClient(cfg)

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    assert client.get(f"/download_log/{private_sid}", headers=headers_a).status_code == 404
    chat_resp = client.post(
        "/chat",
        headers=headers_a,
        data={"session_id": str(private_sid), "message": "Check"},
    )
    assert chat_resp.status_code == 404
    assert llm_called is False


def test_chat_missing_invalid_and_incomplete_session_skips_llm(
    sqlite_db,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, _, user_a_id, headers_a = sqlite_db
    failed_sid = uuid.uuid4()
    with Session(engine) as db:
        save_failed_analysis(
            db,
            session_id=failed_sid,
            user_id=user_a_id,
            original_data="raw",
            error_message="All specialists failed",
        )

    llm_called = False

    def fake_create(cfg):
        nonlocal llm_called
        llm_called = True
        return _ChatFakeClient(cfg)

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    assert client.post("/chat", headers=headers_a, data={"session_id": "invalid-sid", "message": "Hi"}).status_code == 404
    assert client.post("/chat", headers=headers_a, data={"session_id": str(uuid.uuid4()), "message": "Hi"}).status_code == 404
    assert client.post("/chat", headers=headers_a, data={"session_id": str(failed_sid), "message": "Hi"}).status_code == 404
    assert llm_called is False


def test_database_read_and_write_failure_handling_sanitizes_errors(
    sqlite_db,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, _, user_a_id, headers_a = sqlite_db
    sid = _seed_completed_session(engine, user_id=user_a_id)
    secret = "NeonChatSecret77"
    monkeypatch.setenv("DATABASE_URL", f"postgres://neon:{secret}@ep-demo.neon.tech/neondb")

    # 1. Write failure after LLM response must NOT silently return 200
    def broken_add_chat_message(*_args, **_kwargs):
        raise RuntimeError(
            f"Insert failed postgres://neon:{secret}@ep-demo.neon.tech/neondb "
            "[parameters: {'content': 'secret user question'}]"
        )

    monkeypatch.setattr(main_mod, "add_chat_message", broken_add_chat_message)
    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(lambda cfg: _ChatFakeClient(cfg, reply_text="Reply")),
    )

    client = TestClient(main_mod.app)
    write_fail_resp = client.post(
        "/chat",
        headers=headers_a,
        data={"session_id": str(sid), "message": "What is documented?"},
    )
    assert write_fail_resp.status_code == 500
    assert secret not in write_fail_resp.text
    assert "secret user question" not in write_fail_resp.text
    assert "persist chat messages" in write_fail_resp.json()["error"].lower()

    # 2. Read failure on both /download_log and /chat returns 503 with sanitized message
    @contextmanager
    def _broken_scope():
        raise RuntimeError(f"Connect failed postgres://neon:{secret}@ep-demo.neon.tech/neondb")
        yield  # pragma: no cover

    monkeypatch.setattr(main_mod, "session_scope", _broken_scope)

    dl_fail = client.get(f"/download_log/{sid}", headers=headers_a)
    assert dl_fail.status_code == 503
    assert secret not in dl_fail.text
    assert "[REDACTED]" in dl_fail.json()["error"]

    chat_fail = client.post(
        "/chat",
        headers=headers_a,
        data={"session_id": str(sid), "message": "Hello"},
    )
    assert chat_fail.status_code == 503
    assert secret not in chat_fail.text
    assert "[REDACTED]" in chat_fail.json()["error"]
