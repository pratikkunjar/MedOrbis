"""Offline unit tests for database.repositories using an in-memory SQLite DB."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine, select

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from database.models import (  # noqa: E402
    AnalysisSession,
    ChatMessage,
    MedicalReport,
    SpecialistReport,
    User,
    ValidationResult,
)
from database.repositories import (  # noqa: E402
    add_chat_message,
    create_analysis_record,
    get_or_create_system_user,
    get_session_context,
    list_chat_messages,
    save_completed_analysis,
    save_failed_analysis,
)
from validation import FinalValidationResult, OverallQualitySummary, SpecialistValidationResult, ValidationIssue  # noqa: E402


@pytest.fixture()
def db_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


def test_get_or_create_system_user_is_idempotent(db_session: Session):
    first = get_or_create_system_user(db_session)
    second = get_or_create_system_user(db_session)

    assert first.id == second.id
    assert first.auth_provider == "system"
    assert first.email == "system@octochains.local"
    assert first.hashed_password is None

    users = list(db_session.exec(select(User)).all())
    assert len(users) == 1


def test_create_and_save_completed_analysis_with_partial_failure_and_validations(
    db_session: Session,
):
    sid = uuid.uuid4()
    created = create_analysis_record(
        db_session,
        session_id=sid,
        original_data="BP 138/88 mmHg; mild dyspnea.",
        filename="patient_note.txt",
        content_type="text/plain",
    )
    assert created.id == sid
    assert created.status == "running"

    cardio_val = SpecialistValidationResult(
        role="Cardiologist",
        status="pass",
        warning_count=0,
        failure_count=0,
        issue_count=0,
        checked_fields=("required_headings", "numeric_grounding"),
        word_count=95,
        has_substantive_findings=True,
    )
    pulmo_val = SpecialistValidationResult(
        role="Pulmonologist",
        status="warn",
        warning_count=1,
        failure_count=0,
        issue_count=1,
        issues=(
            ValidationIssue(
                code="minor_gap",
                severity="warn",
                field="Pulmonary Findings",
                message="Limited spirometry data.",
            ),
        ),
        checked_fields=("required_headings",),
        word_count=60,
        has_substantive_findings=True,
    )
    final_val = FinalValidationResult(
        status="warn",
        warning_count=1,
        failure_count=0,
        issue_count=1,
        issues=(
            ValidationIssue(
                code="final_notice",
                severity="warn",
                field="Overall Summary",
                message="Sample layer 2 warning.",
            ),
        ),
        checked_fields=("required_headings", "missing_specialist_disclosure"),
        quality_label="Quality-checked (1 warning)",
    )
    overall_summary = OverallQualitySummary(
        status="warn",
        warning_count=2,
        failure_count=0,
        issue_count=2,
        specialist_warning_count=1,
        specialist_failure_count=0,
        specialist_issue_count=1,
        final_warning_count=1,
        final_failure_count=0,
        final_issue_count=1,
        quality_label="Quality-checked (2 warnings)",
    )

    saved = save_completed_analysis(
        db_session,
        session_id=sid,
        consensus_text="Combined assessment: BP 138/88 mmHg; Neurologist unavailable.",
        traces_text="--- Cardiologist ---\nBP 138/88 mmHg.",
        compact_chat_context="[Cardiologist] BP 138/88 mmHg\n[Neurologist] FAILED",
        provider_summary="Cardiologist=gemini:gemini-2.5-flash, Neurologist=groq:gpt-oss-120b",
        aggregator_provider="gemini",
        aggregator_model="gemini-2.5-flash",
        specialist_results=[
            {
                "role": "Cardiologist",
                "status": "success",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "report_text": "Cardiovascular Findings: BP 138/88 mmHg.",
                "elapsed_ms": 1100,
            },
            {
                "role": "Pulmonologist",
                "status": "success",
                "provider": "cloudflare",
                "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                "report_text": "Pulmonary Findings: Mild dyspnea.",
                "elapsed_ms": 1400,
            },
            {
                "role": "Neurologist",
                "status": "failed",
                "provider": "groq",
                "model": "openai/gpt-oss-120b",
                "report_text": None,
                "error_message": "Connection failed postgres://user:SecretPass99@db.neon.tech/app",
                "elapsed_ms": 900,
            },
        ],
        specialist_validations={
            "Cardiologist": cardio_val,
            "Pulmonologist": pulmo_val,
        },
        final_validation=final_val,
        overall_summary=overall_summary,
    )

    assert saved.status == "completed_with_partial_failures"
    assert saved.completed_agents_json == ["Cardiologist", "Pulmonologist"]
    assert "SecretPass99" not in saved.failed_agents_json["Neurologist"]
    assert "[REDACTED]" in saved.failed_agents_json["Neurologist"]

    spec_rows = list(db_session.exec(select(SpecialistReport)).all())
    assert len(spec_rows) == 3

    val_rows = list(db_session.exec(select(ValidationResult)).all())
    assert len(val_rows) == 3  # 2 layer1 + 1 layer2
    assert sum(1 for v in val_rows if v.layer == "layer1_specialist" and v.specialist_report_id is not None) == 2
    assert sum(1 for v in val_rows if v.layer == "layer2_final" and v.specialist_report_id is None) == 1

    ctx = get_session_context(db_session, str(sid))
    assert ctx is not None
    assert ctx["original_data"] == "BP 138/88 mmHg; mild dyspnea."
    assert ctx["consensus"] == "Combined assessment: BP 138/88 mmHg; Neurologist unavailable."
    assert ctx["compact_chat_context"].startswith("[Cardiologist]")
    assert ctx["original_reports"]["Cardiologist"] == "Cardiovascular Findings: BP 138/88 mmHg."
    assert "Neurologist" in ctx["failed_agents"]
    assert ctx["quality_report"]["warning_count"] == 2
    assert ctx["quality_report"]["final_validation"]["status"] == "warn"
    assert ctx["quality_report"]["specialist_validation"]["Pulmonologist"]["warning_count"] == 1


def test_save_failed_analysis_and_incomplete_session_visibility(db_session: Session):
    sid = uuid.uuid4()
    failed = save_failed_analysis(
        db_session,
        session_id=sid,
        original_data="Raw patient data",
        error_message="Aggregator failed: https://u:TopSecretPw@host/db",
        specialist_results=[
            {
                "role": "Cardiologist",
                "status": "success",
                "provider": "gemini",
                "model": "gemini-2.5-flash",
                "report_text": "Cardiac report",
                "elapsed_ms": 500,
            },
            {
                "role": "Pulmonologist",
                "status": "failed",
                "provider": "cloudflare",
                "model": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
                "report_text": None,
                "error_message": "Timeout",
                "elapsed_ms": 45000,
            },
        ],
        failed_agents={"Pulmonologist": "Timeout"},
    )

    assert failed.status == "failed"
    assert "TopSecretPw" not in (failed.error_message or "")
    assert "[REDACTED]" in (failed.error_message or "")

    assert get_session_context(db_session, sid) is None
    detailed = get_session_context(db_session, sid, include_incomplete=True)
    assert detailed is not None
    assert detailed["status"] == "failed"
    assert detailed["original_reports"]["Cardiologist"] == "Cardiac report"
    assert detailed["failed_agents"]["Pulmonologist"] == "Timeout"


def test_chat_messages_uuid_validation_and_user_ownership(db_session: Session):
    user_a = User(email="a@example.com", auth_provider="local", hashed_password="h1")
    user_b = User(email="b@example.com", auth_provider="local", hashed_password="h2")
    db_session.add(user_a)
    db_session.add(user_b)
    db_session.commit()
    db_session.refresh(user_a)
    db_session.refresh(user_b)

    sid = uuid.uuid4()
    save_completed_analysis(
        db_session,
        session_id=sid,
        user_id=user_a.id,
        original_data="Heart rate 72 bpm.",
        consensus_text="Normal sinus rhythm.",
        traces_text="traces",
        compact_chat_context="[Cardiologist] HR 72 bpm",
        provider_summary="Cardiologist=gemini:gemini-2.5-flash",
        specialist_results=[],
        specialist_validations={},
        final_validation=FinalValidationResult(status="pass", warning_count=0),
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

    assert get_session_context(db_session, "not-a-uuid") is None
    assert get_session_context(db_session, sid, user_id=user_a.id) is not None
    assert get_session_context(db_session, sid, user_id=user_b.id) is None
    assert get_session_context(db_session, sid, user_id="bad-uuid") is None

    with pytest.raises(ValueError, match="Invalid UUID"):
        create_analysis_record(db_session, session_id="manual-sid", original_data="abc")

    with pytest.raises(PermissionError):
        add_chat_message(
            db_session,
            session_id=sid,
            user_id=user_b.id,
            sender_role="user",
            content="Unauthorized read",
        )

    m1 = add_chat_message(
        db_session,
        session_id=sid,
        user_id=user_a.id,
        sender_role="user",
        content="What was my heart rate?",
    )
    m2 = add_chat_message(
        db_session,
        session_id=sid,
        sender_role="assistant",
        content="Documented heart rate is 72 bpm.",
        provider="gemini",
        model="gemini-2.5-flash",
    )

    assert m1.sender_role == "user"
    assert m2.sender_role == "assistant"
    assert m2.provider == "gemini"
    assert m2.model == "gemini-2.5-flash"

    history_a = list_chat_messages(db_session, sid, user_id=user_a.id)
    assert [m.content for m in history_a] == [
        "What was my heart rate?",
        "Documented heart rate is 72 bpm.",
    ]
    assert list_chat_messages(db_session, sid, user_id=user_b.id) == []
    assert list_chat_messages(db_session, "manual-sid") == []


def test_repository_rolls_back_on_commit_error():
    mock_session = MagicMock()
    mock_session.exec.return_value.first.return_value = User(
        id=uuid.uuid4(),
        email="system@octochains.local",
        auth_provider="system",
    )
    mock_session.commit.side_effect = RuntimeError("DB write failure")

    with pytest.raises(RuntimeError, match="DB write failure"):
        create_analysis_record(mock_session, original_data="sample")
    mock_session.rollback.assert_called_once()
