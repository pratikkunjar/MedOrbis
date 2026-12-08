"""Offline SQLModel and SQLAlchemy metadata tests for OctoChains database models."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from sqlalchemy import UniqueConstraint, inspect
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import configure_mappers
from sqlalchemy.schema import CreateTable
from sqlmodel import SQLModel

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


def test_all_six_tables_registered_with_uuid_primary_keys():
    configure_mappers()

    expected_models = {
        "users": User,
        "medical_reports": MedicalReport,
        "analysis_sessions": AnalysisSession,
        "specialist_reports": SpecialistReport,
        "validation_results": ValidationResult,
        "chat_messages": ChatMessage,
    }

    assert set(expected_models.keys()).issubset(set(SQLModel.metadata.tables.keys()))

    for table_name, cls in expected_models.items():
        assert cls.__tablename__ == table_name
        table = SQLModel.metadata.tables[table_name]
        pk_cols = list(table.primary_key.columns)
        assert [col.name for col in pk_cols] == ["id"]
        assert pk_cols[0].type.python_type is uuid.UUID

    instances = [
        User(email="a@b.com"),
        MedicalReport(user_id=uuid.uuid4(), content_sha256="0" * 64, extracted_text="txt"),
        AnalysisSession(user_id=uuid.uuid4(), medical_report_id=uuid.uuid4()),
        SpecialistReport(
            session_id=uuid.uuid4(),
            role="Cardiologist",
            provider="gemini",
            model="gemini-2.5-flash",
        ),
        ValidationResult(session_id=uuid.uuid4(), layer="layer2_final"),
        ChatMessage(
            session_id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            sender_role="user",
            content="hi",
        ),
    ]
    for instance in instances:
        assert isinstance(instance.id, uuid.UUID)


def test_postgresql_ddl_compilation_jsonb_and_indexes():
    pg_dialect = postgresql.dialect()
    compiled_ddl = {}

    for table_name in (
        "users",
        "medical_reports",
        "analysis_sessions",
        "specialist_reports",
        "validation_results",
        "chat_messages",
    ):
        table = SQLModel.metadata.tables[table_name]
        sql = str(CreateTable(table).compile(dialect=pg_dialect))
        compiled_ddl[table_name] = sql
        assert "UUID" in sql

    assert "JSONB" in compiled_ddl["analysis_sessions"]
    assert "JSONB" in compiled_ddl["validation_results"]
    assert "ON DELETE CASCADE" in compiled_ddl["medical_reports"]
    assert "ON DELETE CASCADE" in compiled_ddl["analysis_sessions"]
    assert "ON DELETE CASCADE" in compiled_ddl["specialist_reports"]
    assert "ON DELETE CASCADE" in compiled_ddl["validation_results"]
    assert "ON DELETE CASCADE" in compiled_ddl["chat_messages"]

    session_indexes = {idx.name: [c.name for c in idx.columns] for idx in AnalysisSession.__table__.indexes}
    assert session_indexes["ix_analysis_sessions_user_created"] == ["user_id", "created_at"]

    val_indexes = {idx.name: [c.name for c in idx.columns] for idx in ValidationResult.__table__.indexes}
    assert val_indexes["ix_validation_results_session_layer"] == ["session_id", "layer"]

    chat_indexes = {idx.name: [c.name for c in idx.columns] for idx in ChatMessage.__table__.indexes}
    assert chat_indexes["ix_chat_messages_session_created"] == ["session_id", "created_at"]


def test_user_model_separates_google_and_local_identities():
    local_user = User(
        email="patient@example.com",
        auth_provider="local",
        hashed_password="argon2id$hashed_value",
        full_name="Local User",
    )
    google_user = User(
        email="patient@example.com",
        auth_provider="google",
        hashed_password=None,
        google_sub="google-oauth-sub-12345",
        full_name="Google User",
    )

    assert local_user.id != google_user.id
    assert local_user.hashed_password is not None
    assert google_user.hashed_password is None
    assert google_user.google_sub == "google-oauth-sub-12345"
    assert User.__table__.c.hashed_password.nullable is True

    unique_constraints = {
        c.name: [col.name for col in c.columns]
        for c in User.__table__.constraints
        if isinstance(c, UniqueConstraint)
    }
    assert unique_constraints["uq_users_auth_provider_email"] == ["auth_provider", "email"]
    assert unique_constraints["uq_users_google_sub"] == ["google_sub"]


def test_foreign_keys_cascades_constraints_and_relationships():
    def _fk_specs(model_cls, col_name: str):
        col = model_cls.__table__.c[col_name]
        return [(fk.target_fullname, fk.ondelete) for fk in col.foreign_keys]

    assert _fk_specs(MedicalReport, "user_id") == [("users.id", "CASCADE")]
    assert _fk_specs(AnalysisSession, "user_id") == [("users.id", "CASCADE")]
    assert _fk_specs(AnalysisSession, "medical_report_id") == [("medical_reports.id", "CASCADE")]
    assert _fk_specs(SpecialistReport, "session_id") == [("analysis_sessions.id", "CASCADE")]
    assert _fk_specs(ValidationResult, "session_id") == [("analysis_sessions.id", "CASCADE")]
    assert _fk_specs(ValidationResult, "specialist_report_id") == [("specialist_reports.id", "CASCADE")]
    assert _fk_specs(ChatMessage, "session_id") == [("analysis_sessions.id", "CASCADE")]
    assert _fk_specs(ChatMessage, "user_id") == [("users.id", "CASCADE")]

    assert ValidationResult.__table__.c.specialist_report_id.nullable is True
    assert SpecialistReport.__table__.c.report_text.nullable is True
    assert SpecialistReport.__table__.c.error_message.nullable is True

    spec_uniques = {
        c.name: [col.name for col in c.columns]
        for c in SpecialistReport.__table__.constraints
        if isinstance(c, UniqueConstraint)
    }
    assert spec_uniques["uq_specialist_reports_session_role"] == ["session_id", "role"]

    cascade_rels = (
        (User, "medical_reports", MedicalReport, "user"),
        (User, "analysis_sessions", AnalysisSession, "user"),
        (User, "chat_messages", ChatMessage, "user"),
        (MedicalReport, "analysis_sessions", AnalysisSession, "medical_report"),
        (AnalysisSession, "specialist_reports", SpecialistReport, "analysis_session"),
        (AnalysisSession, "validation_results", ValidationResult, "analysis_session"),
        (AnalysisSession, "chat_messages", ChatMessage, "analysis_session"),
        (SpecialistReport, "validation_results", ValidationResult, "specialist_report"),
    )
    for parent_cls, rel_attr, child_cls, back_attr in cascade_rels:
        mapper = inspect(parent_cls)
        rel = mapper.relationships[rel_attr]
        assert rel.mapper.class_ is child_cls
        assert rel.back_populates == back_attr
        assert rel.cascade.delete is True
        assert rel.cascade.delete_orphan is True
        assert rel.passive_deletes is True


def test_session_failures_validation_json_and_relationships_in_memory():
    existing_session_uuid = uuid.uuid4()
    user = User(email="clinician@example.com", auth_provider="local", hashed_password="hash")
    report = MedicalReport(
        user_id=user.id,
        filename="report.txt",
        content_type="text/plain",
        char_count=42,
        content_sha256="a" * 64,
        extracted_text="BP 120/80 mmHg; mild headache reported.",
        user=user,
    )
    session = AnalysisSession(
        id=existing_session_uuid,
        user_id=user.id,
        medical_report_id=report.id,
        status="completed_with_partial_failures",
        completed_agents_json=["Cardiologist", "Psychologist", "Neurologist"],
        failed_agents_json={"Pulmonologist": "Cloudflare timeout"},
        overall_quality_status="warn",
        overall_quality_label="Quality-checked (1 warning)",
        warning_count=1,
        failure_count=0,
        issue_count=1,
        overall_summary_json={"status": "warn", "warning_count": 1},
        limitation_note="Deterministic checks do not guarantee medical accuracy.",
        user=user,
        medical_report=report,
    )
    failed_spec = SpecialistReport(
        session_id=session.id,
        role="Pulmonologist",
        status="failed",
        provider="cloudflare",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        report_text=None,
        error_message="Cloudflare timeout",
        elapsed_ms=45000,
        analysis_session=session,
    )
    layer1_val = ValidationResult(
        session_id=session.id,
        specialist_report_id=failed_spec.id,
        layer="layer1_specialist",
        role="Pulmonologist",
        status="fail",
        warning_count=0,
        failure_count=1,
        issue_count=1,
        checked_fields_json=["non_empty"],
        issues_json=[{"code": "empty_report", "severity": "fail", "field": "report_text", "message": "Timed out"}],
        limitation_note="Deterministic limitation",
        analysis_session=session,
        specialist_report=failed_spec,
    )
    layer2_val = ValidationResult(
        session_id=session.id,
        specialist_report_id=None,
        layer="layer2_final",
        role="MultidisciplinaryTeam",
        status="warn",
        warning_count=1,
        failure_count=0,
        issue_count=1,
        quality_label="Quality-checked (1 warning)",
        checked_fields_json=["required_headings", "missing_specialist_disclosure"],
        issues_json=[{"code": "minor_gap", "severity": "warn", "field": "summary", "message": "Sample warning"}],
        limitation_note="Deterministic limitation",
        analysis_session=session,
    )
    msg = ChatMessage(
        session_id=session.id,
        user_id=user.id,
        sender_role="user",
        content="What did the Cardiologist find?",
        analysis_session=session,
        user=user,
    )

    assert session.id == existing_session_uuid
    assert session.failed_agents_json["Pulmonologist"] == "Cloudflare timeout"
    assert failed_spec.report_text is None
    assert failed_spec.status == "failed"
    assert layer1_val.specialist_report is failed_spec
    assert layer2_val.specialist_report_id is None
    assert layer2_val.issues_json[0]["code"] == "minor_gap"
    assert msg in session.chat_messages
    assert failed_spec in session.specialist_reports
    assert layer1_val in session.validation_results
    assert layer2_val in session.validation_results
    assert session in user.analysis_sessions
    assert report in user.medical_reports
