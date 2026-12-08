"""initial_schema

Revision ID: 542fdd5a724f
Revises: 
Create Date: 2026-12-05 19:30:01.157170

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = '542fdd5a724f'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _jsonb_variant() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", sqlmodel.sql.sqltypes.AutoString(length=320), nullable=False),
        sa.Column("auth_provider", sqlmodel.sql.sqltypes.AutoString(length=32), nullable=False),
        sa.Column("hashed_password", sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
        sa.Column("google_sub", sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
        sa.Column("full_name", sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("auth_provider", "email", name="uq_users_auth_provider_email"),
        sa.UniqueConstraint("google_sub", name="uq_users_google_sub"),
    )
    op.create_index("ix_users_auth_provider", "users", ["auth_provider"], unique=False)
    op.create_index("ix_users_created_at", "users", ["created_at"], unique=False)
    op.create_index("ix_users_email", "users", ["email"], unique=False)
    op.create_index("ix_users_google_sub", "users", ["google_sub"], unique=False)

    op.create_table(
        "medical_reports",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("filename", sqlmodel.sql.sqltypes.AutoString(length=255), nullable=True),
        sa.Column("content_type", sqlmodel.sql.sqltypes.AutoString(length=128), nullable=True),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("content_sha256", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_medical_reports_content_sha256", "medical_reports", ["content_sha256"], unique=False)
    op.create_index("ix_medical_reports_created_at", "medical_reports", ["created_at"], unique=False)
    op.create_index("ix_medical_reports_user_id", "medical_reports", ["user_id"], unique=False)

    op.create_table(
        "analysis_sessions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("medical_report_id", sa.Uuid(), nullable=False),
        sa.Column("status", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=False),
        sa.Column("consensus_text", sa.Text(), nullable=True),
        sa.Column("traces_text", sa.Text(), nullable=True),
        sa.Column("compact_chat_context", sa.Text(), nullable=True),
        sa.Column("provider_summary", sa.Text(), nullable=True),
        sa.Column("aggregator_provider", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=True),
        sa.Column("aggregator_model", sqlmodel.sql.sqltypes.AutoString(length=128), nullable=True),
        sa.Column("completed_agents_json", _jsonb_variant(), nullable=False),
        sa.Column("failed_agents_json", _jsonb_variant(), nullable=False),
        sa.Column("overall_quality_status", sqlmodel.sql.sqltypes.AutoString(length=16), nullable=False),
        sa.Column("overall_quality_label", sqlmodel.sql.sqltypes.AutoString(length=128), nullable=False),
        sa.Column("warning_count", sa.Integer(), nullable=False),
        sa.Column("failure_count", sa.Integer(), nullable=False),
        sa.Column("issue_count", sa.Integer(), nullable=False),
        sa.Column("overall_summary_json", _jsonb_variant(), nullable=False),
        sa.Column("limitation_note", sa.Text(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["medical_report_id"], ["medical_reports.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_analysis_sessions_created_at", "analysis_sessions", ["created_at"], unique=False)
    op.create_index("ix_analysis_sessions_medical_report_id", "analysis_sessions", ["medical_report_id"], unique=False)
    op.create_index("ix_analysis_sessions_status", "analysis_sessions", ["status"], unique=False)
    op.create_index("ix_analysis_sessions_user_created", "analysis_sessions", ["user_id", "created_at"], unique=False)
    op.create_index("ix_analysis_sessions_user_id", "analysis_sessions", ["user_id"], unique=False)

    op.create_table(
        "specialist_reports",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("role", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=False),
        sa.Column("status", sqlmodel.sql.sqltypes.AutoString(length=32), nullable=False),
        sa.Column("provider", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=False),
        sa.Column("model", sqlmodel.sql.sqltypes.AutoString(length=128), nullable=False),
        sa.Column("report_text", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("elapsed_ms", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["analysis_sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id", "role", name="uq_specialist_reports_session_role"),
    )
    op.create_index("ix_specialist_reports_role", "specialist_reports", ["role"], unique=False)
    op.create_index("ix_specialist_reports_session_id", "specialist_reports", ["session_id"], unique=False)

    op.create_table(
        "validation_results",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("specialist_report_id", sa.Uuid(), nullable=True),
        sa.Column("layer", sqlmodel.sql.sqltypes.AutoString(length=32), nullable=False),
        sa.Column("role", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=True),
        sa.Column("status", sqlmodel.sql.sqltypes.AutoString(length=16), nullable=False),
        sa.Column("warning_count", sa.Integer(), nullable=False),
        sa.Column("failure_count", sa.Integer(), nullable=False),
        sa.Column("issue_count", sa.Integer(), nullable=False),
        sa.Column("word_count", sa.Integer(), nullable=True),
        sa.Column("has_substantive_findings", sa.Boolean(), nullable=True),
        sa.Column("quality_label", sqlmodel.sql.sqltypes.AutoString(length=128), nullable=True),
        sa.Column("checked_fields_json", _jsonb_variant(), nullable=False),
        sa.Column("issues_json", _jsonb_variant(), nullable=False),
        sa.Column("limitation_note", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["analysis_sessions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["specialist_report_id"], ["specialist_reports.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_validation_results_layer", "validation_results", ["layer"], unique=False)
    op.create_index("ix_validation_results_session_id", "validation_results", ["session_id"], unique=False)
    op.create_index("ix_validation_results_session_layer", "validation_results", ["session_id", "layer"], unique=False)
    op.create_index(
        "ix_validation_results_specialist_report_id",
        "validation_results",
        ["specialist_report_id"],
        unique=False,
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("sender_role", sqlmodel.sql.sqltypes.AutoString(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("provider", sqlmodel.sql.sqltypes.AutoString(length=64), nullable=True),
        sa.Column("model", sqlmodel.sql.sqltypes.AutoString(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["analysis_sessions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chat_messages_created_at", "chat_messages", ["created_at"], unique=False)
    op.create_index("ix_chat_messages_session_created", "chat_messages", ["session_id", "created_at"], unique=False)
    op.create_index("ix_chat_messages_session_id", "chat_messages", ["session_id"], unique=False)
    op.create_index("ix_chat_messages_user_id", "chat_messages", ["user_id"], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_chat_messages_user_id", table_name="chat_messages")
    op.drop_index("ix_chat_messages_session_id", table_name="chat_messages")
    op.drop_index("ix_chat_messages_session_created", table_name="chat_messages")
    op.drop_index("ix_chat_messages_created_at", table_name="chat_messages")
    op.drop_table("chat_messages")

    op.drop_index("ix_validation_results_specialist_report_id", table_name="validation_results")
    op.drop_index("ix_validation_results_session_layer", table_name="validation_results")
    op.drop_index("ix_validation_results_session_id", table_name="validation_results")
    op.drop_index("ix_validation_results_layer", table_name="validation_results")
    op.drop_table("validation_results")

    op.drop_index("ix_specialist_reports_session_id", table_name="specialist_reports")
    op.drop_index("ix_specialist_reports_role", table_name="specialist_reports")
    op.drop_table("specialist_reports")

    op.drop_index("ix_analysis_sessions_user_id", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_user_created", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_status", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_medical_report_id", table_name="analysis_sessions")
    op.drop_index("ix_analysis_sessions_created_at", table_name="analysis_sessions")
    op.drop_table("analysis_sessions")

    op.drop_index("ix_medical_reports_user_id", table_name="medical_reports")
    op.drop_index("ix_medical_reports_created_at", table_name="medical_reports")
    op.drop_index("ix_medical_reports_content_sha256", table_name="medical_reports")
    op.drop_table("medical_reports")

    op.drop_index("ix_users_google_sub", table_name="users")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_index("ix_users_created_at", table_name="users")
    op.drop_index("ix_users_auth_provider", table_name="users")
    op.drop_table("users")
