"""Analysis session persistence model compatible with existing session UUIDs."""

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, ForeignKey, Index, JSON, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from database.models.chat_message import ChatMessage
    from database.models.medical_report import MedicalReport
    from database.models.specialist_report import SpecialistReport
    from database.models.user import User
    from database.models.validation_result import ValidationResult


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AnalysisSession(SQLModel, table=True):
    """Multidisciplinary diagnostic session, consensus, and quality summary."""

    __tablename__ = "analysis_sessions"
    __table_args__ = (
        Index("ix_analysis_sessions_user_created", "user_id", "created_at"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    user_id: uuid.UUID = Field(
        sa_column=Column(
            Uuid(as_uuid=True),
            ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    medical_report_id: uuid.UUID = Field(
        sa_column=Column(
            Uuid(as_uuid=True),
            ForeignKey("medical_reports.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    status: str = Field(default="completed", max_length=64, index=True, nullable=False)
    consensus_text: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    traces_text: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    compact_chat_context: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    provider_summary: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    aggregator_provider: Optional[str] = Field(default=None, max_length=64, nullable=True)
    aggregator_model: Optional[str] = Field(default=None, max_length=128, nullable=True)
    completed_agents_json: List[str] = Field(
        default_factory=list,
        sa_column=Column(JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    )
    failed_agents_json: Dict[str, str] = Field(
        default_factory=dict,
        sa_column=Column(JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    )
    overall_quality_status: str = Field(default="pass", max_length=16, nullable=False)
    overall_quality_label: str = Field(
        default="Quality-checked (0 warnings)", max_length=128, nullable=False
    )
    warning_count: int = Field(default=0, nullable=False)
    failure_count: int = Field(default=0, nullable=False)
    issue_count: int = Field(default=0, nullable=False)
    overall_summary_json: Dict[str, Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    )
    limitation_note: str = Field(default="", sa_column=Column(Text, nullable=False))
    error_message: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )
    completed_at: Optional[datetime] = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )

    user: Optional["User"] = Relationship(back_populates="analysis_sessions")
    medical_report: Optional["MedicalReport"] = Relationship(
        back_populates="analysis_sessions"
    )
    specialist_reports: List["SpecialistReport"] = Relationship(
        back_populates="analysis_session",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
    validation_results: List["ValidationResult"] = Relationship(
        back_populates="analysis_session",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
    chat_messages: List["ChatMessage"] = Relationship(
        back_populates="analysis_session",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
