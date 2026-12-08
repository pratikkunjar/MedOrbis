"""Individual specialist agent execution result model."""

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Column, DateTime, ForeignKey, Text, UniqueConstraint, Uuid
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from database.models.analysis_session import AnalysisSession
    from database.models.validation_result import ValidationResult


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SpecialistReport(SQLModel, table=True):
    """Stores a single specialist's output or sanitized failure record."""

    __tablename__ = "specialist_reports"
    __table_args__ = (
        UniqueConstraint("session_id", "role", name="uq_specialist_reports_session_role"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    session_id: uuid.UUID = Field(
        sa_column=Column(
            Uuid(as_uuid=True),
            ForeignKey("analysis_sessions.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    role: str = Field(max_length=64, index=True, nullable=False)
    status: str = Field(default="success", max_length=32, nullable=False)
    provider: str = Field(max_length=64, nullable=False)
    model: str = Field(max_length=128, nullable=False)
    report_text: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    error_message: Optional[str] = Field(
        default=None, sa_column=Column(Text, nullable=True)
    )
    elapsed_ms: Optional[int] = Field(default=None, nullable=True)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )

    analysis_session: Optional["AnalysisSession"] = Relationship(
        back_populates="specialist_reports"
    )
    validation_results: List["ValidationResult"] = Relationship(
        back_populates="specialist_report",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
