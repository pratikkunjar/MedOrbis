"""Layer 1 and Layer 2 deterministic validation persistence model."""

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Dict, List, Optional

from sqlalchemy import Column, DateTime, ForeignKey, Index, JSON, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from database.models.analysis_session import AnalysisSession
    from database.models.specialist_report import SpecialistReport


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ValidationResult(SQLModel, table=True):
    """Persists Layer 1 specialist and Layer 2 final consensus validation data."""

    __tablename__ = "validation_results"
    __table_args__ = (
        Index("ix_validation_results_session_layer", "session_id", "layer"),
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
    specialist_report_id: Optional[uuid.UUID] = Field(
        default=None,
        sa_column=Column(
            Uuid(as_uuid=True),
            ForeignKey("specialist_reports.id", ondelete="CASCADE"),
            nullable=True,
            index=True,
        ),
    )
    layer: str = Field(max_length=32, index=True, nullable=False)
    role: Optional[str] = Field(default=None, max_length=64, nullable=True)
    status: str = Field(default="pass", max_length=16, nullable=False)
    warning_count: int = Field(default=0, nullable=False)
    failure_count: int = Field(default=0, nullable=False)
    issue_count: int = Field(default=0, nullable=False)
    word_count: Optional[int] = Field(default=None, nullable=True)
    has_substantive_findings: Optional[bool] = Field(default=None, nullable=True)
    quality_label: Optional[str] = Field(default=None, max_length=128, nullable=True)
    checked_fields_json: List[str] = Field(
        default_factory=list,
        sa_column=Column(JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    )
    issues_json: List[Dict[str, str]] = Field(
        default_factory=list,
        sa_column=Column(JSON().with_variant(JSONB(), "postgresql"), nullable=False),
    )
    limitation_note: str = Field(default="", sa_column=Column(Text, nullable=False))
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )

    analysis_session: Optional["AnalysisSession"] = Relationship(
        back_populates="validation_results"
    )
    specialist_report: Optional["SpecialistReport"] = Relationship(
        back_populates="validation_results"
    )
