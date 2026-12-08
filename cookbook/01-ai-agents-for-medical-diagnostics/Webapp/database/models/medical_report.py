"""Uploaded medical report persistence model."""

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Column, DateTime, ForeignKey, Text, Uuid
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from database.models.analysis_session import AnalysisSession
    from database.models.user import User


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class MedicalReport(SQLModel, table=True):
    """Stores uploaded report metadata and decoded medical report text."""

    __tablename__ = "medical_reports"

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    user_id: uuid.UUID = Field(
        sa_column=Column(
            Uuid(as_uuid=True),
            ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    filename: Optional[str] = Field(default=None, max_length=255, nullable=True)
    content_type: Optional[str] = Field(default=None, max_length=128, nullable=True)
    char_count: int = Field(default=0, nullable=False)
    content_sha256: str = Field(max_length=64, index=True, nullable=False)
    extracted_text: str = Field(sa_column=Column(Text, nullable=False))
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )

    user: Optional["User"] = Relationship(back_populates="medical_reports")
    analysis_sessions: List["AnalysisSession"] = Relationship(
        back_populates="medical_report",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
