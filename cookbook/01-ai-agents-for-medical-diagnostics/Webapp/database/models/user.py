"""User account model supporting separate local and Google OAuth identities."""

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Column, DateTime, UniqueConstraint
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from database.models.analysis_session import AnalysisSession
    from database.models.chat_message import ChatMessage
    from database.models.medical_report import MedicalReport


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(SQLModel, table=True):
    """Registered user account with isolated local and Google identities."""

    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("auth_provider", "email", name="uq_users_auth_provider_email"),
        UniqueConstraint("google_sub", name="uq_users_google_sub"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    email: str = Field(max_length=320, index=True, nullable=False)
    auth_provider: str = Field(default="local", max_length=32, index=True, nullable=False)
    hashed_password: Optional[str] = Field(default=None, max_length=255, nullable=True)
    google_sub: Optional[str] = Field(default=None, max_length=255, index=True, nullable=True)
    full_name: Optional[str] = Field(default=None, max_length=255, nullable=True)
    is_active: bool = Field(default=True, nullable=False)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )

    medical_reports: List["MedicalReport"] = Relationship(
        back_populates="user",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
    analysis_sessions: List["AnalysisSession"] = Relationship(
        back_populates="user",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
    chat_messages: List["ChatMessage"] = Relationship(
        back_populates="user",
        sa_relationship_kwargs={"cascade": "all, delete-orphan", "passive_deletes": True},
    )
