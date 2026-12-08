"""Conversation history model for multidisciplinary follow-up chat."""

import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

from sqlalchemy import Column, DateTime, ForeignKey, Index, Text, Uuid
from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from database.models.analysis_session import AnalysisSession
    from database.models.user import User


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ChatMessage(SQLModel, table=True):
    """Stores user prompts and assistant replies linked to an analysis session."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("ix_chat_messages_session_created", "session_id", "created_at"),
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
    user_id: uuid.UUID = Field(
        sa_column=Column(
            Uuid(as_uuid=True),
            ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
            index=True,
        )
    )
    sender_role: str = Field(max_length=32, nullable=False)
    content: str = Field(sa_column=Column(Text, nullable=False))
    provider: Optional[str] = Field(default=None, max_length=64, nullable=True)
    model: Optional[str] = Field(default=None, max_length=128, nullable=True)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )

    analysis_session: Optional["AnalysisSession"] = Relationship(
        back_populates="chat_messages"
    )
    user: Optional["User"] = Relationship(back_populates="chat_messages")
