"""SQLModel session lifecycle helpers and FastAPI dependency."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional

from database.connection import get_engine

try:
    from sqlmodel import Session as _SQLModelSession
except ImportError:  # pragma: no cover - deferred until sqlmodel is installed
    _SQLModelSession = None

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine
    from sqlmodel import Session
else:
    Engine = Any
    Session = _SQLModelSession


def _open_session(engine: Optional[Engine] = None) -> Session:
    if Session is None:
        raise RuntimeError(
            "sqlmodel must be installed to create database sessions."
        )
    target_engine = engine if engine is not None else get_engine()
    return Session(target_engine)


@contextmanager
def session_scope(engine: Optional[Engine] = None) -> Iterator[Session]:
    """Transactional context manager that commits on success and rolls back on error."""
    db_session = _open_session(engine)
    try:
        yield db_session
        db_session.commit()
    except Exception:
        db_session.rollback()
        raise
    finally:
        db_session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency yielding a request-scoped SQLModel Session."""
    db_session = _open_session()
    try:
        yield db_session
    except Exception:
        db_session.rollback()
        raise
    finally:
        db_session.close()
