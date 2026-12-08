"""Database repository functions for persisting and querying OctoChains sessions."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from config import sanitize_error_message
from database.models import (
    AnalysisSession,
    ChatMessage,
    MedicalReport,
    SpecialistReport,
    User,
    ValidationResult,
)
from validation import VALIDATION_LIMITATION_NOTE

SYSTEM_USER_EMAIL = "system@octochains.local"
SYSTEM_USER_PROVIDER = "system"
COMPLETED_SESSION_STATUSES = ("completed", "completed_with_partial_failures")


class DuplicateAccountError(ValueError):
    """Raised when attempting to register a duplicate local or Google identity."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_uuid(value: uuid.UUID | str | None) -> Optional[uuid.UUID]:
    """Validate and convert a UUID or UUID string without raising."""
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return uuid.UUID(cleaned)
    except ValueError:
        return None


def _require_uuid(value: uuid.UUID | str, field_name: str) -> uuid.UUID:
    parsed = _parse_uuid(value)
    if parsed is None:
        raise ValueError(f"Invalid UUID for {field_name}.")
    return parsed


def _to_mapping(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return dict(obj.to_dict())
    return {}


def _safe_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    return sanitize_error_message(text)


def _commit_with_rollback(session: Session) -> None:
    try:
        session.commit()
    except Exception:
        session.rollback()
        raise


def get_or_create_system_user(session: Session, *, commit: bool = True) -> User:
    """Return the shared default user for unauthenticated pre-auth sessions."""
    stmt = select(User).where(
        User.auth_provider == SYSTEM_USER_PROVIDER,
        User.email == SYSTEM_USER_EMAIL,
    )
    existing = session.exec(stmt).first()
    if existing is not None:
        return existing

    system_user = User(
        email=SYSTEM_USER_EMAIL,
        auth_provider=SYSTEM_USER_PROVIDER,
        hashed_password=None,
        google_sub=None,
        full_name="System Default User",
        is_active=True,
    )
    session.add(system_user)
    try:
        if commit:
            session.commit()
            session.refresh(system_user)
        else:
            session.flush()
        return system_user
    except IntegrityError:
        session.rollback()
        existing_after_race = session.exec(stmt).first()
        if existing_after_race is not None:
            return existing_after_race
        raise
    except Exception:
        session.rollback()
        raise


def get_user_by_id(session: Session, user_id: uuid.UUID | str) -> Optional[User]:
    """Fetch a user by UUID without raising on malformed IDs."""
    parsed = _parse_uuid(user_id)
    if parsed is None:
        return None
    return session.exec(select(User).where(User.id == parsed)).first()


def get_local_user_by_email(session: Session, email: str) -> Optional[User]:
    """Fetch an email/password account strictly scoped to auth_provider='local'."""
    cleaned = (email or "").strip().lower()
    if not cleaned:
        return None
    return session.exec(
        select(User).where(
            User.auth_provider == "local",
            User.email == cleaned,
        )
    ).first()


def get_google_user_by_sub(session: Session, google_sub: str) -> Optional[User]:
    """Fetch a Google account strictly by its stable Google subject identifier."""
    cleaned = (google_sub or "").strip()
    if not cleaned:
        return None
    return session.exec(
        select(User).where(
            User.auth_provider == "google",
            User.google_sub == cleaned,
        )
    ).first()


def create_local_user(
    session: Session,
    *,
    email: str,
    hashed_password: str,
    commit: bool = True,
) -> User:
    """Create a local email/password user without merging with Google accounts."""
    cleaned_email = (email or "").strip().lower()
    if not cleaned_email:
        raise ValueError("Email is required.")
    if not hashed_password:
        raise ValueError("Password hash is required.")

    if get_local_user_by_email(session, cleaned_email) is not None:
        raise DuplicateAccountError("An account with this email already exists.")

    user = User(
        email=cleaned_email,
        auth_provider="local",
        hashed_password=hashed_password,
        google_sub=None,
        full_name=None,
        is_active=True,
    )
    session.add(user)
    try:
        if commit:
            session.commit()
            session.refresh(user)
        else:
            session.flush()
        return user
    except IntegrityError as exc:
        session.rollback()
        raise DuplicateAccountError("An account with this email already exists.") from exc
    except Exception:
        session.rollback()
        raise


def get_or_create_google_user(
    session: Session,
    *,
    google_sub: str,
    email: str,
    full_name: Optional[str] = None,
    commit: bool = True,
) -> tuple[User, bool]:
    """Find or create a Google user by stable `sub`, never merging local accounts."""
    cleaned_sub = (google_sub or "").strip()
    cleaned_email = (email or "").strip().lower()
    if not cleaned_sub:
        raise ValueError("Google subject identifier is required.")
    if not cleaned_email:
        raise ValueError("Verified Google email is required.")

    existing = get_google_user_by_sub(session, cleaned_sub)
    if existing is not None:
        changed = False
        if existing.email != cleaned_email:
            existing.email = cleaned_email
            changed = True
        if full_name and existing.full_name != full_name[:255]:
            existing.full_name = full_name[:255]
            changed = True
        if changed:
            existing.updated_at = _utc_now()
            session.add(existing)
            if commit:
                _commit_with_rollback(session)
                session.refresh(existing)
            else:
                session.flush()
        return existing, False

    existing_google_email = session.exec(
        select(User).where(
            User.auth_provider == "google",
            User.email == cleaned_email,
        )
    ).first()
    if existing_google_email is not None:
        raise DuplicateAccountError(
            "A different Google account is already registered with this email."
        )

    google_user = User(
        email=cleaned_email,
        auth_provider="google",
        hashed_password=None,
        google_sub=cleaned_sub,
        full_name=full_name[:255] if full_name else None,
        is_active=True,
    )
    session.add(google_user)
    try:
        if commit:
            session.commit()
            session.refresh(google_user)
        else:
            session.flush()
        return google_user, True
    except IntegrityError as exc:
        session.rollback()
        concurrent_user = get_google_user_by_sub(session, cleaned_sub)
        if concurrent_user is not None:
            return concurrent_user, False
        raise DuplicateAccountError(
            "Google account conflicts with an existing Google identity."
        ) from exc
    except Exception:
        session.rollback()
        raise


def _resolve_owner_id(session: Session, user_id: Optional[uuid.UUID | str]) -> uuid.UUID:
    if user_id is None:
        return get_or_create_system_user(session, commit=False).id
    return _require_uuid(user_id, "user_id")


def _create_report_and_session(
    session: Session,
    *,
    session_uuid: uuid.UUID,
    owner_id: uuid.UUID,
    original_data: str,
    filename: Optional[str],
    content_type: Optional[str],
    status: str,
) -> AnalysisSession:
    text = original_data or ""
    report = MedicalReport(
        user_id=owner_id,
        filename=filename[:255] if filename else None,
        content_type=content_type[:128] if content_type else None,
        char_count=len(text),
        content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        extracted_text=text,
    )
    session.add(report)
    session.flush()

    analysis_session = AnalysisSession(
        id=session_uuid,
        user_id=owner_id,
        medical_report_id=report.id,
        status=status,
    )
    session.add(analysis_session)
    session.flush()
    return analysis_session


def create_analysis_record(
    session: Session,
    *,
    original_data: str,
    session_id: Optional[uuid.UUID | str] = None,
    user_id: Optional[uuid.UUID | str] = None,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    status: str = "running",
) -> AnalysisSession:
    """Create a MedicalReport and initial AnalysisSession record safely."""
    session_uuid = (
        _require_uuid(session_id, "session_id")
        if session_id is not None
        else uuid.uuid4()
    )
    try:
        owner_id = _resolve_owner_id(session, user_id)
        analysis_session = _create_report_and_session(
            session,
            session_uuid=session_uuid,
            owner_id=owner_id,
            original_data=original_data,
            filename=filename,
            content_type=content_type,
            status=status,
        )
        session.commit()
        session.refresh(analysis_session)
        return analysis_session
    except Exception:
        session.rollback()
        raise


def _load_or_create_session_for_write(
    session: Session,
    *,
    session_uuid: uuid.UUID,
    user_id: Optional[uuid.UUID | str],
    original_data: str,
    filename: Optional[str],
    content_type: Optional[str],
    initial_status: str,
) -> AnalysisSession:
    parsed_user_id = _require_uuid(user_id, "user_id") if user_id is not None else None
    existing = session.exec(
        select(AnalysisSession).where(AnalysisSession.id == session_uuid)
    ).first()
    if existing is not None:
        if parsed_user_id is not None and existing.user_id != parsed_user_id:
            raise PermissionError("Analysis session does not belong to the specified user.")
        return existing

    owner_id = _resolve_owner_id(session, parsed_user_id)
    return _create_report_and_session(
        session,
        session_uuid=session_uuid,
        owner_id=owner_id,
        original_data=original_data,
        filename=filename,
        content_type=content_type,
        status=initial_status,
    )


def _clear_session_children(session: Session, session_uuid: uuid.UUID) -> None:
    session.exec(delete(ValidationResult).where(ValidationResult.session_id == session_uuid))
    session.exec(delete(SpecialistReport).where(SpecialistReport.session_id == session_uuid))
    session.flush()


def _persist_specialists_and_layer1_validations(
    session: Session,
    *,
    session_uuid: uuid.UUID,
    specialist_results: Sequence[Mapping[str, Any]],
    specialist_validations: Mapping[str, Any],
    limitation_note: str,
) -> tuple[List[str], Dict[str, str]]:
    completed_roles: List[str] = []
    failed_map: Dict[str, str] = {}
    role_to_report_id: Dict[str, uuid.UUID] = {}

    for item in specialist_results:
        role = str(item.get("role") or "").strip()
        if not role:
            continue
        status = str(item.get("status") or "success").strip()
        provider = str(item.get("provider") or "unknown")[:64]
        model = str(item.get("model") or "unknown")[:128]
        report_text = item.get("report_text")
        error_message = _safe_text(item.get("error_message"))
        elapsed_ms = item.get("elapsed_ms")

        spec_row = SpecialistReport(
            session_id=session_uuid,
            role=role[:64],
            status=status[:32],
            provider=provider,
            model=model,
            report_text=report_text,
            error_message=error_message,
            elapsed_ms=int(elapsed_ms) if elapsed_ms is not None else None,
        )
        session.add(spec_row)
        session.flush()
        role_to_report_id[role] = spec_row.id

        if status == "success" and report_text is not None:
            completed_roles.append(role)
        else:
            failed_map[role] = error_message or "Specialist execution failed."

    for role, raw_val in specialist_validations.items():
        val_dict = _to_mapping(raw_val)
        if not val_dict:
            continue
        issues = list(val_dict.get("issues") or [])
        checked_fields = [str(f) for f in (val_dict.get("checked_fields") or [])]
        val_row = ValidationResult(
            session_id=session_uuid,
            specialist_report_id=role_to_report_id.get(role),
            layer="layer1_specialist",
            role=role[:64],
            status=str(val_dict.get("status") or "pass")[:16],
            warning_count=int(val_dict.get("warning_count", 0)),
            failure_count=int(val_dict.get("failure_count", 0)),
            issue_count=int(val_dict.get("issue_count", len(issues))),
            word_count=(
                int(val_dict["word_count"])
                if val_dict.get("word_count") is not None
                else None
            ),
            has_substantive_findings=val_dict.get("has_substantive_findings"),
            quality_label=None,
            checked_fields_json=checked_fields,
            issues_json=issues,
            limitation_note=str(val_dict.get("limitation_note") or limitation_note),
        )
        session.add(val_row)

    return completed_roles, failed_map


def save_completed_analysis(
    session: Session,
    *,
    session_id: uuid.UUID | str,
    consensus_text: str,
    traces_text: str,
    compact_chat_context: str,
    provider_summary: str,
    specialist_results: Sequence[Mapping[str, Any]],
    specialist_validations: Mapping[str, Any],
    final_validation: Any,
    overall_summary: Any,
    user_id: Optional[uuid.UUID | str] = None,
    original_data: str = "",
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    aggregator_provider: Optional[str] = None,
    aggregator_model: Optional[str] = None,
    failed_agents: Optional[Mapping[str, str]] = None,
    limitation_note: str = VALIDATION_LIMITATION_NOTE,
) -> AnalysisSession:
    """Persist a completed (or partially failed) analysis, specialists, and validations."""
    session_uuid = _require_uuid(session_id, "session_id")
    final_val_dict = _to_mapping(final_validation)
    summary_dict = _to_mapping(overall_summary)

    try:
        analysis_session = _load_or_create_session_for_write(
            session,
            session_uuid=session_uuid,
            user_id=user_id,
            original_data=original_data,
            filename=filename,
            content_type=content_type,
            initial_status="running",
        )
        _clear_session_children(session, session_uuid)

        completed_roles, persisted_failures = _persist_specialists_and_layer1_validations(
            session,
            session_uuid=session_uuid,
            specialist_results=specialist_results,
            specialist_validations=specialist_validations,
            limitation_note=limitation_note,
        )
        merged_failures: Dict[str, str] = dict(persisted_failures)
        if failed_agents:
            for role, msg in failed_agents.items():
                merged_failures[role] = _safe_text(msg) or "Specialist execution failed."

        session_status = (
            "completed_with_partial_failures" if merged_failures else "completed"
        )
        analysis_session.status = session_status
        analysis_session.consensus_text = consensus_text
        analysis_session.traces_text = traces_text
        analysis_session.compact_chat_context = compact_chat_context
        analysis_session.provider_summary = provider_summary
        analysis_session.aggregator_provider = (
            aggregator_provider[:64] if aggregator_provider else None
        )
        analysis_session.aggregator_model = (
            aggregator_model[:128] if aggregator_model else None
        )
        analysis_session.completed_agents_json = completed_roles
        analysis_session.failed_agents_json = merged_failures
        analysis_session.overall_quality_status = str(
            summary_dict.get("status", final_val_dict.get("status", "pass"))
        )[:16]
        analysis_session.overall_quality_label = str(
            summary_dict.get(
                "quality_label",
                final_val_dict.get("quality_label", "Quality-checked (0 warnings)"),
            )
        )[:128]
        analysis_session.warning_count = int(summary_dict.get("warning_count", 0))
        analysis_session.failure_count = int(summary_dict.get("failure_count", 0))
        analysis_session.issue_count = int(summary_dict.get("issue_count", 0))
        analysis_session.overall_summary_json = summary_dict
        analysis_session.limitation_note = str(
            summary_dict.get("limitation_note") or limitation_note
        )
        analysis_session.error_message = None
        analysis_session.completed_at = _utc_now()

        final_issues = list(final_val_dict.get("issues") or [])
        final_checked = [str(f) for f in (final_val_dict.get("checked_fields") or [])]
        session.add(
            ValidationResult(
                session_id=session_uuid,
                specialist_report_id=None,
                layer="layer2_final",
                role="MultidisciplinaryTeam",
                status=str(final_val_dict.get("status") or "pass")[:16],
                warning_count=int(final_val_dict.get("warning_count", 0)),
                failure_count=int(final_val_dict.get("failure_count", 0)),
                issue_count=int(final_val_dict.get("issue_count", len(final_issues))),
                word_count=None,
                has_substantive_findings=None,
                quality_label=str(
                    final_val_dict.get("quality_label", analysis_session.overall_quality_label)
                )[:128],
                checked_fields_json=final_checked,
                issues_json=final_issues,
                limitation_note=str(
                    final_val_dict.get("limitation_note") or limitation_note
                ),
            )
        )

        session.commit()
        session.refresh(analysis_session)
        return analysis_session
    except Exception:
        session.rollback()
        raise


def save_failed_analysis(
    session: Session,
    *,
    session_id: uuid.UUID | str,
    error_message: str,
    user_id: Optional[uuid.UUID | str] = None,
    original_data: str = "",
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
    specialist_results: Sequence[Mapping[str, Any]] = (),
    specialist_validations: Optional[Mapping[str, Any]] = None,
    failed_agents: Optional[Mapping[str, str]] = None,
    provider_summary: Optional[str] = None,
    aggregator_provider: Optional[str] = None,
    aggregator_model: Optional[str] = None,
    traces_text: Optional[str] = None,
    limitation_note: str = VALIDATION_LIMITATION_NOTE,
) -> AnalysisSession:
    """Persist a failed analysis session along with any partial specialist outcomes."""
    session_uuid = _require_uuid(session_id, "session_id")
    safe_error = _safe_text(error_message) or "Analysis failed."

    try:
        analysis_session = _load_or_create_session_for_write(
            session,
            session_uuid=session_uuid,
            user_id=user_id,
            original_data=original_data,
            filename=filename,
            content_type=content_type,
            initial_status="failed",
        )
        _clear_session_children(session, session_uuid)

        completed_roles, persisted_failures = _persist_specialists_and_layer1_validations(
            session,
            session_uuid=session_uuid,
            specialist_results=specialist_results,
            specialist_validations=specialist_validations or {},
            limitation_note=limitation_note,
        )
        merged_failures: Dict[str, str] = dict(persisted_failures)
        if failed_agents:
            for role, msg in failed_agents.items():
                merged_failures[role] = _safe_text(msg) or "Specialist execution failed."

        analysis_session.status = "failed"
        analysis_session.traces_text = traces_text
        analysis_session.provider_summary = provider_summary
        analysis_session.aggregator_provider = (
            aggregator_provider[:64] if aggregator_provider else None
        )
        analysis_session.aggregator_model = (
            aggregator_model[:128] if aggregator_model else None
        )
        analysis_session.completed_agents_json = completed_roles
        analysis_session.failed_agents_json = merged_failures
        analysis_session.overall_quality_status = "fail"
        analysis_session.overall_quality_label = "Analysis failed"
        analysis_session.warning_count = 0
        analysis_session.failure_count = len(merged_failures) or 1
        analysis_session.issue_count = analysis_session.failure_count
        analysis_session.overall_summary_json = {
            "status": "fail",
            "error": safe_error,
            "failed_agents": merged_failures,
        }
        analysis_session.limitation_note = limitation_note
        analysis_session.error_message = safe_error
        analysis_session.completed_at = _utc_now()

        session.commit()
        session.refresh(analysis_session)
        return analysis_session
    except Exception:
        session.rollback()
        raise


def get_session_context(
    session: Session,
    session_id: uuid.UUID | str,
    user_id: Optional[uuid.UUID | str] = None,
    *,
    include_incomplete: bool = False,
) -> Optional[Dict[str, Any]]:
    """Load session artifacts for /download_log and /chat with optional ownership check."""
    session_uuid = _parse_uuid(session_id)
    if session_uuid is None:
        return None

    stmt = select(AnalysisSession).where(AnalysisSession.id == session_uuid)
    if user_id is not None:
        owner_uuid = _parse_uuid(user_id)
        if owner_uuid is None:
            return None
        stmt = stmt.where(AnalysisSession.user_id == owner_uuid)

    analysis_session = session.exec(stmt).first()
    if analysis_session is None:
        return None

    if not include_incomplete and analysis_session.status not in COMPLETED_SESSION_STATUSES:
        return None

    report = session.exec(
        select(MedicalReport).where(MedicalReport.id == analysis_session.medical_report_id)
    ).first()
    spec_rows = list(
        session.exec(
            select(SpecialistReport).where(SpecialistReport.session_id == session_uuid)
        ).all()
    )
    val_rows = list(
        session.exec(
            select(ValidationResult).where(ValidationResult.session_id == session_uuid)
        ).all()
    )

    original_reports: Dict[str, str] = {}
    failed_agents: Dict[str, str] = dict(analysis_session.failed_agents_json or {})
    for spec in spec_rows:
        if spec.status == "success" and spec.report_text is not None:
            original_reports[spec.role] = spec.report_text
        elif spec.status != "success" and spec.role not in failed_agents:
            failed_agents[spec.role] = spec.error_message or "Specialist execution failed."

    specialist_validation: Dict[str, Dict[str, Any]] = {}
    final_validation: Dict[str, Any] = {}
    for val in val_rows:
        if val.layer == "layer1_specialist" and val.role:
            specialist_validation[val.role] = {
                "role": val.role,
                "status": val.status,
                "warning_count": val.warning_count,
                "failure_count": val.failure_count,
                "issue_count": val.issue_count,
                "issues": list(val.issues_json or []),
                "checked_fields": list(val.checked_fields_json or []),
                "word_count": val.word_count or 0,
                "has_substantive_findings": (
                    True
                    if val.has_substantive_findings is None
                    else val.has_substantive_findings
                ),
                "limitation_note": val.limitation_note,
            }
        elif val.layer == "layer2_final":
            final_validation = {
                "status": val.status,
                "warning_count": val.warning_count,
                "failure_count": val.failure_count,
                "issue_count": val.issue_count,
                "issues": list(val.issues_json or []),
                "checked_fields": list(val.checked_fields_json or []),
                "quality_label": val.quality_label or analysis_session.overall_quality_label,
                "limitation_note": val.limitation_note,
            }

    overall_summary = dict(analysis_session.overall_summary_json or {})
    if not overall_summary:
        overall_summary = {
            "status": analysis_session.overall_quality_status,
            "warning_count": analysis_session.warning_count,
            "failure_count": analysis_session.failure_count,
            "issue_count": analysis_session.issue_count,
            "quality_label": analysis_session.overall_quality_label,
            "limitation_note": analysis_session.limitation_note,
        }

    quality_report = {
        "status": analysis_session.overall_quality_status,
        "label": analysis_session.overall_quality_label,
        "warning_count": analysis_session.warning_count,
        "failure_count": analysis_session.failure_count,
        "issue_count": analysis_session.issue_count,
        "overall_summary": overall_summary,
        "final_validation": final_validation,
        "specialist_validation": specialist_validation,
        "limitation_note": analysis_session.limitation_note,
    }

    return {
        "session_id": str(analysis_session.id),
        "user_id": str(analysis_session.user_id),
        "status": analysis_session.status,
        "original_data": report.extracted_text if report is not None else "",
        "traces": analysis_session.traces_text or "",
        "original_reports": original_reports,
        "consensus": analysis_session.consensus_text or "",
        "compact_chat_context": analysis_session.compact_chat_context or "",
        "completed_agents": list(analysis_session.completed_agents_json or original_reports.keys()),
        "failed_agents": failed_agents,
        "provider_summary": analysis_session.provider_summary or "",
        "quality_report": quality_report,
        "error_message": analysis_session.error_message,
    }


def add_chat_message(
    session: Session,
    *,
    session_id: uuid.UUID | str,
    sender_role: str,
    content: str,
    user_id: Optional[uuid.UUID | str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    commit: bool = True,
) -> ChatMessage:
    """Persist a single user or assistant chat turn linked to an AnalysisSession."""
    session_uuid = _require_uuid(session_id, "session_id")
    role = sender_role.strip().lower()
    if role not in ("user", "assistant"):
        raise ValueError("sender_role must be 'user' or 'assistant'.")
    if not content or not content.strip():
        raise ValueError("Chat message content cannot be empty.")

    stmt = select(AnalysisSession).where(AnalysisSession.id == session_uuid)
    parsed_user_id = _require_uuid(user_id, "user_id") if user_id is not None else None
    analysis_session = session.exec(stmt).first()
    if analysis_session is None:
        raise ValueError("Analysis session not found.")
    if parsed_user_id is not None and analysis_session.user_id != parsed_user_id:
        raise PermissionError("Analysis session does not belong to the specified user.")

    owner_id = parsed_user_id if parsed_user_id is not None else analysis_session.user_id
    chat_msg = ChatMessage(
        session_id=analysis_session.id,
        user_id=owner_id,
        sender_role=role,
        content=content,
        provider=provider[:64] if provider else None,
        model=model[:128] if model else None,
    )
    session.add(chat_msg)
    if commit:
        _commit_with_rollback(session)
        session.refresh(chat_msg)
    else:
        session.flush()
    return chat_msg


def list_chat_messages(
    session: Session,
    session_id: uuid.UUID | str,
    user_id: Optional[uuid.UUID | str] = None,
) -> List[ChatMessage]:
    """Return ordered chat messages for a session with optional ownership check."""
    session_uuid = _parse_uuid(session_id)
    if session_uuid is None:
        return []

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.session_id == session_uuid)
        .order_by(ChatMessage.created_at)
    )
    if user_id is not None:
        owner_uuid = _parse_uuid(user_id)
        if owner_uuid is None:
            return []
        stmt = stmt.where(ChatMessage.user_id == owner_uuid)

    return list(session.exec(stmt).all())
