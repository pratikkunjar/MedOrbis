"""FastAPI backend for the OctoChains medical multi-agent diagnostic demo."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi import Depends, FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import prompts
from agents import (
    Cardiologist,
    MultidisciplinaryTeam,
    Neurologist,
    Psychologist,
    Pulmonologist,
)
from auth import (
    AuthConfigurationError,
    AuthenticatedUser,
    InvalidCredentialsError,
    create_access_token,
    get_current_user,
    hash_password,
    normalize_and_validate_email,
    validate_password,
    verify_google_id_token,
    verify_password,
)
from chat_context import (
    build_compact_chat_context,
    build_compact_chat_context_from_session,
)
from config import (
    build_agent_config,
    collect_secret_values,
    load_all_agent_configs,
    load_auth_config,
    load_environment,
    sanitize_error_message,
)
from database.repositories import (
    DuplicateAccountError,
    add_chat_message,
    create_analysis_record,
    create_local_user,
    get_local_user_by_email,
    get_or_create_google_user,
    get_session_context,
    list_chat_messages,
    save_completed_analysis,
    save_failed_analysis,
)
from database.session import session_scope
from llm_factory import LLMError, LLMFactory
from validation import (
    SpecialistValidationResult,
    VALIDATION_LIMITATION_NOTE,
    summarize_overall_quality,
    validate_final_consensus,
    validate_specialist_report,
)

load_environment()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("octochains.webapp")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="OctoChains Medical Multi-Agent System")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _ndjson_line(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _decode_report_bytes(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("utf-8", errors="replace")


def _safe_error(exc: Exception, configs: Dict[str, Any] | None = None) -> str:
    secrets = collect_secret_values(configs)
    return sanitize_error_message(str(exc), secrets)


def _safe_db_error(exc: Exception, report_text: str = "") -> str:
    """Sanitize database errors without exposing credentials or medical report text."""
    raw = str(exc).split("[SQL:", 1)[0].split("[parameters:", 1)[0].strip()
    if not raw:
        raw = type(exc).__name__
    sanitized = sanitize_error_message(raw, collect_secret_values())
    trimmed_report = (report_text or "").strip()
    if trimmed_report and len(trimmed_report) >= 8 and trimmed_report in sanitized:
        sanitized = sanitized.replace(trimmed_report, "[REDACTED_REPORT]")
    return sanitized


def _build_specialist_records(
    specialists: Sequence[Any],
    original_agent_reports: Dict[str, str],
    failed_agents: Dict[str, str],
    specialist_models: Dict[str, str],
    agent_timings: Dict[str, int],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for agent in specialists:
        role = agent.role
        provider = agent.llm_config.provider
        model = specialist_models.get(role) or agent.llm_config.model
        elapsed_ms = agent_timings.get(role)
        if role in original_agent_reports:
            records.append({
                "role": role,
                "status": "success",
                "provider": provider,
                "model": model,
                "report_text": original_agent_reports[role],
                "error_message": None,
                "elapsed_ms": elapsed_ms,
            })
        elif role in failed_agents:
            records.append({
                "role": role,
                "status": "failed",
                "provider": provider,
                "model": model,
                "report_text": None,
                "error_message": failed_agents[role],
                "elapsed_ms": elapsed_ms,
            })
    return records


def _build_traces_text(
    specialists: Sequence[Any],
    original_agent_reports: Dict[str, str],
    failed_agents: Dict[str, str],
    specialist_models: Dict[str, str],
    specialist_validations: Dict[str, SpecialistValidationResult],
) -> str:
    trace_sections: List[str] = []
    for agent in specialists:
        role = agent.role
        used_model = specialist_models.get(role) or agent.llm_config.model
        if role in original_agent_reports:
            val_res = specialist_validations.get(role)
            q_tag = (
                f" | quality={val_res.status} ({val_res.warning_count} warnings, {val_res.failure_count} failures)"
                if val_res
                else ""
            )
            trace_sections.append(
                f"--- {role} ({agent.llm_config.provider}/{used_model}{q_tag}) ---\n"
                f"{original_agent_reports[role]}"
            )
        elif role in failed_agents:
            trace_sections.append(
                f"--- {role} ({agent.llm_config.provider}/{used_model}) [FAILED] ---\n"
                f"{failed_agents[role]}"
            )
    return "\n\n".join(trace_sections)


def _build_provider_summary(
    specialists: Sequence[Any],
    specialist_models: Dict[str, str],
    aggregator: Any,
    aggregator_model: str,
) -> str:
    specialist_part = ", ".join(
        f"{agent.role}={agent.llm_config.provider}:{specialist_models.get(agent.role) or agent.llm_config.model}"
        for agent in specialists
    )
    return f"{specialist_part}, {aggregator.role}={aggregator.llm_config.provider}:{aggregator_model}"


def _persist_analysis_start(
    *,
    session_id: str,
    user_id: uuid.UUID,
    patient_data: str,
    filename: Optional[str],
    content_type: Optional[str],
) -> None:
    try:
        with session_scope() as db_session:
            create_analysis_record(
                db_session,
                session_id=session_id,
                user_id=user_id,
                original_data=patient_data,
                filename=filename,
                content_type=content_type,
                status="running",
            )
    except Exception as exc:
        logger.warning(
            "Database start persistence skipped for session %s: %s",
            session_id,
            _safe_db_error(exc, patient_data),
        )


def _persist_completed_analysis(
    *,
    session_id: str,
    user_id: uuid.UUID,
    patient_data: str,
    filename: Optional[str],
    content_type: Optional[str],
    consensus: str,
    traces_text: str,
    compact_chat_context: str,
    provider_summary: str,
    aggregator_provider: str,
    aggregator_model: str,
    specialist_records: Sequence[Dict[str, Any]],
    specialist_validations: Dict[str, SpecialistValidationResult],
    final_validation: Any,
    overall_summary: Any,
    failed_agents: Dict[str, str],
) -> None:
    try:
        with session_scope() as db_session:
            save_completed_analysis(
                db_session,
                session_id=session_id,
                user_id=user_id,
                original_data=patient_data,
                filename=filename,
                content_type=content_type,
                consensus_text=consensus,
                traces_text=traces_text,
                compact_chat_context=compact_chat_context,
                provider_summary=provider_summary,
                aggregator_provider=aggregator_provider,
                aggregator_model=aggregator_model,
                specialist_results=specialist_records,
                specialist_validations=specialist_validations,
                final_validation=final_validation,
                overall_summary=overall_summary,
                failed_agents=failed_agents,
            )
    except Exception as exc:
        logger.error(
            "Database completion persistence failed for session %s: %s",
            session_id,
            _safe_db_error(exc, patient_data),
        )


def _persist_failed_analysis(
    *,
    session_id: str,
    user_id: uuid.UUID,
    patient_data: str,
    filename: Optional[str],
    content_type: Optional[str],
    error_message: str,
    specialist_records: Sequence[Dict[str, Any]],
    specialist_validations: Dict[str, SpecialistValidationResult],
    failed_agents: Dict[str, str],
    traces_text: str,
    provider_summary: Optional[str] = None,
    aggregator_provider: Optional[str] = None,
    aggregator_model: Optional[str] = None,
) -> None:
    try:
        with session_scope() as db_session:
            save_failed_analysis(
                db_session,
                session_id=session_id,
                user_id=user_id,
                original_data=patient_data,
                filename=filename,
                content_type=content_type,
                error_message=error_message,
                specialist_results=specialist_records,
                specialist_validations=specialist_validations,
                failed_agents=failed_agents,
                provider_summary=provider_summary,
                aggregator_provider=aggregator_provider,
                aggregator_model=aggregator_model,
                traces_text=traces_text,
            )
    except Exception as exc:
        logger.error(
            "Database failure persistence failed for session %s: %s",
            session_id,
            _safe_db_error(exc, patient_data),
        )


class RegisterRequest(BaseModel):
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class GoogleSignInRequest(BaseModel):
    id_token: Optional[str] = None
    credential: Optional[str] = None


def _serialize_user(user: Any) -> Dict[str, Any]:
    return {
        "id": str(user.id),
        "email": user.email,
        "auth_provider": user.auth_provider,
    }


@app.post("/auth/register")
async def register_user(payload: RegisterRequest):
    try:
        normalized_email = normalize_and_validate_email(payload.email)
        validate_password(payload.password)
        password_hash = hash_password(payload.password)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    try:
        with session_scope() as db_session:
            user = create_local_user(
                db_session,
                email=normalized_email,
                hashed_password=password_hash,
            )
            return JSONResponse(_serialize_user(user), status_code=201)
    except DuplicateAccountError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except Exception as exc:
        safe_msg = _safe_db_error(exc)
        logger.error("User registration failed: %s", safe_msg)
        return JSONResponse(
            {"error": f"Registration failed: {safe_msg}"},
            status_code=503,
        )


@app.post("/auth/login")
async def login_user(payload: LoginRequest):
    try:
        normalized_email = normalize_and_validate_email(payload.email)
    except ValueError:
        return JSONResponse({"error": "Invalid email or password."}, status_code=401)

    if not payload.password:
        return JSONResponse({"error": "Invalid email or password."}, status_code=401)

    try:
        with session_scope() as db_session:
            user = get_local_user_by_email(db_session, normalized_email)
            if (
                user is None
                or not user.is_active
                or not verify_password(payload.password, user.hashed_password)
            ):
                return JSONResponse({"error": "Invalid email or password."}, status_code=401)
            user_data = _serialize_user(user)
            token, expires_in = create_access_token(user)
    except AuthConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:
        safe_msg = _safe_db_error(exc)
        logger.error("Login database error: %s", safe_msg)
        return JSONResponse({"error": f"Login failed: {safe_msg}"}, status_code=503)

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": user_data,
    }


@app.get("/auth/config")
async def auth_config():
    load_environment()
    cfg = load_auth_config()
    return {
        "google_client_id": cfg.google_client_id or "",
    }


@app.post("/auth/google")
async def google_sign_in(payload: GoogleSignInRequest):
    raw_token = (payload.id_token or payload.credential or "").strip()
    try:
        identity = verify_google_id_token(raw_token)
    except AuthConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except InvalidCredentialsError as exc:
        return JSONResponse({"error": str(exc)}, status_code=401)

    try:
        with session_scope() as db_session:
            user, _created = get_or_create_google_user(
                db_session,
                google_sub=identity.sub,
                email=identity.email,
                full_name=identity.full_name,
            )
            if not user.is_active:
                return JSONResponse({"error": "User account is inactive."}, status_code=401)
            user_data = _serialize_user(user)
            token, expires_in = create_access_token(user)
    except DuplicateAccountError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except AuthConfigurationError as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)
    except Exception as exc:
        safe_msg = _safe_db_error(exc)
        logger.error("Google sign-in persistence error: %s", safe_msg)
        return JSONResponse({"error": f"Google sign-in failed: {safe_msg}"}, status_code=503)

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": user_data,
    }


@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")


@app.get("/health")
async def health():
    configs = load_all_agent_configs()
    return {
        "status": "ok",
        "agents": {
            role: cfg.safe_metadata()
            for role, cfg in configs.items()
        },
    }


@app.post("/analyze")
async def analyze_report(
    file: UploadFile = File(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    content = await file.read()
    patient_data = _decode_report_bytes(content).strip()
    if not patient_data:
        return JSONResponse(
            {"error": "Uploaded medical report is empty."},
            status_code=400,
        )

    session_id = str(uuid.uuid4())
    owner_user_id = current_user.id
    report_filename = file.filename
    report_content_type = file.content_type
    configs = load_all_agent_configs()

    async def generate_stream():
        specialists = [
            Cardiologist(config=configs["Cardiologist"]),
            Psychologist(config=configs["Psychologist"]),
            Pulmonologist(config=configs["Pulmonologist"]),
            Neurologist(config=configs["Neurologist"]),
        ]
        aggregator = MultidisciplinaryTeam(config=configs["MultidisciplinaryTeam"])

        event_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        original_agent_reports: Dict[str, str] = {}
        specialist_validations: Dict[str, SpecialistValidationResult] = {}
        failed_agents: Dict[str, str] = {}
        agent_timings: Dict[str, int] = {}
        specialist_models: Dict[str, str] = {}

        _persist_analysis_start(
            session_id=session_id,
            user_id=owner_user_id,
            patient_data=patient_data,
            filename=report_filename,
            content_type=report_content_type,
        )

        yield _ndjson_line({
            "type": "session_started",
            "session_id": session_id,
            "agents": [
                {
                    "role": agent.role,
                    "provider": agent.llm_config.provider,
                    "model": agent.llm_config.model,
                }
                for agent in specialists
            ],
        })

        async def run_specialist(agent):
            started_at = time.perf_counter()
            provider = agent.llm_config.provider
            model = agent.llm_config.model

            await event_queue.put({
                "type": "agent_started",
                "role": agent.role,
                "provider": provider,
                "model": model,
            })
            await event_queue.put({
                "type": "agent_processing",
                "role": agent.role,
                "provider": provider,
                "model": model,
            })

            try:
                result = await agent.aexecute(patient_data)
                elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                selected_model = agent.llm_client.active_model
                specialist_models[agent.role] = selected_model
                original_agent_reports[agent.role] = result

                # Layer 1: Deterministic specialist validation (never drops report)
                val_res = validate_specialist_report(agent.role, result, patient_data)
                specialist_validations[agent.role] = val_res
                if val_res.status == "pass":
                    logger.info(
                        "Agent %s validation=pass (0 warnings) [%s/%s]",
                        agent.role,
                        provider,
                        selected_model,
                    )
                else:
                    logger.warning(
                        "Agent %s validation=%s (%d warnings, %d failures) [%s/%s]: %s",
                        agent.role,
                        val_res.status,
                        val_res.warning_count,
                        val_res.failure_count,
                        provider,
                        selected_model,
                        "; ".join(i.message for i in val_res.issues),
                    )

                agent_timings[agent.role] = elapsed_ms
                logger.info(
                    "Agent %s completed using %s/%s in %dms",
                    agent.role,
                    provider,
                    selected_model,
                    elapsed_ms,
                )
                await event_queue.put({
                    "type": "agent_done",
                    "role": agent.role,
                    "result": result,
                    "provider": provider,
                    "model": selected_model,
                    "elapsed_ms": elapsed_ms,
                })
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - started_at) * 1000)
                selected_model = agent.llm_client.active_model
                specialist_models[agent.role] = selected_model
                safe_msg = _safe_error(exc, configs)
                failed_agents[agent.role] = safe_msg
                agent_timings[agent.role] = elapsed_ms
                logger.error("Agent %s failed (%s/%s): %s", agent.role, provider, selected_model, safe_msg)
                await event_queue.put({
                    "type": "agent_failed",
                    "role": agent.role,
                    "error": safe_msg,
                    "provider": provider,
                    "model": selected_model,
                    "elapsed_ms": elapsed_ms,
                })
            finally:
                await agent.llm_client.aclose()
                await event_queue.put({"type": "_task_finished", "role": agent.role})

        tasks = [asyncio.create_task(run_specialist(agent)) for agent in specialists]

        try:
            finished_count = 0
            total_specialists = len(specialists)
            while finished_count < total_specialists:
                event = await event_queue.get()
                if event["type"] == "_task_finished":
                    finished_count += 1
                    continue
                yield _ndjson_line(event)

            # Wait for all specialist tasks to be cleanly finalized
            await asyncio.gather(*tasks, return_exceptions=True)

            # Never invoke Aggregator if zero specialist reports succeeded
            if not original_agent_reports:
                error_summary = (
                    "All specialist agents failed to produce an analysis. "
                    "Please check your API keys, model names, and provider connectivity."
                )
                specialist_records = _build_specialist_records(
                    specialists,
                    original_agent_reports,
                    failed_agents,
                    specialist_models,
                    agent_timings,
                )
                traces_text = _build_traces_text(
                    specialists,
                    original_agent_reports,
                    failed_agents,
                    specialist_models,
                    specialist_validations,
                )
                _persist_failed_analysis(
                    session_id=session_id,
                    user_id=owner_user_id,
                    patient_data=patient_data,
                    filename=report_filename,
                    content_type=report_content_type,
                    error_message=error_summary,
                    specialist_records=specialist_records,
                    specialist_validations=specialist_validations,
                    failed_agents=failed_agents,
                    traces_text=traces_text,
                )
                yield _ndjson_line({
                    "type": "error",
                    "session_id": session_id,
                    "error": error_summary,
                    "failed_agents": failed_agents,
                })
                return

            yield _ndjson_line({
                "type": "aggregator_started",
                "role": aggregator.role,
                "provider": aggregator.llm_config.provider,
                "model": aggregator.llm_config.model,
                "completed_agents": list(original_agent_reports.keys()),
                "failed_agents": failed_agents,
            })

            aggregator_model = aggregator.llm_config.model
            try:
                consensus = await aggregator.aexecute(
                    original_agent_reports,
                    failed_agents=failed_agents,
                    specialist_validations=specialist_validations,
                )
                aggregator_model = aggregator.llm_client.active_model
                logger.info(
                    "Aggregator %s completed using %s/%s",
                    aggregator.role,
                    aggregator.llm_config.provider,
                    aggregator_model,
                )
            except Exception as exc:
                aggregator_model = aggregator.llm_client.active_model
                safe_msg = _safe_error(exc, configs)
                logger.error(
                    "Aggregator %s failed (%s/%s): %s",
                    aggregator.role,
                    aggregator.llm_config.provider,
                    aggregator_model,
                    safe_msg,
                )
                specialist_records = _build_specialist_records(
                    specialists,
                    original_agent_reports,
                    failed_agents,
                    specialist_models,
                    agent_timings,
                )
                traces_text = _build_traces_text(
                    specialists,
                    original_agent_reports,
                    failed_agents,
                    specialist_models,
                    specialist_validations,
                )
                provider_summary = _build_provider_summary(
                    specialists,
                    specialist_models,
                    aggregator,
                    aggregator_model,
                )
                _persist_failed_analysis(
                    session_id=session_id,
                    user_id=owner_user_id,
                    patient_data=patient_data,
                    filename=report_filename,
                    content_type=report_content_type,
                    error_message=f"MultidisciplinaryTeam aggregation failed: {safe_msg}",
                    specialist_records=specialist_records,
                    specialist_validations=specialist_validations,
                    failed_agents=failed_agents,
                    traces_text=traces_text,
                    provider_summary=provider_summary,
                    aggregator_provider=aggregator.llm_config.provider,
                    aggregator_model=aggregator_model,
                )
                yield _ndjson_line({
                    "type": "error",
                    "session_id": session_id,
                    "error": f"MultidisciplinaryTeam aggregation failed: {safe_msg}",
                    "completed_agents": list(original_agent_reports.keys()),
                    "failed_agents": failed_agents,
                })
                return
            finally:
                await aggregator.llm_client.aclose()

            # Layer 2: Deterministic final consensus validation (backend only)
            final_validation = validate_final_consensus(
                consensus,
                original_specialist_reports=original_agent_reports,
                failed_agents=failed_agents,
                source_report=patient_data,
                specialist_validations=specialist_validations,
            )
            overall_summary = summarize_overall_quality(
                specialist_validations,
                final_validation,
            )

            if overall_summary.status == "pass":
                logger.info(
                    "Overall quality status=%s (%s)",
                    overall_summary.status,
                    overall_summary.quality_label,
                )
            else:
                logger.warning(
                    "Overall quality status=%s (%s) [specialist: %d warn/%d fail | final: %d warn/%d fail]",
                    overall_summary.status,
                    overall_summary.quality_label,
                    overall_summary.specialist_warning_count,
                    overall_summary.specialist_failure_count,
                    overall_summary.final_warning_count,
                    overall_summary.final_failure_count,
                )

            quality_report = {
                "status": overall_summary.status,
                "label": overall_summary.quality_label,
                "warning_count": overall_summary.warning_count,
                "failure_count": overall_summary.failure_count,
                "issue_count": overall_summary.issue_count,
                "overall_summary": overall_summary.to_dict(),
                "final_validation": final_validation.to_dict(),
                "specialist_validation": {
                    role: res.to_dict()
                    for role, res in specialist_validations.items()
                },
                "limitation_note": VALIDATION_LIMITATION_NOTE,
            }

            traces_text = _build_traces_text(
                specialists,
                original_agent_reports,
                failed_agents,
                specialist_models,
                specialist_validations,
            )
            specialist_records = _build_specialist_records(
                specialists,
                original_agent_reports,
                failed_agents,
                specialist_models,
                agent_timings,
            )
            provider_summary = _build_provider_summary(
                specialists,
                specialist_models,
                aggregator,
                aggregator_model,
            )
            compact_chat_context = build_compact_chat_context(
                original_data=patient_data,
                original_reports=original_agent_reports,
                consensus=consensus,
                failed_agents=failed_agents,
                quality_report=quality_report,
            )

            _persist_completed_analysis(
                session_id=session_id,
                user_id=owner_user_id,
                patient_data=patient_data,
                filename=report_filename,
                content_type=report_content_type,
                consensus=consensus,
                traces_text=traces_text,
                compact_chat_context=compact_chat_context,
                provider_summary=provider_summary,
                aggregator_provider=aggregator.llm_config.provider,
                aggregator_model=aggregator_model,
                specialist_records=specialist_records,
                specialist_validations=specialist_validations,
                final_validation=final_validation,
                overall_summary=overall_summary,
                failed_agents=failed_agents,
            )

            yield _ndjson_line({
                "type": "consensus",
                "session_id": session_id,
                "consensus": consensus,
                "model": aggregator_model,
                "completed_agents": list(original_agent_reports.keys()),
                "failed_agents": failed_agents,
            })
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()

    return StreamingResponse(generate_stream(), media_type="application/x-ndjson")


def _parse_valid_uuid(value: str) -> Optional[uuid.UUID]:
    cleaned = (value or "").strip()
    if not cleaned:
        return None
    try:
        return uuid.UUID(cleaned)
    except ValueError:
        return None


def _load_completed_session_context(
    session_id: str,
    *,
    user_id: uuid.UUID,
    include_chat_history: bool = False,
) -> tuple[Optional[Dict[str, Any]], List[Any], bool, Optional[str]]:
    """Resolve completed session context from Neon DB scoped to authenticated user."""
    if _parse_valid_uuid(session_id) is None:
        return None, [], False, None

    try:
        with session_scope() as db_session:
            context = get_session_context(
                db_session,
                session_id,
                user_id=user_id,
            )
            if context is not None:
                prior_messages = (
                    list_chat_messages(db_session, session_id, user_id=user_id)
                    if include_chat_history
                    else []
                )
                return context, prior_messages, True, None
    except Exception as exc:
        safe_msg = _safe_db_error(exc)
        logger.error("Database lookup failed for session %s: %s", session_id, safe_msg)
        return None, [], False, safe_msg

    return None, [], False, None


def _persist_chat_turn(
    *,
    session_id: str,
    user_id: uuid.UUID,
    user_message: str,
    assistant_reply: str,
    provider: str,
    model: str,
) -> None:
    with session_scope() as db_session:
        add_chat_message(
            db_session,
            session_id=session_id,
            user_id=user_id,
            sender_role="user",
            content=user_message,
            commit=False,
        )
        add_chat_message(
            db_session,
            session_id=session_id,
            user_id=user_id,
            sender_role="assistant",
            content=assistant_reply,
            provider=provider,
            model=model,
            commit=False,
        )


@app.get("/download_log/{session_id}")
async def download_log(
    session_id: str,
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    context, _, _, db_error = _load_completed_session_context(
        session_id,
        user_id=current_user.id,
    )
    if db_error is not None:
        return JSONResponse({"error": f"Database error: {db_error}"}, status_code=503)
    if not context:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status_label = (
        "COMPLETED_WITH_PARTIAL_FAILURES"
        if context.get("failed_agents")
        else "COMPLETED"
    )
    quality_report = context.get("quality_report") or {}
    overall_summary = quality_report.get("overall_summary") or {}
    overall_status = str(overall_summary.get("status", quality_report.get("status", "unknown"))).upper()
    quality_label = quality_report.get("label", "Quality-checked (0 warnings)")
    final_val = quality_report.get("final_validation") or {}
    spec_vals = quality_report.get("specialist_validation") or {}

    quality_lines = [
        f"Overall Result Label: {quality_label}",
        f"Overall Quality Status: {overall_status}",
        (
            f"Combined Counts: warnings={overall_summary.get('warning_count', quality_report.get('warning_count', 0))} | "
            f"failures={overall_summary.get('failure_count', quality_report.get('failure_count', 0))} | "
            f"total_issues={overall_summary.get('issue_count', quality_report.get('issue_count', 0))}"
        ),
        f"Limitation: {quality_report.get('limitation_note', VALIDATION_LIMITATION_NOTE)}",
        "",
        "Layer 1 (Specialist Validation):",
    ]
    for s_role, s_info in spec_vals.items():
        quality_lines.append(
            f"- {s_role}: status={s_info.get('status')} | "
            f"warnings={s_info.get('warning_count', 0)} | "
            f"failures={s_info.get('failure_count', 0)} | "
            f"issues={s_info.get('issue_count', len(s_info.get('issues', [])))}"
        )
        for issue in s_info.get("issues", []):
            quality_lines.append(f"    * [{issue.get('severity')}] {issue.get('message')}")
    quality_lines.append("")
    quality_lines.append(
        "Layer 2 (Final Consensus Validation): "
        f"status={final_val.get('status', 'unknown')} | "
        f"warnings={final_val.get('warning_count', 0)} | "
        f"failures={final_val.get('failure_count', 0)} | "
        f"issues={final_val.get('issue_count', len(final_val.get('issues', [])))}"
    )
    if final_val.get("issues"):
        for issue in final_val["issues"]:
            quality_lines.append(f"- [{issue.get('severity')}] {issue.get('message')}")
    else:
        quality_lines.append("- No deterministic quality issues detected.")
    quality_summary_text = "\n".join(quality_lines)

    log_content = (
        "=================================================\n"
        " OCTOCHAINS AI - EU AI ACT COMPLIANCE TRACE LOG \n"
        "=================================================\n"
        f"Session ID: {session_id}\n"
        f"Timestamp: {timestamp}\n"
        f"Model Environment: {context.get('provider_summary', 'Parallel Multi-Agent (LLM)')}\n"
        f"Status: {status_label}\n"
        f"Quality Status: {quality_label} [OVERALL: {overall_status}]\n\n"
        "--- ORIGINAL INPUT DATA ---\n"
        f"{context.get('original_data', 'N/A')}\n\n"
        "=================================================\n"
        " MULTIDISCIPLINARY AGENT TRACES \n"
        "=================================================\n"
        f"{context.get('traces', 'N/A')}\n\n"
        "=================================================\n"
        " FINAL CONSENSUS REPORT \n"
        "=================================================\n"
        f"{context.get('consensus', 'N/A')}\n\n"
        "=================================================\n"
        " BACKEND QUALITY CHECK SUMMARY \n"
        "=================================================\n"
        f"{quality_summary_text}\n"
        "=================================================\n"
        "End of Trace Log."
    )

    headers = {
        "Content-Disposition": f"attachment; filename=octochains_trace_{session_id}.txt"
    }

    return PlainTextResponse(content=log_content, headers=headers)


@app.post("/chat")
async def chat_with_team(
    session_id: str = Form(...),
    message: str = Form(...),
    current_user: AuthenticatedUser = Depends(get_current_user),
):
    context, prior_messages, db_backed, db_error = _load_completed_session_context(
        session_id,
        user_id=current_user.id,
        include_chat_history=True,
    )
    if db_error is not None:
        return JSONResponse({"error": f"Database error: {db_error}"}, status_code=503)
    if not context:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    if not message.strip():
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)

    if db_backed:
        logger.debug(
            "Loaded %d prior chat messages for session %s",
            len(prior_messages),
            session_id,
        )

    load_environment()
    chat_config = build_agent_config("MultidisciplinaryTeam", temperature_override=0.3)
    chat_client = LLMFactory.create(chat_config)

    compact_context = context.get("compact_chat_context")
    if not compact_context:
        compact_context = build_compact_chat_context_from_session(context)

    prompt = prompts.COMPACT_CHAT_PROMPT.format(
        compact_context=compact_context,
        message=message,
    )

    try:
        reply = await chat_client.agenerate(prompt)
        active_model = chat_client.active_model
    except LLMError as exc:
        safe_msg = _safe_error(exc, {"MultidisciplinaryTeam": chat_config})
        return JSONResponse({"error": safe_msg}, status_code=502)
    except Exception as exc:
        safe_msg = _safe_error(exc, {"MultidisciplinaryTeam": chat_config})
        return JSONResponse({"error": f"Chat request failed: {safe_msg}"}, status_code=500)
    finally:
        await chat_client.aclose()

    if db_backed:
        try:
            _persist_chat_turn(
                session_id=session_id,
                user_id=current_user.id,
                user_message=message,
                assistant_reply=reply,
                provider=chat_config.provider,
                model=active_model,
            )
        except Exception as exc:
            safe_msg = _safe_db_error(exc, f"{message}\n{reply}")
            logger.error("Failed to persist chat messages for session %s: %s", session_id, safe_msg)
            return JSONResponse(
                {"error": f"Failed to persist chat messages: {safe_msg}"},
                status_code=500,
            )

    return {"reply": reply}
