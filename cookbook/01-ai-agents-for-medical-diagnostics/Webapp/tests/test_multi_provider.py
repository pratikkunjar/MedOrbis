"""Comprehensive unit and integration tests for OctoChains multi-provider Webapp."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import auth as auth_mod
import config as cfg_mod
import llm_factory as llm_factory_mod
import main as main_mod
import prompts as prompts_mod
from agents import (
    Cardiologist,
    MultidisciplinaryTeam,
    Neurologist,
    Psychologist,
    Pulmonologist,
)
from chat_context import (
    ORIGINAL_REPORT_MAX_CHARS,
    ORIGINAL_REPORT_MAX_LINES,
    build_compact_chat_context,
    build_compact_chat_context_from_session,
)
from config import AgentLLMConfig, build_agent_config, load_all_agent_configs, sanitize_error_message
from database.repositories import create_local_user, get_session_context, save_completed_analysis
from validation import FinalValidationResult, OverallQualitySummary
from llm_factory import (
    GEMINI_MODEL_DISCOVERY_CACHE_TTL_SECONDS,
    BaseLLMClient,
    CloudflareWorkersAIClient,
    GeminiLLMClient,
    GeminiModelDiscoveryCache,
    GroqLLMClient,
    LLMAuthenticationError,
    LLMBadRequestError,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMFactory,
    LLMRateLimitError,
    LLMTransientError,
    ProviderConcurrencyManager,
    clear_gemini_model_discovery_cache,
)

SYNTHETIC_MEDICAL_REPORT = """Synthetic Medical Case Report
Patient ID: SYNTH-0001
Age: 54
Gender: Female
Chief Complaint:
Patient reports intermittent palpitations, mild shortness of breath on exertion,
restless sleep, and occasional tension headaches over the past 3 weeks.
Lab & Diagnostic Summary:
ECG: Sinus rhythm with occasional premature atrial contractions.
Spirometry: FEV1/FVC ratio 0.78, mildly reduced peak expiratory flow.
Neurological Exam: Cranial nerves II-XII intact, mild tension-type tenderness.
"""


def _install_offline_db(monkeypatch: pytest.MonkeyPatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_conn, _record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    SQLModel.metadata.create_all(engine)

    @contextmanager
    def _sqlite_scope():
        session = Session(engine)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(main_mod, "session_scope", _sqlite_scope)
    monkeypatch.setattr(auth_mod, "session_scope", _sqlite_scope)
    return engine


def _create_test_auth_user_and_headers(
    email: str = "tester@example.com",
) -> tuple[uuid.UUID, Dict[str, str]]:
    with main_mod.session_scope() as db_session:
        user = create_local_user(
            db_session,
            email=email,
            hashed_password=auth_mod.hash_password("TestPassword123!"),
        )
        token, _ = auth_mod.create_access_token(user)
        return user.id, {"Authorization": f"Bearer {token}"}


def _get_db_context(session_id: str, *, include_incomplete: bool = False):
    with main_mod.session_scope() as db_session:
        return get_session_context(
            db_session,
            session_id,
            include_incomplete=include_incomplete,
        )


def _set_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_gemini_model_discovery_cache()
    # Prevent unit tests from reading the user's real .env file or writing to Neon
    monkeypatch.setattr(cfg_mod, "load_environment", lambda: [])
    monkeypatch.setattr(main_mod, "load_environment", lambda: [])
    monkeypatch.setattr(auth_mod, "load_environment", lambda: [])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "test-jwt-secret-key-for-offline-tests")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
    _install_offline_db(monkeypatch)
    for clear_var in (
        "CARDIOLOGIST_MODEL",
        "AGGREGATOR_MODEL",
        "PSYCHOLOGIST_MODEL",
        "PULMONOLOGIST_MODEL",
        "NEUROLOGIST_MODEL",
        "GEMINI_FALLBACK_MODELS",
        "CARDIOLOGIST_FALLBACK_MODELS",
        "AGGREGATOR_FALLBACK_MODELS",
        "GEMINI_MAX_RETRIES",
        "CARDIOLOGIST_MAX_RETRIES",
        "AGGREGATOR_MAX_RETRIES",
        "GROQ_MAX_RETRIES",
        "CLOUDFLARE_MAX_RETRIES",
        "GEMINI_TIMEOUT_SECONDS",
        "CARDIOLOGIST_TIMEOUT_SECONDS",
        "AGGREGATOR_TIMEOUT_SECONDS",
        "GEMINI_FALLBACK_ON_TIMEOUT",
        "CARDIOLOGIST_FALLBACK_ON_TIMEOUT",
        "AGGREGATOR_FALLBACK_ON_TIMEOUT",
        "LLM_FALLBACK_ON_TIMEOUT",
    ):
        monkeypatch.delenv(clear_var, raising=False)

    keys = {
        "GEMINI_CARDIOLOGIST_API_KEY": "test-gemini-cardio-key-1111",
        "GEMINI_AGGREGATOR_API_KEY": "test-gemini-agg-key-2222",
        "GROQ_PSYCHOLOGIST_API_KEY": "test-groq-psych-key-3333",
        "GROQ_NEUROLOGIST_API_KEY": "test-groq-neuro-key-4444",
        "CLOUDFLARE_ACCOUNT_ID": "test-cf-account-5555",
        "CLOUDFLARE_API_TOKEN": "test-cf-token-6666",
        "LLM_MAX_RETRIES": "2",
        "LLM_RETRY_BASE_DELAY": "0.01",
        "LLM_RETRY_MAX_DELAY": "0.05",
        "LLM_TIMEOUT_SECONDS": "5",
    }
    for k, v in keys.items():
        monkeypatch.setenv(k, v)


def _make_gemini_model_info(name: str, actions: list[str] | None = None) -> MagicMock:
    m = MagicMock()
    m.name = name if name.startswith("models/") else f"models/{name}"
    m.supported_actions = actions if actions is not None else ["generateContent"]
    return m


@pytest.fixture(autouse=True)
def _reset_gemini_discovery_cache():
    clear_gemini_model_discovery_cache()
    yield
    clear_gemini_model_discovery_cache()


# ==============================================================================
# 1. Configuration & Secret Safety Tests
# ==============================================================================

def test_required_provider_mapping(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    configs = load_all_agent_configs()

    expected_gemini_priority = (
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    )

    assert configs["Cardiologist"].provider == "gemini"
    assert configs["Cardiologist"].model == "gemini-3.8-flash"
    assert configs["Cardiologist"].fallback_models == expected_gemini_priority
    assert configs["Cardiologist"].api_key == "test-gemini-cardio-key-1111"

    assert configs["Psychologist"].provider == "groq"
    assert configs["Psychologist"].model == "openai/gpt-oss-120b"
    assert configs["Psychologist"].api_key == "test-groq-psych-key-3333"

    assert configs["Pulmonologist"].provider == "cloudflare"
    assert configs["Pulmonologist"].model == "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    assert configs["Pulmonologist"].api_key == "test-cf-token-6666"
    assert configs["Pulmonologist"].account_id == "test-cf-account-5555"

    assert configs["Neurologist"].provider == "groq"
    assert configs["Neurologist"].model == "openai/gpt-oss-120b"
    assert configs["Neurologist"].api_key == "test-groq-neuro-key-4444"

    assert configs["MultidisciplinaryTeam"].provider == "gemini"
    assert configs["MultidisciplinaryTeam"].model == "gemini-3.8-flash"
    assert configs["MultidisciplinaryTeam"].fallback_models == expected_gemini_priority
    assert configs["MultidisciplinaryTeam"].api_key == "test-gemini-agg-key-2222"

    # Both Groq agents must remain isolated with distinct clients and rate-limit buckets
    psych_client = LLMFactory.create(configs["Psychologist"])
    neuro_client = LLMFactory.create(configs["Neurologist"])
    assert psych_client is not neuro_client
    assert psych_client._client.api_key != neuro_client._client.api_key
    assert (
        ProviderConcurrencyManager.bucket_key(configs["Psychologist"])
        != ProviderConcurrencyManager.bucket_key(configs["Neurologist"])
    )


def test_gemini_ignores_paid_only_models(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    monkeypatch.setenv("CARDIOLOGIST_MODEL", "gemini-4-carbon")
    monkeypatch.setenv("AGGREGATOR_MODEL", "gemini-3-pro")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-4-neon,gemini-3.6-flash,gemini-2.5-flash-lite")

    cardio_cfg = build_agent_config("Cardiologist")
    agg_cfg = build_agent_config("MultidisciplinaryTeam")

    for cfg in (cardio_cfg, agg_cfg):
        assert "gemini-4-carbon" not in cfg.fallback_models
        assert "gemini-4-neon" not in cfg.fallback_models
        assert "gemini-3-pro" not in cfg.fallback_models
        assert cfg.model == "gemini-3.6-flash"
        assert set(cfg.fallback_models) == set(cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY)


def test_independent_provider_override_without_code_change(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    monkeypatch.setenv("PULMONOLOGIST_PROVIDER", "groq")
    monkeypatch.setenv("PULMONOLOGIST_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_PULMONOLOGIST_API_KEY", "test-groq-pulmo-override")

    pulmo_cfg = build_agent_config("Pulmonologist")
    assert pulmo_cfg.provider == "groq"
    assert pulmo_cfg.model == "openai/gpt-oss-20b"
    assert pulmo_cfg.api_key == "test-groq-pulmo-override"
    assert isinstance(LLMFactory.create(pulmo_cfg), GroqLLMClient)


def test_secrets_never_appear_in_repr_metadata_or_sanitized_errors(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    configs = load_all_agent_configs()
    for role, cfg in configs.items():
        assert cfg.api_key not in repr(cfg)
        meta_json = json.dumps(cfg.safe_metadata())
        assert cfg.api_key not in meta_json
        if cfg.account_id:
            assert cfg.account_id not in meta_json

    leaked = "Error calling with key test-gemini-cardio-key-1111 and token test-cf-token-6666"
    sanitized = sanitize_error_message(leaked)
    assert "test-gemini-cardio-key-1111" not in sanitized
    assert "test-cf-token-6666" not in sanitized
    assert "[REDACTED]" in sanitized


def test_short_secrets_and_db_passwords_are_redacted(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://neon_user:p%401@ep-host.neon.tech/neondb?sslmode=require")
    monkeypatch.setenv("DB_PASSWORD", "pw99")
    monkeypatch.setenv("JWT_SECRET_KEY", "jwt3")

    leaked_dsn = "FATAL: password authentication failed for postgresql+psycopg://neon_user:p%401@ep-host.neon.tech/neondb"
    leaked_standalone = "auth error: raw=p@1, encoded=p%401, db=pw99, jwt=jwt3"

    sanitized_dsn = sanitize_error_message(leaked_dsn)
    sanitized_standalone = sanitize_error_message(leaked_standalone)

    assert "p%401" not in sanitized_dsn
    assert "p@1" not in sanitized_standalone
    assert "p%401" not in sanitized_standalone
    assert "pw99" not in sanitized_standalone
    assert "jwt3" not in sanitized_standalone
    assert "[REDACTED]" in sanitized_dsn
    assert "[REDACTED]" in sanitized_standalone


# ==============================================================================
# 2. Provider Client Unit Tests (Gemini, Groq, Cloudflare)
# ==============================================================================

@pytest.mark.asyncio
async def test_gemini_client_executes_and_uses_isolated_key():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY,
        api_key="secret-gemini-1",
    )
    client = LLMFactory.create(cfg)
    assert isinstance(client, GeminiLLMClient)

    mock_response = MagicMock()
    mock_response.text = "Cardiology assessment: Possible PACs; recommend Holter monitor."
    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[_make_gemini_model_info("gemini-3.8-flash")]
    )
    client._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    out = await client.agenerate("Test cardiac prompt")
    assert "Holter monitor" in out
    assert client.active_model == "gemini-3.8-flash"
    client._client.aio.models.list.assert_awaited_once()
    client._client.aio.models.generate_content.assert_awaited_once()


@pytest.mark.asyncio
async def test_gemini_verifies_project_availability_and_selects_first_accessible(caplog):
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY,
        api_key="secret-gemini-1",
    )
    client = GeminiLLMClient(cfg)
    mock_response = MagicMock()
    mock_response.text = "Selected accessible model output"

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    # Project only has 3.5-flash-lite and 2.5-flash-lite (plus an image-only model without generateContent)
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash", actions=["embedContent"]),
            _make_gemini_model_info("gemini-2.5-flash-lite"),
            _make_gemini_model_info("gemini-3.5-flash-lite"),
            _make_gemini_model_info("gemini-4-carbon"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    with caplog.at_level("INFO"):
        out = await client.agenerate("Prompt")

    assert out == "Selected accessible model output"
    assert client.active_model == "gemini-3.5-flash-lite"
    assert client._accessible_models == ("gemini-3.5-flash-lite", "gemini-2.5-flash-lite")
    called_model = client._client.aio.models.generate_content.await_args.kwargs["model"]
    assert called_model == "gemini-3.5-flash-lite"
    assert "selected model=gemini-3.5-flash-lite" in caplog.text


@pytest.mark.asyncio
async def test_gemini_fallback_on_model_not_found_and_unavailable(caplog):
    cfg = AgentLLMConfig(
        agent_name="MultidisciplinaryTeam",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY,
        api_key="secret-gemini-2",
        max_retries=0,
    )
    client = GeminiLLMClient(cfg)

    called_models: List[str] = []

    async def fake_generate_content(*, model: str, **_kwargs):
        called_models.append(model)
        if model == "gemini-3.8-flash":
            raise genai_errors.APIError(
                404,
                {"error": {"message": "models/gemini-3.8-flash is not found", "status": "NOT_FOUND"}},
            )
        if model == "gemini-3.6-flash":
            raise genai_errors.APIError(
                503,
                {"error": {"message": "Model gemini-3.6-flash is currently unavailable", "status": "UNAVAILABLE"}},
            )
        resp = MagicMock()
        resp.text = "Consensus from gemini-3.5-flash-lite"
        return resp

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
            _make_gemini_model_info("gemini-3.5-flash-lite"),
            _make_gemini_model_info("gemini-2.5-flash-lite"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    with caplog.at_level("WARNING"):
        out = await client.agenerate("Aggregate prompt")

    assert out == "Consensus from gemini-3.5-flash-lite"
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert client.active_model == "gemini-3.5-flash-lite"
    assert "falling back to 'gemini-3.6-flash'" in caplog.text
    assert "falling back to 'gemini-3.5-flash-lite'" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,message",
    [
        (401, "Unauthorized API key"),
        (403, "Permission denied for project"),
        (400, "API key not valid. Please pass a valid API key. API_KEY_INVALID"),
    ],
)
async def test_gemini_no_fallback_on_invalid_api_key_or_auth_error(status_code: int, message: str):
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY,
        api_key="invalid-gemini-secret-key",
        max_retries=2,
        retry_base_delay=0.01,
    )
    client = GeminiLLMClient(cfg)
    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(
        side_effect=genai_errors.APIError(status_code, {"error": {"message": message}})
    )

    with pytest.raises(LLMAuthenticationError) as exc_info:
        await client.agenerate("Cardiac prompt")

    assert client._client.aio.models.generate_content.await_count == 1
    assert "invalid-gemini-secret-key" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_gemini_no_fallback_on_rate_limit_429():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY,
        api_key="secret-gemini-1",
        max_retries=1,
        retry_base_delay=0.01,
        retry_max_delay=0.02,
    )
    client = GeminiLLMClient(cfg)
    called_models: List[str] = []

    async def fake_generate_content(*, model: str, **_kwargs):
        called_models.append(model)
        raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    with pytest.raises(LLMRateLimitError):
        await client.agenerate("Prompt")

    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash"]


@pytest.mark.asyncio
async def test_gemini_separate_project_keys_verified_independently(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    configs = load_all_agent_configs()

    cardio_client = LLMFactory.create(configs["Cardiologist"])
    agg_client = LLMFactory.create(configs["MultidisciplinaryTeam"])

    assert isinstance(cardio_client, GeminiLLMClient)
    assert isinstance(agg_client, GeminiLLMClient)
    assert cardio_client is not agg_client
    assert cardio_client.config.api_key == "test-gemini-cardio-key-1111"
    assert agg_client.config.api_key == "test-gemini-agg-key-2222"

    cardio_client._client = MagicMock()
    cardio_client._client.aio = MagicMock()
    cardio_client._client.aio.models = MagicMock()
    cardio_client._client.aio.models.list = AsyncMock(
        return_value=[_make_gemini_model_info("gemini-3.8-flash")]
    )
    cardio_resp = MagicMock()
    cardio_resp.text = "Cardio result"
    cardio_client._client.aio.models.generate_content = AsyncMock(return_value=cardio_resp)

    agg_client._client = MagicMock()
    agg_client._client.aio = MagicMock()
    agg_client._client.aio.models = MagicMock()
    agg_client._client.aio.models.list = AsyncMock(
        return_value=[_make_gemini_model_info("gemini-2.5-flash-lite")]
    )
    agg_resp = MagicMock()
    agg_resp.text = "Aggregator result"
    agg_client._client.aio.models.generate_content = AsyncMock(return_value=agg_resp)

    assert await cardio_client.agenerate("Cardio") == "Cardio result"
    assert await agg_client.agenerate("Agg") == "Aggregator result"
    assert cardio_client.active_model == "gemini-3.8-flash"
    assert agg_client.active_model == "gemini-2.5-flash-lite"


def test_gemini_conservative_retry_policy_and_overrides(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")

    # Gemini defaults conservatively to max_retries=1 even when global LLM_MAX_RETRIES=3,
    # while Groq and Cloudflare preserve LLM_MAX_RETRIES=3 unchanged.
    configs = load_all_agent_configs()
    assert configs["Cardiologist"].max_retries == 1
    assert configs["MultidisciplinaryTeam"].max_retries == 1
    assert configs["Cardiologist"].fallback_on_timeout is True
    assert configs["Psychologist"].max_retries == 3
    assert configs["Pulmonologist"].max_retries == 3
    assert configs["Neurologist"].max_retries == 3

    # Lower global LLM_MAX_RETRIES=0 also caps Gemini at 0
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    assert build_agent_config("Cardiologist").max_retries == 0

    # Explicit provider and per-agent overrides work independently
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "2")
    monkeypatch.setenv("CARDIOLOGIST_MAX_RETRIES", "0")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "18")
    monkeypatch.setenv("AGGREGATOR_FALLBACK_ON_TIMEOUT", "false")

    cardio_cfg = build_agent_config("Cardiologist")
    agg_cfg = build_agent_config("MultidisciplinaryTeam")
    psych_cfg = build_agent_config("Psychologist")

    assert cardio_cfg.max_retries == 0
    assert cardio_cfg.timeout_seconds == 18.0
    assert cardio_cfg.fallback_on_timeout is True
    assert agg_cfg.max_retries == 2
    assert agg_cfg.timeout_seconds == 18.0
    assert agg_cfg.fallback_on_timeout is False
    assert psych_cfg.max_retries == 3
    assert psych_cfg.timeout_seconds == 5.0


@pytest.mark.asyncio
async def test_gemini_timeout_advances_without_retrying_same_model():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=cfg_mod.GEMINI_FREE_TIER_MODEL_PRIORITY,
        api_key="secret-gemini-1",
        timeout_seconds=0.05,
        max_retries=3,
        retry_base_delay=0.01,
        retry_max_delay=0.02,
    )
    client = GeminiLLMClient(cfg)
    called_models: List[str] = []

    async def fake_generate_content(*, model: str, **_kwargs):
        called_models.append(model)
        if model == "gemini-3.8-flash":
            await asyncio.sleep(0.25)  # triggers per-model asyncio.TimeoutError
        resp = MagicMock()
        resp.text = f"Recovered on {model}"
        return resp

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
            _make_gemini_model_info("gemini-3.5-flash-lite"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    out = await client.agenerate("Cardiac prompt")
    assert out == "Recovered on gemini-3.6-flash"
    # Timed-out primary model must only be tried once, never repeated
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash"]
    assert client.active_model == "gemini-3.6-flash"
    assert "gemini-3.8-flash" in client._timed_out_models

    # Subsequent request on the same client continues on gemini-3.6-flash
    out2 = await client.agenerate("Follow-up prompt")
    assert out2 == "Recovered on gemini-3.6-flash"
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"]


@pytest.mark.asyncio
async def test_gemini_timeout_exhaustion_and_disabled_fallback_do_not_retry_timed_out_models():
    # Case 1: All accessible models time out -> each tried once, no outer retries
    cfg_exhaust = AgentLLMConfig(
        agent_name="MultidisciplinaryTeam",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="secret-gemini-2",
        timeout_seconds=0.03,
        max_retries=3,
        retry_base_delay=0.01,
        fallback_on_timeout=True,
    )
    client_exhaust = GeminiLLMClient(cfg_exhaust)
    called_exhaust: List[str] = []

    async def slow_generate(*, model: str, **_kwargs):
        called_exhaust.append(model)
        await asyncio.sleep(0.2)

    client_exhaust._client = MagicMock()
    client_exhaust._client.aio = MagicMock()
    client_exhaust._client.aio.models = MagicMock()
    client_exhaust._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    client_exhaust._client.aio.models.generate_content = AsyncMock(side_effect=slow_generate)

    with pytest.raises(LLMTransientError) as exc_exhaust:
        await client_exhaust.agenerate("Prompt")
    assert exc_exhaust.value.retryable is False
    assert called_exhaust == ["gemini-3.8-flash", "gemini-3.6-flash"]

    # Case 2: fallback_on_timeout=False -> fails after 1 attempt without retrying timed-out model
    cfg_no_fb = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="secret-gemini-1",
        timeout_seconds=0.03,
        max_retries=3,
        retry_base_delay=0.01,
        fallback_on_timeout=False,
    )
    client_no_fb = GeminiLLMClient(cfg_no_fb)
    called_no_fb: List[str] = []

    async def slow_single(*, model: str, **_kwargs):
        called_no_fb.append(model)
        await asyncio.sleep(0.2)

    client_no_fb._client = MagicMock()
    client_no_fb._client.aio = MagicMock()
    client_no_fb._client.aio.models = MagicMock()
    client_no_fb._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    client_no_fb._client.aio.models.generate_content = AsyncMock(side_effect=slow_single)

    with pytest.raises(LLMTransientError) as exc_no_fb:
        await client_no_fb.agenerate("Prompt")
    assert exc_no_fb.value.retryable is False
    assert called_no_fb == ["gemini-3.8-flash"]


@pytest.mark.asyncio
async def test_gemini_fallback_exhaustion_skips_outer_retries():
    cfg = AgentLLMConfig(
        agent_name="MultidisciplinaryTeam",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"),
        api_key="secret-gemini-2",
        max_retries=3,
        retry_base_delay=0.01,
        retry_max_delay=0.02,
    )
    client = GeminiLLMClient(cfg)
    called_models: List[str] = []

    async def fake_generate_content(*, model: str, **_kwargs):
        called_models.append(model)
        if model == "gemini-3.8-flash":
            raise genai_errors.APIError(
                404,
                {"error": {"message": "models/gemini-3.8-flash is not found", "status": "NOT_FOUND"}},
            )
        raise genai_errors.APIError(
            503,
            {"error": {"message": f"Model {model} unavailable", "status": "UNAVAILABLE"}},
        )

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
            _make_gemini_model_info("gemini-3.5-flash-lite"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    with pytest.raises(LLMTransientError) as exc_info:
        await client.agenerate("Aggregate prompt")

    # Fallback chain exhausted once: 3 calls total, no redundant outer retry repetitions
    assert exc_info.value.retryable is False
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]


@pytest.mark.asyncio
async def test_gemini_mixed_timeout_then_rate_limit_respects_retry_limit_without_retrying_timed_out_model():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="secret-gemini-1",
        timeout_seconds=0.04,
        max_retries=1,
        retry_base_delay=0.01,
        retry_max_delay=0.02,
    )
    client = GeminiLLMClient(cfg)
    called_models: List[str] = []
    fallback_attempts = 0

    async def fake_generate_content(*, model: str, **_kwargs):
        nonlocal fallback_attempts
        called_models.append(model)
        if model == "gemini-3.8-flash":
            await asyncio.sleep(0.2)
        fallback_attempts += 1
        if fallback_attempts == 1:
            raise genai_errors.APIError(429, {"error": {"message": "Rate limit", "status": "RESOURCE_EXHAUSTED"}})
        resp = MagicMock()
        resp.text = "Succeeded on second attempt of fallback model"
        return resp

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    out = await client.agenerate("Prompt")
    assert out == "Succeeded on second attempt of fallback model"
    # Timed-out 3.8-flash was NOT retried on attempt 2; retry occurred only on 3.6-flash
    assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.6-flash"]


@pytest.mark.asyncio
async def test_gemini_transient_500_respects_conservative_retry_limit(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    cfg = build_agent_config("Cardiologist")
    assert cfg.max_retries == 1

    client = GeminiLLMClient(cfg)
    called_models: List[str] = []

    async def fake_generate_content(*, model: str, **_kwargs):
        called_models.append(model)
        raise genai_errors.APIError(500, {"error": {"message": "Internal error", "status": "INTERNAL"}})

    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    client._client.aio.models.generate_content = AsyncMock(side_effect=fake_generate_content)

    with pytest.raises(LLMTransientError):
        await client.agenerate("Prompt")

    assert called_models == ["gemini-3.8-flash", "gemini-3.8-flash"]


def _attach_gemini_mocks(
    client: GeminiLLMClient,
    *,
    models_list_mock: AsyncMock,
    generate_mock: AsyncMock,
) -> None:
    client._client = MagicMock()
    client._client.aio = MagicMock()
    client._client.aio.models = MagicMock()
    client._client.aio.models.list = models_list_mock
    client._client.aio.models.generate_content = generate_mock


@pytest.mark.asyncio
async def test_gemini_discovery_cache_hit_initializes_new_client():
    assert GEMINI_MODEL_DISCOVERY_CACHE_TTL_SECONDS == 900.0
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="shared-cache-key-1",
    )

    resp1 = MagicMock()
    resp1.text = "First request response"
    list_mock1 = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    gen_mock1 = AsyncMock(return_value=resp1)
    client1 = GeminiLLMClient(cfg)
    _attach_gemini_mocks(client1, models_list_mock=list_mock1, generate_mock=gen_mock1)

    assert await client1.agenerate("Prompt 1") == "First request response"
    list_mock1.assert_awaited_once()
    assert client1.active_model == "gemini-3.6-flash"

    # Second independent client with same key + candidates reuses process cache
    resp2 = MagicMock()
    resp2.text = "Second request response"
    list_mock2 = AsyncMock(side_effect=AssertionError("models.list() should not be called on cache hit"))
    gen_mock2 = AsyncMock(return_value=resp2)
    client2 = GeminiLLMClient(cfg)
    _attach_gemini_mocks(client2, models_list_mock=list_mock2, generate_mock=gen_mock2)

    assert await client2.agenerate("Prompt 2") == "Second request response"
    list_mock2.assert_not_awaited()
    assert client2._accessible_models == ("gemini-3.6-flash",)
    assert client2._selected_model == "gemini-3.6-flash"
    assert client2.active_model == "gemini-3.6-flash"
    assert gen_mock2.await_args.kwargs["model"] == "gemini-3.6-flash"


@pytest.mark.asyncio
async def test_gemini_discovery_cache_expiry_triggers_rediscovery(monkeypatch: pytest.MonkeyPatch):
    now = 1000.0
    monkeypatch.setattr(llm_factory_mod.time, "monotonic", lambda: now)
    cache = GeminiModelDiscoveryCache(ttl_seconds=900.0)

    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="ttl-test-key",
    )

    resp1 = MagicMock()
    resp1.text = "Initial discovery output"
    list_mock1 = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.8-flash")])
    client1 = GeminiLLMClient(cfg, discovery_cache=cache)
    _attach_gemini_mocks(client1, models_list_mock=list_mock1, generate_mock=AsyncMock(return_value=resp1))
    assert await client1.agenerate("Prompt 1") == "Initial discovery output"
    list_mock1.assert_awaited_once()

    # Still valid at +899s -> cache hit
    now += 899.0
    resp2 = MagicMock()
    resp2.text = "Cached output"
    list_mock2 = AsyncMock(side_effect=AssertionError("Should still be cached before 15m TTL"))
    client2 = GeminiLLMClient(cfg, discovery_cache=cache)
    _attach_gemini_mocks(client2, models_list_mock=list_mock2, generate_mock=AsyncMock(return_value=resp2))
    assert await client2.agenerate("Prompt 2") == "Cached output"
    list_mock2.assert_not_awaited()

    # Expired at +900s -> must re-discover via models.list()
    now += 1.0
    resp3 = MagicMock()
    resp3.text = "Refreshed output"
    list_mock3 = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.6-flash")])
    client3 = GeminiLLMClient(cfg, discovery_cache=cache)
    _attach_gemini_mocks(client3, models_list_mock=list_mock3, generate_mock=AsyncMock(return_value=resp3))
    assert await client3.agenerate("Prompt 3") == "Refreshed output"
    list_mock3.assert_awaited_once()
    assert client3.active_model == "gemini-3.6-flash"


@pytest.mark.asyncio
async def test_gemini_discovery_cache_isolates_separate_credentials_and_candidate_lists():
    # Different credentials must never share cache entries
    cfg_key1 = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="project-key-alpha-1111",
    )
    cfg_key2 = AgentLLMConfig(
        agent_name="MultidisciplinaryTeam",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="project-key-beta-2222",
    )
    # Same credential as cfg_key1, but different candidate list
    cfg_alt_candidates = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.6-flash",
        fallback_models=("gemini-3.6-flash", "gemini-3.5-flash-lite"),
        api_key="project-key-alpha-1111",
    )

    c1 = GeminiLLMClient(cfg_key1)
    list1 = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.8-flash")])
    _attach_gemini_mocks(c1, models_list_mock=list1, generate_mock=AsyncMock(return_value=MagicMock(text="R1")))
    assert await c1.agenerate("P1") == "R1"

    c2 = GeminiLLMClient(cfg_key2)
    list2 = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.6-flash")])
    _attach_gemini_mocks(c2, models_list_mock=list2, generate_mock=AsyncMock(return_value=MagicMock(text="R2")))
    assert await c2.agenerate("P2") == "R2"

    c3 = GeminiLLMClient(cfg_alt_candidates)
    list3 = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.5-flash-lite")])
    _attach_gemini_mocks(c3, models_list_mock=list3, generate_mock=AsyncMock(return_value=MagicMock(text="R3")))
    assert await c3.agenerate("P3") == "R3"

    list1.assert_awaited_once()
    list2.assert_awaited_once()
    list3.assert_awaited_once()
    assert c1.active_model == "gemini-3.8-flash"
    assert c2.active_model == "gemini-3.6-flash"
    assert c3.active_model == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_gemini_discovery_cache_deduplicates_concurrent_requests():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="concurrent-cache-key",
    )
    list_call_count = 0

    async def slow_models_list():
        nonlocal list_call_count
        list_call_count += 1
        await asyncio.sleep(0.05)
        return [_make_gemini_model_info("gemini-3.6-flash")]

    client1 = GeminiLLMClient(cfg)
    client2 = GeminiLLMClient(cfg)
    _attach_gemini_mocks(
        client1,
        models_list_mock=AsyncMock(side_effect=slow_models_list),
        generate_mock=AsyncMock(return_value=MagicMock(text="Concurrent 1")),
    )
    _attach_gemini_mocks(
        client2,
        models_list_mock=AsyncMock(side_effect=slow_models_list),
        generate_mock=AsyncMock(return_value=MagicMock(text="Concurrent 2")),
    )

    out1, out2 = await asyncio.gather(client1.agenerate("P1"), client2.agenerate("P2"))
    assert out1 == "Concurrent 1"
    assert out2 == "Concurrent 2"
    assert list_call_count == 1
    assert client1.active_model == "gemini-3.6-flash"
    assert client2.active_model == "gemini-3.6-flash"


@pytest.mark.asyncio
async def test_gemini_discovery_cache_does_not_cache_empty_error_or_timeout():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="no-cache-errors-key",
        timeout_seconds=0.04,
        max_retries=0,
    )

    # 1. Empty accessible models (404 LLMBadRequestError) must NOT be cached
    c_empty = GeminiLLMClient(cfg)
    _attach_gemini_mocks(
        c_empty,
        models_list_mock=AsyncMock(return_value=[_make_gemini_model_info("gemini-4-carbon")]),
        generate_mock=AsyncMock(),
    )
    with pytest.raises(LLMBadRequestError):
        await c_empty.agenerate("P")

    # 2. APIError during models.list() must NOT be cached
    c_err = GeminiLLMClient(cfg)
    _attach_gemini_mocks(
        c_err,
        models_list_mock=AsyncMock(
            side_effect=genai_errors.APIError(500, {"error": {"message": "List failed"}})
        ),
        generate_mock=AsyncMock(),
    )
    with pytest.raises(LLMTransientError):
        await c_err.agenerate("P")

    # 3. Timeout during models.list() must NOT be cached
    async def hanging_list():
        await asyncio.sleep(0.2)
        return [_make_gemini_model_info("gemini-3.8-flash")]

    c_timeout = GeminiLLMClient(cfg)
    _attach_gemini_mocks(
        c_timeout,
        models_list_mock=AsyncMock(side_effect=hanging_list),
        generate_mock=AsyncMock(),
    )
    with pytest.raises(LLMTransientError):
        await c_timeout.agenerate("P")

    # 4. Next client performs fresh discovery and succeeds
    c_ok = GeminiLLMClient(cfg)
    list_ok = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.8-flash")])
    _attach_gemini_mocks(
        c_ok,
        models_list_mock=list_ok,
        generate_mock=AsyncMock(return_value=MagicMock(text="Recovered after failures")),
    )
    assert await c_ok.agenerate("P") == "Recovered after failures"
    list_ok.assert_awaited_once()


@pytest.mark.asyncio
async def test_gemini_discovery_cache_invalidated_on_404_not_found():
    cfg = AgentLLMConfig(
        agent_name="MultidisciplinaryTeam",
        provider="gemini",
        model="gemini-3.8-flash",
        fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
        api_key="invalidate-404-key",
        max_retries=1,
        retry_base_delay=0.01,
    )

    # Step 1: Populate cache with [3.8-flash, 3.6-flash]
    c1 = GeminiLLMClient(cfg)
    list1 = AsyncMock(
        return_value=[
            _make_gemini_model_info("gemini-3.8-flash"),
            _make_gemini_model_info("gemini-3.6-flash"),
        ]
    )
    _attach_gemini_mocks(c1, models_list_mock=list1, generate_mock=AsyncMock(return_value=MagicMock(text="OK 1")))
    assert await c1.agenerate("P1") == "OK 1"
    list1.assert_awaited_once()

    # Step 2: Client 2 gets cache hit, hits 404 on 3.8-flash, invalidates cache & falls back to 3.6-flash
    called_c2: List[str] = []

    async def gen_c2(*, model: str, **_kwargs):
        called_c2.append(model)
        if model == "gemini-3.8-flash":
            raise genai_errors.APIError(
                404,
                {"error": {"message": "models/gemini-3.8-flash is not found", "status": "NOT_FOUND"}},
            )
        return MagicMock(text="Fallback OK 2")

    c2 = GeminiLLMClient(cfg)
    list2 = AsyncMock(side_effect=AssertionError("Client 2 should hit cache before 404"))
    _attach_gemini_mocks(c2, models_list_mock=list2, generate_mock=AsyncMock(side_effect=gen_c2))
    assert await c2.agenerate("P2") == "Fallback OK 2"
    list2.assert_not_awaited()
    assert called_c2 == ["gemini-3.8-flash", "gemini-3.6-flash"]

    # Step 3: Client 3 re-runs models.list() because Client 2 invalidated the stale entry
    c3 = GeminiLLMClient(cfg)
    list3 = AsyncMock(return_value=[_make_gemini_model_info("gemini-3.6-flash")])
    gen3 = AsyncMock(return_value=MagicMock(text="Refreshed OK 3"))
    _attach_gemini_mocks(c3, models_list_mock=list3, generate_mock=gen3)
    assert await c3.agenerate("P3") == "Refreshed OK 3"
    list3.assert_awaited_once()
    assert gen3.await_args.kwargs["model"] == "gemini-3.6-flash"


@pytest.mark.asyncio
async def test_groq_client_executes_against_groq_openai_endpoint():
    cfg = AgentLLMConfig(
        agent_name="Psychologist",
        provider="groq",
        model="openai/gpt-oss-120b",
        api_key="secret-groq-1",
        base_url="https://api.groq.com/openai/v1",
    )
    client = LLMFactory.create(cfg)
    assert isinstance(client, GroqLLMClient)
    assert str(client._client.base_url).startswith("https://api.groq.com/openai/v1")

    mock_choice = MagicMock()
    mock_choice.message.content = "Psychological assessment: Stress-related sleep disturbance."
    mock_completion = MagicMock()
    mock_completion.choices = [mock_choice]
    client._client.chat.completions.create = AsyncMock(return_value=mock_completion)

    out = await client.agenerate("Test psych prompt")
    assert "sleep disturbance" in out
    await client.aclose()


@pytest.mark.asyncio
async def test_cloudflare_client_executes_against_workers_ai_endpoint():
    cfg = AgentLLMConfig(
        agent_name="Pulmonologist",
        provider="cloudflare",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        api_key="secret-cf-token",
        account_id="cf-acc-123",
        base_url="https://api.cloudflare.com/client/v4/accounts/cf-acc-123/ai/v1",
    )

    captured_requests: List[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Pulmonary assessment: Mild airway reactivity; consider spirometry."}}
                ]
            },
        )

    client = CloudflareWorkersAIClient(cfg)
    await client.aclose()
    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    out = await client.agenerate("Test pulmo prompt")
    assert "spirometry" in out
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert str(req.url) == "https://api.cloudflare.com/client/v4/accounts/cf-acc-123/ai/v1/chat/completions"
    assert req.headers["Authorization"] == "Bearer secret-cf-token"
    await client.aclose()


# ==============================================================================
# 3. Retry, Timeout, and Non-Retryable Error Handling Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_cloudflare_retries_rate_limit_then_succeeds():
    cfg = AgentLLMConfig(
        agent_name="Pulmonologist",
        provider="cloudflare",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        api_key="secret-cf-token",
        account_id="cf-acc-123",
        base_url="https://api.cloudflare.com/client/v4/accounts/cf-acc-123/ai/v1",
        max_retries=2,
        retry_base_delay=0.01,
        retry_max_delay=0.02,
    )
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"errors": ["rate limit"]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Recovered response"}}]})

    client = CloudflareWorkersAIClient(cfg)
    await client.aclose()
    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    out = await client.agenerate("prompt")
    assert out == "Recovered response"
    assert attempts == 3
    await client.aclose()


@pytest.mark.asyncio
async def test_auth_error_does_not_retry():
    cfg = AgentLLMConfig(
        agent_name="Pulmonologist",
        provider="cloudflare",
        model="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        api_key="bad-secret-cf-token",
        account_id="cf-acc-123",
        base_url="https://api.cloudflare.com/client/v4/accounts/cf-acc-123/ai/v1",
        max_retries=3,
        retry_base_delay=0.01,
    )
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"errors": [{"message": "Invalid token bad-secret-cf-token"}]})

    client = CloudflareWorkersAIClient(cfg)
    await client.aclose()
    client._http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    with pytest.raises(LLMAuthenticationError) as exc_info:
        await client.agenerate("prompt")

    assert attempts == 1
    assert "bad-secret-cf-token" not in str(exc_info.value)
    await client.aclose()


@pytest.mark.asyncio
async def test_missing_api_key_fails_fast():
    cfg = AgentLLMConfig(
        agent_name="Cardiologist",
        provider="gemini",
        model="gemini-2.5-flash-lite",
        api_key="",
    )
    client = LLMFactory.create(cfg)
    with pytest.raises(LLMConfigurationError):
        await client.agenerate("prompt")


@pytest.mark.asyncio
async def test_groq_bad_request_does_not_retry():
    cfg = AgentLLMConfig(
        agent_name="Neurologist",
        provider="groq",
        model="invalid-model",
        api_key="secret-groq-2",
        max_retries=3,
        retry_base_delay=0.01,
    )
    client = GroqLLMClient(cfg)
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(400, request=req)
    mock_create = AsyncMock(
        side_effect=openai.BadRequestError("invalid model", response=resp, body={"error": "invalid"})
    )
    client._client.chat.completions.create = mock_create

    with pytest.raises(LLMBadRequestError):
        await client.agenerate("prompt")
    assert mock_create.await_count == 1
    await client.aclose()


# ==============================================================================
# 4. Individual Agents, Parallel Execution, and Aggregator Tests
# ==============================================================================

class _FakeLLMClient(BaseLLMClient):
    def __init__(self, config: AgentLLMConfig, response: str = "", delay: float = 0.0, exc: Exception | None = None):
        super().__init__(config)
        self._response = response
        self._delay = delay
        self._exc = exc
        self.calls: List[str] = []

    async def _call_provider(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self._delay:
            await asyncio.sleep(self._delay)
        if self._exc:
            raise self._exc
        return self._response


@pytest.mark.asyncio
async def test_each_specialist_agent_and_parallel_execution():
    cardio_client = _FakeLLMClient(
        AgentLLMConfig("Cardiologist", "gemini", "gemini-2.5-flash-lite", "k1"),
        response="<think>internal</think>Cardiac finding: PACs noted; order Holter.",
        delay=0.12,
    )
    psych_client = _FakeLLMClient(
        AgentLLMConfig("Psychologist", "groq", "openai/gpt-oss-120b", "k2"),
        response="Psych finding: Mild anxiety / insomnia; consider CBT.",
        delay=0.12,
    )
    pulmo_client = _FakeLLMClient(
        AgentLLMConfig("Pulmonologist", "cloudflare", "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "k3", account_id="a1"),
        response="Pulmo finding: Reduced PEF; repeat spirometry.",
        delay=0.12,
    )
    neuro_client = _FakeLLMClient(
        AgentLLMConfig("Neurologist", "groq", "openai/gpt-oss-120b", "k4"),
        response="Neuro finding: Tension headache; monitor symptoms.",
        delay=0.12,
    )

    agents = [
        Cardiologist(llm_client=cardio_client),
        Psychologist(llm_client=psych_client),
        Pulmonologist(llm_client=pulmo_client),
        Neurologist(llm_client=neuro_client),
    ]

    t0 = time.perf_counter()
    results = await asyncio.gather(*(a.aexecute(SYNTHETIC_MEDICAL_REPORT) for a in agents))
    elapsed = time.perf_counter() - t0

    # Concurrent execution of 4x 0.12s tasks should be well under sequential 0.48s
    assert elapsed < 0.35
    assert results[0] == "Cardiac finding: PACs noted; order Holter."
    assert "<think>" not in results[0]
    assert "CBT" in results[1]
    assert "spirometry" in results[2]
    assert "Tension headache" in results[3]


@pytest.mark.asyncio
async def test_aggregator_partial_failure_marks_missing_specialists():
    agg_client = _FakeLLMClient(
        AgentLLMConfig("MultidisciplinaryTeam", "gemini", "gemini-2.5-flash-lite", "k5"),
        response="Missing: Pulmonologist. 1. Arrhythmia/PACs. 2. Stress-related sleep issues.",
    )
    aggregator = MultidisciplinaryTeam(llm_client=agg_client)

    out = await aggregator.aexecute(
        agent_reports={
            "Cardiologist": "PACs noted.",
            "Psychologist": "Insomnia noted.",
            "Neurologist": "Tension headache.",
        },
        failed_agents={"Pulmonologist": "Cloudflare Workers AI HTTP 401"},
    )
    assert "Missing: Pulmonologist" in out
    sent_prompt = agg_client.calls[0]
    assert "UNAVAILABLE - Pulmonologist analysis failed" in sent_prompt
    assert "MISSING SPECIALIST REPORTS" in sent_prompt


@pytest.mark.asyncio
async def test_aggregator_rejects_empty_reports():
    agg_client = _FakeLLMClient(
        AgentLLMConfig("MultidisciplinaryTeam", "gemini", "gemini-2.5-flash-lite", "k5"),
        response="Should not be called",
    )
    aggregator = MultidisciplinaryTeam(llm_client=agg_client)

    with pytest.raises(ValueError):
        await aggregator.aexecute({"Cardiologist": "   "})
    assert len(agg_client.calls) == 0


# ==============================================================================
# 5. FastAPI End-to-End Streaming, Partial Failure, Log Download, and Chat Tests
# ==============================================================================

def _parse_ndjson(raw_text: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in raw_text.splitlines() if line.strip()]


def test_full_analyze_stream_download_and_chat(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    _, auth_headers = _create_test_auth_user_and_headers()

    def fake_create(cfg: AgentLLMConfig) -> BaseLLMClient:
        responses = {
            "Cardiologist": "Cardiac analysis: PACs observed; recommend 24h Holter.",
            "Psychologist": "Psych analysis: Sleep disruption; recommend sleep hygiene + CBT.",
            "Pulmonologist": "Pulmo analysis: Mild expiratory flow reduction; repeat PFTs.",
            "Neurologist": "Neuro analysis: Tension headache; no focal deficits.",
            "MultidisciplinaryTeam": (
                "- **Autonomic / Stress-Linked Palpitations & Sleep Disturbance**: Supported by PACs and insomnia.\n"
                "- **Mild Reactive Airway Component**: Supported by mildly reduced peak expiratory flow."
                if cfg.temperature == 0.0
                else "Follow-up reply: Recommend 24h Holter and repeat spirometry."
            ),
        }
        return _FakeLLMClient(cfg, response=responses[cfg.agent_name])

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)

    # Health endpoint never leaks secrets
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert "test-gemini-cardio-key-1111" not in health_resp.text

    # Root redirects to UI
    root_resp = client.get("/", follow_redirects=False)
    assert root_resp.status_code in (302, 307)
    assert root_resp.headers["location"] == "/static/index.html"

    # Full analyze stream
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("report.txt", SYNTHETIC_MEDICAL_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    event_types = [e["type"] for e in events]

    assert event_types[0] == "session_started"
    assert event_types.count("agent_started") == 4
    assert event_types.count("agent_processing") == 4
    assert event_types.count("agent_done") == 4
    assert "agent_failed" not in event_types
    assert "aggregator_started" in event_types
    assert event_types[-1] == "consensus"

    consensus_event = events[-1]
    session_id = consensus_event["session_id"]
    assert len(consensus_event["completed_agents"]) == 4
    assert consensus_event["failed_agents"] == {}
    assert "Autonomic" in consensus_event["consensus"]

    # Compliance trace log download
    log_resp = client.get(f"/download_log/{session_id}", headers=auth_headers)
    assert log_resp.status_code == 200
    assert "Cardiologist" in log_resp.text
    assert "test-gemini-cardio-key-1111" not in log_resp.text

    # Follow-up chat
    chat_resp = client.post(
        "/chat",
        headers=auth_headers,
        data={"session_id": session_id, "message": "What tests are recommended?"},
    )
    assert chat_resp.status_code == 200
    assert "Holter" in chat_resp.json()["reply"]


def test_partial_failure_stream_completes_with_remaining_specialists(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    _, auth_headers = _create_test_auth_user_and_headers()

    def fake_create(cfg: AgentLLMConfig) -> BaseLLMClient:
        if cfg.agent_name == "Pulmonologist":
            return _FakeLLMClient(
                cfg,
                exc=LLMAuthenticationError(
                    "Invalid token test-cf-token-6666",
                    provider="cloudflare",
                    agent_name="Pulmonologist",
                ),
            )
        return _FakeLLMClient(cfg, response=f"{cfg.agent_name} completed synthetic review.")

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("report.txt", SYNTHETIC_MEDICAL_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)

    done_roles = {e["role"] for e in events if e["type"] == "agent_done"}
    failed_events = [e for e in events if e["type"] == "agent_failed"]
    assert done_roles == {"Cardiologist", "Psychologist", "Neurologist"}
    assert len(failed_events) == 1
    assert failed_events[0]["role"] == "Pulmonologist"
    assert "test-cf-token-6666" not in failed_events[0]["error"]

    consensus_event = [e for e in events if e["type"] == "consensus"][0]
    assert set(consensus_event["completed_agents"]) == {"Cardiologist", "Psychologist", "Neurologist"}
    assert "Pulmonologist" in consensus_event["failed_agents"]


def test_all_specialists_fail_does_not_invoke_aggregator(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    _, auth_headers = _create_test_auth_user_and_headers()
    agg_calls = 0

    class _TrackingFakeClient(_FakeLLMClient):
        async def _call_provider(self, prompt: str) -> str:
            nonlocal agg_calls
            if self.config.agent_name == "MultidisciplinaryTeam":
                agg_calls += 1
            return await super()._call_provider(prompt)

    def fake_create(cfg: AgentLLMConfig) -> BaseLLMClient:
        return _TrackingFakeClient(
            cfg,
            exc=LLMTransientError("Upstream unavailable", provider=cfg.provider, agent_name=cfg.agent_name),
        )

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("report.txt", SYNTHETIC_MEDICAL_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    event_types = [e["type"] for e in events]

    assert event_types.count("agent_failed") == 4
    assert "aggregator_started" not in event_types
    assert "consensus" not in event_types
    assert event_types[-1] == "error"
    assert agg_calls == 0

    failed_sid = events[0]["session_id"]
    assert _get_db_context(failed_sid) is None
    assert client.post("/chat", headers=auth_headers, data={"session_id": failed_sid, "message": "Hello?"}).status_code == 404
    assert client.get(f"/download_log/{failed_sid}", headers=auth_headers).status_code == 404


def test_aggregator_failure_emits_error_and_allows_subsequent_report(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    _, auth_headers = _create_test_auth_user_and_headers()
    fail_agg = True

    def fake_create(cfg: AgentLLMConfig) -> BaseLLMClient:
        if cfg.agent_name == "MultidisciplinaryTeam" and fail_agg:
            return _FakeLLMClient(
                cfg,
                exc=LLMTransientError("Aggregator outage", provider=cfg.provider, agent_name=cfg.agent_name),
            )
        return _FakeLLMClient(cfg, response=f"{cfg.agent_name} synthetic result.")

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))
    client = TestClient(main_mod.app)

    # First upload: specialists succeed, aggregator fails -> error event, no stored session
    resp_fail = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("report.txt", SYNTHETIC_MEDICAL_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp_fail.status_code == 200
    events_fail = _parse_ndjson(resp_fail.text)
    assert [e["type"] for e in events_fail][-1] == "error"
    failed_sid = events_fail[0]["session_id"]
    assert _get_db_context(failed_sid) is None
    assert client.post("/chat", headers=auth_headers, data={"session_id": failed_sid, "message": "Any update?"}).status_code == 404
    assert client.get(f"/download_log/{failed_sid}", headers=auth_headers).status_code == 404

    # Second upload: aggregator recovers -> valid session and consensus
    fail_agg = False
    resp_ok = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("report.txt", SYNTHETIC_MEDICAL_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp_ok.status_code == 200
    events_ok = _parse_ndjson(resp_ok.text)
    assert [e["type"] for e in events_ok][-1] == "consensus"
    ok_sid = events_ok[-1]["session_id"]
    assert _get_db_context(ok_sid) is not None
    assert client.get(f"/download_log/{ok_sid}", headers=auth_headers).status_code == 200


def test_frontend_app_js_clears_stale_session_and_recovers_on_error():
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js not installed")

    app_js_path = WEBAPP_DIR / "static" / "app.js"
    syntax_check = subprocess.run([node_bin, "--check", str(app_js_path)], capture_output=True, text=True)
    assert syntax_check.returncode == 0, syntax_check.stderr

    js_harness = r"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
        add: (...cls) => cls.forEach(c => set.add(c)),
        remove: (...cls) => cls.forEach(c => set.delete(c)),
        contains: (c) => set.has(c),
    };
}

function makeElement(id, initialClasses = []) {
    const listeners = {};
    const el = {
        id,
        style: {},
        dataset: {},
        disabled: false,
        value: '',
        innerHTML: '',
        innerText: id,
        textContent: '',
        children: [],
        classList: makeClassList(initialClasses),
        addEventListener: (ev, fn) => {
            listeners[ev] = listeners[ev] || [];
            listeners[ev].push(fn);
        },
        click: () => (listeners.click || []).forEach(fn => fn()),
        appendChild: (child) => {
            el.children.push(child);
            if (child && child.id) elementsById[child.id] = child;
        },
        querySelector: () => null,
        getBoundingClientRect: () => ({ top: 0, right: 100, left: 0, bottom: 50 }),
        beginElement: () => {},
        remove: () => {},
    };
    return el;
}

const elementsById = {};
const ids = [
    'dropzone', 'file-input', 'chat-container', 'chat-input', 'chat-btn',
    'chat-ui', 'log-container', 'zoom-in', 'zoom-out', 'download-log-btn',
    'n-doc', 'n-cardio', 'n-psych', 'n-pulmo', 'n-neuro', 'n-llm', 'n-final',
    'working-text', 'tooltip',
];
ids.forEach(id => {
    const init = id === 'download-log-btn' ? ['hidden'] : [];
    elementsById[id] = makeElement(id, init);
});
const agentNodes = ['n-cardio', 'n-psych', 'n-pulmo', 'n-neuro'].map(id => elementsById[id]);
const canvasEl = makeElement('canvas');

let streamPayloads = [];
let fetchCalls = [];

const context = {
    console,
    Date,
    Math,
    JSON,
    TextDecoder: class {
        decode(v) { return v || ''; }
    },
    FormData: class {
        append() {}
    },
    URLSearchParams: class {
        constructor(obj) { this.obj = obj; }
    },
    setTimeout: (fn) => fn(),
    clearTimeout: () => {},
    location: { reload: () => {} },
    window: {
        addEventListener: () => {},
        getComputedStyle: () => ({ getPropertyValue: () => 'none' }),
        innerHeight: 900,
        innerWidth: 1400,
    },
    document: {
        getElementById: (id) => elementsById[id] || null,
        querySelector: (sel) => (sel === '.canvas' ? canvasEl : null),
        querySelectorAll: (sel) => {
            if (sel === '.agent') return agentNodes;
            if (sel === '#n-llm') return [elementsById['n-llm']];
            return [];
        },
        createElement: (tag) => makeElement(tag),
    },
    fetch: async (url, opts) => {
        fetchCalls.push({ url, opts });
        if (url === '/analyze') {
            const chunks = streamPayloads.map(p => JSON.stringify(p) + '\n');
            let idx = 0;
            return {
                ok: true,
                status: 200,
                body: {
                    getReader: () => ({
                        read: async () => {
                            if (idx < chunks.length) {
                                return { value: chunks[idx++], done: false };
                            }
                            return { value: undefined, done: true };
                        },
                    }),
                },
            };
        }
        return { ok: true, status: 200, json: async () => ({ reply: 'OK' }) };
    },
};

vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);

(async () => {
    // 1. Failed analysis: session_started followed by error event
    streamPayloads = [
        { type: 'session_started', session_id: 'stale-session-123', agents: [] },
        { type: 'agent_failed', role: 'Cardiologist', error: 'Boom' },
        { type: 'error', session_id: 'stale-session-123', error: 'All specialists failed' },
    ];
    await context.handleFile({ name: 'bad.txt' });

    assert.strictEqual(vm.runInContext('session', context), '');
    assert.strictEqual(elementsById['chat-input'].disabled, true);
    assert.strictEqual(elementsById['chat-btn'].disabled, true);
    assert.strictEqual(elementsById['chat-ui'].style.display, 'none');
    assert.strictEqual(elementsById['download-log-btn'].classList.contains('hidden'), true);
    assert.ok(elementsById['retry-upload-btn'], 'Expected Upload Another Report button');

    // Calling handleAnalysisFailure again must NOT create duplicate retry buttons
    context.handleAnalysisFailure('Duplicate check');
    const retryButtons = elementsById['chat-container'].children.filter(c => c.id === 'retry-upload-btn');
    assert.strictEqual(retryButtons.length, 1);

    // Attempting to send chat during failed state must NOT call /chat
    elementsById['chat-input'].value = 'Should not send';
    await context.sendMessage();
    assert.strictEqual(fetchCalls.filter(c => c.url === '/chat').length, 0);

    // Clicking Upload Another Report restores dropzone and clears error state
    elementsById['retry-upload-btn'].click();
    assert.strictEqual(elementsById['dropzone'].style.display, 'flex');
    assert.strictEqual(elementsById['log-container'].style.display, 'none');
    assert.strictEqual(elementsById['n-doc'].classList.contains('pulse'), true);

    // 2. Subsequent successful analysis enables chat and sets valid session
    streamPayloads = [
        { type: 'session_started', session_id: 'valid-session-456', agents: [] },
        { type: 'agent_done', role: 'Cardiologist', result: 'Cardio OK' },
        { type: 'aggregator_started', role: 'MultidisciplinaryTeam' },
        { type: 'consensus', session_id: 'valid-session-456', consensus: 'Final consensus' },
    ];
    await context.handleFile({ name: 'good.txt' });

    assert.strictEqual(vm.runInContext('session', context), 'valid-session-456');
    assert.strictEqual(elementsById['chat-input'].disabled, false);
    assert.strictEqual(elementsById['chat-btn'].disabled, false);
    assert.strictEqual(elementsById['chat-ui'].style.display, 'flex');
    assert.strictEqual(elementsById['download-log-btn'].classList.contains('hidden'), false);

    elementsById['chat-input'].value = 'Follow-up';
    await context.sendMessage();
    assert.strictEqual(fetchCalls.filter(c => c.url === '/chat').length, 1);
})();
"""
    res = subprocess.run([node_bin, "-e", js_harness, str(app_js_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"JS harness failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_octochains_engine_sync_compatibility():
    from octochains import Engine

    agents = [
        Cardiologist(llm_client=_FakeLLMClient(AgentLLMConfig("Cardiologist", "gemini", "gemini-2.5-flash-lite", "k1"), response="Cardio ok")),
        Psychologist(llm_client=_FakeLLMClient(AgentLLMConfig("Psychologist", "groq", "openai/gpt-oss-120b", "k2"), response="Psych ok")),
        Pulmonologist(llm_client=_FakeLLMClient(AgentLLMConfig("Pulmonologist", "cloudflare", "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "k3", account_id="a1"), response="Pulmo ok")),
        Neurologist(llm_client=_FakeLLMClient(AgentLLMConfig("Neurologist", "groq", "openai/gpt-oss-120b", "k4"), response="Neuro ok")),
    ]
    aggregator = MultidisciplinaryTeam(
        llm_client=_FakeLLMClient(AgentLLMConfig("MultidisciplinaryTeam", "gemini", "gemini-2.5-flash-lite", "k5"), response="Sync consensus ok")
    )

    engine = Engine(agents=agents, aggregator=aggregator)
    report = engine.run(SYNTHETIC_MEDICAL_REPORT)
    assert report.consensus == "Sync consensus ok"
    assert len(report.traces) == 4
    assert all(t.status == "success" for t in report.traces)


# ==============================================================================
# 6. Deterministic Compact Chat Context Optimization Tests
# ==============================================================================


def test_compact_chat_context_preserves_attribution_evidence_uncertainty_and_bounds():
    long_filler = "\n".join(f"Administrative note line {i}: routine intake copy." for i in range(1, 45))
    original_report = (
        "Patient ID: SYNTH-77\n"
        "Age: 58, Female\n"
        "Vitals: BP 142/88 mmHg, HR 84 bpm.\n"
        "Labs: Spirometry FEV1/FVC ratio 0.76.\n"
        "Medications: Simvastatin 20 mg daily.\n"
        + long_filler
    )
    original_reports = {
        "Cardiologist": (
            "1. Cardiovascular Findings\n"
            "Documented BP 142/88 mmHg and HR 84 bpm; taking Simvastatin 20 mg daily.\n"
            "2. Possible Interpretations\n"
            "Findings may suggest intermittent blood pressure elevation, not a confirmed diagnosis.\n"
            "3. Missing Information\n"
            "Prior ECG and ambulatory BP log are not provided.\n"
            "4. Suggested Next Steps\n"
            "Consider home blood pressure monitoring."
        ),
        "Psychologist": (
            "1. Psychological Findings\n"
            "Insufficient psychological evidence documented in the report.\n"
            "2. Possible Interpretations\n"
            "Cannot be determined from the available report.\n"
            "3. Missing Information\n"
            "Sleep and mood history are not provided.\n"
            "4. Suggested Next Steps\n"
            "None specifically justified."
        ),
        "Pulmonologist": (
            "1. Pulmonary Findings\n"
            "Spirometry shows FEV1/FVC ratio 0.76.\n"
            "2. Possible Interpretations\n"
            "Mild borderline airflow change is possible.\n"
            "3. Missing Information\n"
            "Smoking history is not provided.\n"
            "4. Suggested Next Steps\n"
            "Consider repeat spirometry if respiratory symptoms persist."
        ),
    }
    consensus = (
        "1. Supported Health Concerns\n"
        "- Elevated BP reading (Cardiologist) and borderline spirometry (Pulmonologist).\n"
        "2. Specialist Disagreements\n"
        "- Cardiologist and Pulmonologist differ on whether exertional fatigue is primarily cardiac or pulmonary.\n"
        "3. Missing Specialist Reports\n"
        "- Neurologist analysis failed and is unavailable.\n"
        "4. Combined Suggested Next Steps\n"
        "- Home blood pressure monitoring; repeat spirometry if symptoms persist.\n"
        "5. Overall Summary\n"
        "- Findings may suggest multi-system evaluation; Neurologist input unavailable."
    )
    quality_report = {
        "status": "warn",
        "warning_count": 1,
        "failure_count": 0,
        "limitation_note": "Deterministic checks do not guarantee medical accuracy.",
        "final_validation": {"issues": [{"severity": "warn", "message": "Sample validation note"}]},
    }

    compact = build_compact_chat_context(
        original_data=original_report,
        original_reports=original_reports,
        consensus=consensus,
        failed_agents={"Neurologist": "Groq HTTP 503"},
        quality_report=quality_report,
    )

    # All four specialist attributions present
    for role in ("Cardiologist", "Psychologist", "Pulmonologist", "Neurologist"):
        assert f"[{role}]" in compact

    # Units, numbers, uncertainty/modality, disagreements, missing info, failed specialist, next steps, limitations
    assert "142/88 mmHg" in compact
    assert "84 bpm" in compact
    assert "FEV1/FVC ratio 0.76" in compact
    assert "Simvastatin 20 mg daily" in compact
    assert "may suggest" in compact
    assert "not a confirmed diagnosis" in compact
    assert "Cannot be determined" in compact
    assert "differ on whether exertional fatigue" in compact
    assert "Prior ECG and ambulatory BP log are not provided" in compact
    assert "[Neurologist] FAILED / UNAVAILABLE" in compact
    assert "Consider home blood pressure monitoring" in compact
    assert "Deterministic checks do not guarantee medical accuracy" in compact

    # Bounded source excerpt preserves clinical measurements without exceeding bound
    evidence_section = compact.split("SPECIALIST FINDINGS & ATTRIBUTION:")[0]
    assert "Excerpt truncated deterministically" in evidence_section
    assert len(evidence_section) <= ORIGINAL_REPORT_MAX_CHARS + 350
    assert evidence_section.count("\n- ") <= ORIGINAL_REPORT_MAX_LINES + 2

    # No invented diagnoses/claims introduced by deterministic builder
    assert "myocardial infarction" not in compact.lower()
    assert "prescribe" not in compact.lower()


def test_analyze_chat_uses_compact_context_and_preserves_download_log(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    _, auth_headers = _create_test_auth_user_and_headers()

    recorded_prompts: Dict[str, List[str]] = {
        "Cardiologist": [],
        "Psychologist": [],
        "Pulmonologist": [],
        "Neurologist": [],
        "MultidisciplinaryTeam_agg": [],
        "MultidisciplinaryTeam_chat": [],
    }

    specialist_responses = {
        "Cardiologist": (
            "1. Cardiovascular Findings\n"
            "Documented occasional premature atrial contractions (PACs) on ECG and intermittent palpitations.\n"
            "2. Possible Interpretations\n"
            "These findings may suggest benign atrial ectopy; this is not a confirmed diagnosis.\n"
            "3. Missing Information\n"
            "Echocardiogram and cardiac troponin results are not provided.\n"
            "4. Suggested Next Steps\n"
            "Consider 24-hour Holter monitoring."
        ),
        "Psychologist": (
            "1. Psychological Findings\n"
            "Patient reports restless sleep over the past 3 weeks.\n"
            "2. Possible Interpretations\n"
            "Stress-related sleep disturbance is possible and cannot be confirmed without fuller history.\n"
            "3. Missing Information\n"
            "Mood and anxiety screening scores are not provided.\n"
            "4. Suggested Next Steps\n"
            "Consider sleep hygiene discussion."
        ),
        "Pulmonologist": (
            "1. Pulmonary Findings\n"
            "Mild shortness of breath on exertion; spirometry shows FEV1/FVC ratio 0.78 and mildly reduced peak expiratory flow.\n"
            "2. Possible Interpretations\n"
            "Mild airway reactivity is possible; findings do not confirm asthma or COPD.\n"
            "3. Missing Information\n"
            "Oxygen saturation and smoking history are not provided.\n"
            "4. Suggested Next Steps\n"
            "Consider repeat spirometry."
        ),
        "Neurologist": (
            "1. Neurological Findings\n"
            "Occasional tension headaches; cranial nerves II-XII intact with mild tension-type tenderness.\n"
            "2. Possible Interpretations\n"
            "Findings may suggest tension-type headache rather than focal neurological deficit.\n"
            "3. Missing Information\n"
            "Headache frequency log and prior imaging are not provided.\n"
            "4. Suggested Next Steps\n"
            "Monitor headache frequency."
        ),
    }
    consensus_text = (
        "1. Supported Health Concerns\n"
        "- Palpitations/PACs (Cardiologist), sleep disturbance (Psychologist), exertional dyspnea/reduced PEF (Pulmonologist), and tension headaches (Neurologist).\n"
        "2. Specialist Disagreements\n"
        "- No direct contradictions documented across specialists.\n"
        "3. Missing Specialist Reports\n"
        "- All four specialist reports completed.\n"
        "4. Combined Suggested Next Steps\n"
        "- Consider 24-hour Holter monitoring, sleep hygiene discussion, repeat spirometry, and headache monitoring.\n"
        "5. Overall Summary\n"
        "- Multi-system symptoms may warrant coordinated clinical follow-up without confirmed diagnoses."
    )

    class _PromptRecordingFakeClient(BaseLLMClient):
        def __init__(self, cfg: AgentLLMConfig, response_text: str, bucket: str):
            super().__init__(cfg)
            self._response_text = response_text
            self._bucket = bucket

        async def _call_provider(self, prompt: str) -> str:
            recorded_prompts[self._bucket].append(prompt)
            return self._response_text

    def fake_create(cfg: AgentLLMConfig) -> BaseLLMClient:
        if cfg.agent_name == "MultidisciplinaryTeam":
            if cfg.temperature == 0.0:
                return _PromptRecordingFakeClient(cfg, consensus_text, "MultidisciplinaryTeam_agg")
            return _PromptRecordingFakeClient(
                cfg,
                "Based on the documented PACs, 24-hour Holter monitoring was suggested.",
                "MultidisciplinaryTeam_chat",
            )
        return _PromptRecordingFakeClient(cfg, specialist_responses[cfg.agent_name], cfg.agent_name)

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("report.txt", SYNTHETIC_MEDICAL_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    session_id = [e for e in events if e["type"] == "consensus"][0]["session_id"]

    # Zero extra LLM calls during compact context construction
    assert len(recorded_prompts["Cardiologist"]) == 1
    assert len(recorded_prompts["Psychologist"]) == 1
    assert len(recorded_prompts["Pulmonologist"]) == 1
    assert len(recorded_prompts["Neurologist"]) == 1
    assert len(recorded_prompts["MultidisciplinaryTeam_agg"]) == 1
    assert len(recorded_prompts["MultidisciplinaryTeam_chat"]) == 0

    stored = _get_db_context(session_id)
    assert stored is not None
    assert "compact_chat_context" in stored
    compact_ctx = stored["compact_chat_context"]
    # Provider/model/quality trace headers are excluded from compact chat context
    assert "| quality=" not in compact_ctx
    assert "gemini-3.8-flash" not in compact_ctx
    assert "openai/gpt-oss-120b" not in compact_ctx

    # Follow-up /chat uses compact context instead of raw traces + full consensus
    chat_resp = client.post(
        "/chat",
        headers=auth_headers,
        data={"session_id": session_id, "message": "What cardiac follow-up was mentioned?"},
    )
    assert chat_resp.status_code == 200
    assert "Holter" in chat_resp.json()["reply"]
    assert len(recorded_prompts["MultidisciplinaryTeam_chat"]) == 1

    sent_chat_prompt = recorded_prompts["MultidisciplinaryTeam_chat"][0]
    assert "COMPACT CASE CONTEXT:" in sent_chat_prompt
    assert "SPECIALIST REPORTS:" not in sent_chat_prompt
    assert "| quality=" not in sent_chat_prompt
    assert "Patient ID: SYNTH-0001" in sent_chat_prompt
    assert "FEV1/FVC ratio 0.78" in sent_chat_prompt

    legacy_prompt = prompts_mod.CHAT_PROMPT.format(
        traces=stored["traces"],
        consensus=stored["consensus"],
        message="What cardiac follow-up was mentioned?",
    )
    assert len(sent_chat_prompt) < len(legacy_prompt)

    # Second single-turn /chat request does not replay prior chat history and makes 1 call
    chat_resp2 = client.post(
        "/chat",
        headers=auth_headers,
        data={"session_id": session_id, "message": "What pulmonary data is documented?"},
    )
    assert chat_resp2.status_code == 200
    assert len(recorded_prompts["MultidisciplinaryTeam_chat"]) == 2
    assert "What cardiac follow-up was mentioned?" not in recorded_prompts["MultidisciplinaryTeam_chat"][1]

    # /download_log preserves unmodified traces and consensus
    log_resp = client.get(f"/download_log/{session_id}", headers=auth_headers)
    assert log_resp.status_code == 200
    assert stored["traces"] in log_resp.text
    assert stored["consensus"] in log_resp.text
    assert "--- Cardiologist (" in log_resp.text


def test_chat_fallback_handles_manually_seeded_session_and_error_contracts(monkeypatch: pytest.MonkeyPatch):
    _set_test_env(monkeypatch)
    owner_id, auth_headers = _create_test_auth_user_and_headers()

    # Legacy DB session without precomputed compact_chat_context still works via fallback builder
    manual_sid = str(uuid.uuid4())
    with main_mod.session_scope() as db_session:
        save_completed_analysis(
            db_session,
            session_id=manual_sid,
            user_id=owner_id,
            original_data="BP: 128/80 mmHg.",
            consensus_text="Overall Summary: BP 128/80 mmHg; Pulmonologist unavailable.",
            traces_text=(
                "--- Cardiologist (gemini/gemini-3.8-flash | quality=pass (0 warnings, 0 failures)) ---\n"
                "BP 128/80 mmHg noted; no confirmed arrhythmia.\n\n"
                "--- Pulmonologist (cloudflare/llama [FAILED]) ---\n"
                "Cloudflare timeout"
            ),
            compact_chat_context="",
            provider_summary="Cardiologist=gemini:gemini-3.8-flash",
            specialist_results=[
                {
                    "role": "Cardiologist",
                    "status": "success",
                    "provider": "gemini",
                    "model": "gemini-3.8-flash",
                    "report_text": "BP 128/80 mmHg noted; no confirmed arrhythmia.",
                },
                {
                    "role": "Pulmonologist",
                    "status": "failed",
                    "provider": "cloudflare",
                    "model": "llama",
                    "report_text": None,
                    "error_message": "Cloudflare timeout",
                },
            ],
            specialist_validations={},
            final_validation=FinalValidationResult(status="pass", warning_count=0),
            overall_summary=OverallQualitySummary(
                status="pass",
                warning_count=0,
                failure_count=0,
                issue_count=0,
                specialist_warning_count=0,
                specialist_failure_count=0,
                specialist_issue_count=0,
                final_warning_count=0,
                final_failure_count=0,
                final_issue_count=0,
                quality_label="Quality-checked (0 warnings)",
            ),
            failed_agents={"Pulmonologist": "Cloudflare timeout"},
        )

    captured_prompts: List[str] = []

    class _CaptureClient(BaseLLMClient):
        async def _call_provider(self, prompt: str) -> str:
            captured_prompts.append(prompt)
            return "Only BP 128/80 mmHg is documented; Pulmonologist was unavailable."

    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(lambda cfg: _CaptureClient(cfg)),
    )

    client = TestClient(main_mod.app)
    assert client.post("/chat", headers=auth_headers, data={"session_id": "missing", "message": "Hi"}).status_code == 404
    assert client.post("/chat", headers=auth_headers, data={"session_id": manual_sid, "message": "   "}).status_code == 400

    res = client.post("/chat", headers=auth_headers, data={"session_id": manual_sid, "message": "Summarize"})
    assert res.status_code == 200
    assert "128/80 mmHg" in res.json()["reply"]
    assert "| quality=" not in captured_prompts[0]
    assert "[Pulmonologist] FAILED / UNAVAILABLE" in captured_prompts[0]
    assert "[Cardiologist]" in captured_prompts[0]
    seeded_ctx = _get_db_context(manual_sid)
    assert seeded_ctx is not None
    assert isinstance(build_compact_chat_context_from_session(seeded_ctx), str)
