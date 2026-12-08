"""Centralized configuration loader for the OctoChains medical multi-agent system.

Loads environment variables from `.env` files without overwriting existing OS
environment variables, constructs independent per-agent provider configs, and
ensures secrets are never exposed in logs, reprs, or API responses.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import unquote, urlsplit
from dotenv import load_dotenv

logger = logging.getLogger("octochains.config")

SUPPORTED_PROVIDERS = ("gemini", "groq", "cloudflare")

# Strict zero-cost Gemini Flash / Flash-Lite priority order (no paid-only models)
GEMINI_FREE_TIER_MODEL_PRIORITY: Tuple[str, ...] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)

# Conservative default outer retries for Gemini (each attempt already supports
# project-filtered fallback across eligible free-tier models).
DEFAULT_GEMINI_MAX_RETRIES = 1

DEFAULT_MODELS: Dict[str, str] = {
    "gemini": GEMINI_FREE_TIER_MODEL_PRIORITY[0],
    "groq": "openai/gpt-oss-120b",
    "cloudflare": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
}

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_CLOUDFLARE_BASE_URL_TEMPLATE = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"
)


def load_environment() -> List[Path]:
    """Load `.env` files from standard project locations without overriding OS env."""
    webapp_dir = Path(__file__).resolve().parent
    cookbook_dir = webapp_dir.parent
    repo_root = cookbook_dir.parent.parent

    candidates = [
        webapp_dir / ".env",
        cookbook_dir / ".env",
        repo_root / ".env",
    ]
    loaded: List[Path] = []
    for env_path in candidates:
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
            loaded.append(env_path)
    return loaded


def _first_non_empty(*env_names: str, default: str = "") -> str:
    for name in env_names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    return default


def _parse_float(env_name: str, default: float) -> float:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_int(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_optional_float(*env_names: str) -> Optional[float]:
    for env_name in env_names:
        raw = os.getenv(env_name, "").strip()
        if not raw:
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def _parse_optional_int(*env_names: str) -> Optional[int]:
    for env_name in env_names:
        raw = os.getenv(env_name, "").strip()
        if not raw:
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    return None


def _parse_optional_bool(*env_names: str) -> Optional[bool]:
    for env_name in env_names:
        raw = os.getenv(env_name, "").strip().lower()
        if not raw:
            continue
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
    return None


@dataclass(frozen=True)
class AgentLLMConfig:
    """Independent LLM configuration for a single agent or the aggregator."""

    agent_name: str
    provider: str
    model: str
    api_key: str = field(repr=False)
    account_id: Optional[str] = field(default=None, repr=False)
    base_url: Optional[str] = None
    fallback_models: Tuple[str, ...] = ()
    temperature: float = 0.0
    timeout_seconds: float = 45.0
    max_retries: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 16.0
    max_concurrency: int = 2
    fallback_on_timeout: bool = True

    def is_configured(self) -> bool:
        if not self.api_key:
            return False
        if self.provider == "cloudflare" and not self.account_id:
            return False
        return self.provider in SUPPORTED_PROVIDERS

    def safe_metadata(self) -> Dict[str, object]:
        """Return non-secret configuration metadata safe for logs and UI."""
        return {
            "agent_name": self.agent_name,
            "provider": self.provider,
            "model": self.model,
            "fallback_models": list(self.fallback_models),
            "configured": self.is_configured(),
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "fallback_on_timeout": self.fallback_on_timeout,
        }


@dataclass(frozen=True)
class DatabaseConfig:
    """Typed database configuration loaded from environment variables."""

    database_url: str = field(repr=False, default="")
    echo: bool = False
    pool_size: int = 5
    max_overflow: int = 5
    pool_recycle: int = 300

    def is_configured(self) -> bool:
        return bool(self.database_url.strip())

    def safe_metadata(self) -> Dict[str, object]:
        return {
            "configured": self.is_configured(),
            "echo": self.echo,
            "pool_size": self.pool_size,
            "max_overflow": self.max_overflow,
            "pool_recycle": self.pool_recycle,
        }


@dataclass(frozen=True)
class AuthConfig:
    """Typed authentication and OAuth configuration loaded from environment variables."""

    jwt_secret_key: str = field(repr=False, default="")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    google_client_id: Optional[str] = None

    def is_configured(self) -> bool:
        return bool(self.jwt_secret_key.strip())

    def is_google_oauth_configured(self) -> bool:
        return bool((self.google_client_id or "").strip())

    def safe_metadata(self) -> Dict[str, object]:
        return {
            "configured": self.is_configured(),
            "jwt_algorithm": self.jwt_algorithm,
            "access_token_expire_minutes": self.access_token_expire_minutes,
            "google_oauth_configured": self.is_google_oauth_configured(),
        }


@dataclass(frozen=True)
class AgentEnvSpec:
    agent_name: str
    env_prefix: str
    default_provider: str
    provider_key_env_map: Dict[str, tuple[str, ...]]
    default_temperature: float = 0.0


AGENT_ENV_SPECS: Dict[str, AgentEnvSpec] = {
    "Cardiologist": AgentEnvSpec(
        agent_name="Cardiologist",
        env_prefix="CARDIOLOGIST",
        default_provider="gemini",
        provider_key_env_map={
            "gemini": ("GEMINI_CARDIOLOGIST_API_KEY",),
            "groq": ("GROQ_CARDIOLOGIST_API_KEY",),
            "cloudflare": ("CLOUDFLARE_API_TOKEN",),
        },
    ),
    "Psychologist": AgentEnvSpec(
        agent_name="Psychologist",
        env_prefix="PSYCHOLOGIST",
        default_provider="groq",
        provider_key_env_map={
            "groq": ("GROQ_PSYCHOLOGIST_API_KEY",),
            "gemini": ("GEMINI_PSYCHOLOGIST_API_KEY",),
            "cloudflare": ("CLOUDFLARE_API_TOKEN",),
        },
    ),
    "Pulmonologist": AgentEnvSpec(
        agent_name="Pulmonologist",
        env_prefix="PULMONOLOGIST",
        default_provider="cloudflare",
        provider_key_env_map={
            "cloudflare": ("CLOUDFLARE_API_TOKEN",),
            "gemini": ("GEMINI_PULMONOLOGIST_API_KEY",),
            "groq": ("GROQ_PULMONOLOGIST_API_KEY",),
        },
    ),
    "Neurologist": AgentEnvSpec(
        agent_name="Neurologist",
        env_prefix="NEUROLOGIST",
        default_provider="groq",
        provider_key_env_map={
            "groq": ("GROQ_NEUROLOGIST_API_KEY",),
            "gemini": ("GEMINI_NEUROLOGIST_API_KEY",),
            "cloudflare": ("CLOUDFLARE_API_TOKEN",),
        },
    ),
    "MultidisciplinaryTeam": AgentEnvSpec(
        agent_name="MultidisciplinaryTeam",
        env_prefix="AGGREGATOR",
        default_provider="gemini",
        provider_key_env_map={
            "gemini": ("GEMINI_AGGREGATOR_API_KEY",),
            "groq": ("GROQ_AGGREGATOR_API_KEY",),
            "cloudflare": ("CLOUDFLARE_API_TOKEN",),
        },
    ),
}


def _build_gemini_model_chain(agent_name: str, prefix: str, configured_model: str) -> Tuple[str, ...]:
    """Build an ordered free-tier-only Gemini model priority list."""
    allowed = set(GEMINI_FREE_TIER_MODEL_PRIORITY)

    raw_fallback = _first_non_empty(
        f"{prefix}_FALLBACK_MODELS",
        "GEMINI_FALLBACK_MODELS",
        default="",
    )
    base_priority: List[str] = []
    if raw_fallback:
        for item in raw_fallback.split(","):
            candidate = item.strip().removeprefix("models/")
            if not candidate:
                continue
            if candidate not in allowed:
                logger.warning(
                    "[%s] Ignoring non-free-tier or unrecognized Gemini fallback model '%s'.",
                    agent_name,
                    candidate,
                )
                continue
            if candidate not in base_priority:
                base_priority.append(candidate)

    for default_candidate in GEMINI_FREE_TIER_MODEL_PRIORITY:
        if default_candidate not in base_priority:
            base_priority.append(default_candidate)

    ordered: List[str] = []
    normalized_configured = configured_model.strip().removeprefix("models/")
    if normalized_configured:
        if normalized_configured in allowed:
            ordered.append(normalized_configured)
        else:
            logger.warning(
                "[%s] Configured Gemini model '%s' is not in the approved free-tier list; "
                "falling back to free-tier priority order starting with '%s'.",
                agent_name,
                normalized_configured,
                base_priority[0],
            )

    for candidate in base_priority:
        if candidate not in ordered:
            ordered.append(candidate)

    return tuple(ordered)


def build_agent_config(
    agent_name: str,
    *,
    temperature_override: Optional[float] = None,
) -> AgentLLMConfig:
    """Build an independent `AgentLLMConfig` from environment variables."""
    if agent_name not in AGENT_ENV_SPECS:
        raise ValueError(f"Unknown agent '{agent_name}'. Expected one of {list(AGENT_ENV_SPECS)}.")

    spec = AGENT_ENV_SPECS[agent_name]
    prefix = spec.env_prefix

    provider = _first_non_empty(
        f"{prefix}_PROVIDER",
        default=spec.default_provider,
    ).lower()

    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}' configured for {agent_name}. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    provider_upper = provider.upper()
    configured_model = _first_non_empty(
        f"{prefix}_MODEL",
        f"{provider_upper}_{prefix}_MODEL",
        default=DEFAULT_MODELS[provider],
    )

    fallback_models: Tuple[str, ...] = ()
    model = configured_model
    if provider == "gemini":
        fallback_models = _build_gemini_model_chain(agent_name, prefix, configured_model)
        model = fallback_models[0]

    provider_key_envs = spec.provider_key_env_map.get(provider, ())
    api_key = _first_non_empty(
        f"{prefix}_API_KEY",
        *provider_key_envs,
        default="",
    )

    account_id: Optional[str] = None
    base_url: Optional[str] = _first_non_empty(f"{prefix}_BASE_URL", default="") or None

    if provider == "groq" and not base_url:
        base_url = _first_non_empty("GROQ_BASE_URL", default=DEFAULT_GROQ_BASE_URL)
    elif provider == "cloudflare":
        account_id = _first_non_empty(
            f"{prefix}_ACCOUNT_ID",
            f"CLOUDFLARE_{prefix}_ACCOUNT_ID",
            "CLOUDFLARE_ACCOUNT_ID",
            default="",
        ) or None
        if not base_url:
            custom_cf_url = _first_non_empty("CLOUDFLARE_AI_BASE_URL", default="")
            if custom_cf_url:
                base_url = (
                    custom_cf_url.format(account_id=account_id)
                    if account_id and "{account_id}" in custom_cf_url
                    else custom_cf_url
                )
            elif account_id:
                base_url = DEFAULT_CLOUDFLARE_BASE_URL_TEMPLATE.format(account_id=account_id)

    temperature = (
        temperature_override
        if temperature_override is not None
        else _parse_float(f"{prefix}_TEMPERATURE", spec.default_temperature)
    )

    timeout_override = _parse_optional_float(
        f"{prefix}_TIMEOUT_SECONDS",
        f"{provider_upper}_TIMEOUT_SECONDS",
    )
    timeout_seconds = max(
        0.05,
        timeout_override if timeout_override is not None else _parse_float("LLM_TIMEOUT_SECONDS", 45.0),
    )

    explicit_max_retries = _parse_optional_int(
        f"{prefix}_MAX_RETRIES",
        f"{provider_upper}_MAX_RETRIES",
    )
    if explicit_max_retries is not None:
        max_retries = max(0, explicit_max_retries)
    else:
        global_max_retries = max(0, _parse_int("LLM_MAX_RETRIES", 3))
        if provider == "gemini":
            max_retries = min(global_max_retries, DEFAULT_GEMINI_MAX_RETRIES)
        else:
            max_retries = global_max_retries

    fallback_on_timeout_override = _parse_optional_bool(
        f"{prefix}_FALLBACK_ON_TIMEOUT",
        f"{provider_upper}_FALLBACK_ON_TIMEOUT",
        "LLM_FALLBACK_ON_TIMEOUT",
    )
    fallback_on_timeout = True if fallback_on_timeout_override is None else fallback_on_timeout_override

    return AgentLLMConfig(
        agent_name=agent_name,
        provider=provider,
        model=model,
        api_key=api_key,
        account_id=account_id,
        base_url=base_url,
        fallback_models=fallback_models,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        retry_base_delay=max(0.1, _parse_float("LLM_RETRY_BASE_DELAY", 1.0)),
        retry_max_delay=max(1.0, _parse_float("LLM_RETRY_MAX_DELAY", 16.0)),
        max_concurrency=max(1, _parse_int("LLM_PROVIDER_CONCURRENCY", 2)),
        fallback_on_timeout=fallback_on_timeout,
    )


def load_all_agent_configs() -> Dict[str, AgentLLMConfig]:
    """Load configurations for all 4 specialist agents and the Aggregator."""
    load_environment()
    return {
        name: build_agent_config(name)
        for name in AGENT_ENV_SPECS
    }


def load_database_config() -> DatabaseConfig:
    """Load typed PostgreSQL/Neon database configuration from environment variables."""
    echo_val = _parse_optional_bool("DB_ECHO")
    return DatabaseConfig(
        database_url=_first_non_empty("DATABASE_URL", default=""),
        echo=False if echo_val is None else echo_val,
        pool_size=max(1, _parse_int("DB_POOL_SIZE", 5)),
        max_overflow=max(0, _parse_int("DB_MAX_OVERFLOW", 5)),
        pool_recycle=max(30, _parse_int("DB_POOL_RECYCLE", 300)),
    )


def load_auth_config() -> AuthConfig:
    """Load typed JWT and Google OAuth client configuration from environment variables."""
    google_client_id = _first_non_empty("GOOGLE_CLIENT_ID", default="") or None
    return AuthConfig(
        jwt_secret_key=_first_non_empty("JWT_SECRET_KEY", default=""),
        jwt_algorithm=_first_non_empty("JWT_ALGORITHM", default="HS256"),
        access_token_expire_minutes=max(1, _parse_int("ACCESS_TOKEN_EXPIRE_MINUTES", 60)),
        google_client_id=google_client_id,
    )


_DSN_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:@/\s]+:)([^@/\s]+)(@)")


def _extract_dsn_passwords(dsn: str) -> Set[str]:
    passwords: Set[str] = set()
    cleaned = dsn.strip()
    if not cleaned or "://" not in cleaned:
        return passwords
    try:
        parsed = urlsplit(cleaned)
        if parsed.password:
            passwords.add(parsed.password)
            decoded = unquote(parsed.password)
            if decoded:
                passwords.add(decoded)
    except ValueError:
        pass
    return passwords


def collect_secret_values(configs: Optional[Dict[str, AgentLLMConfig]] = None) -> Set[str]:
    """Collect active secret values so error sanitizers can redact them."""
    secrets: Set[str] = set()
    if configs:
        for cfg in configs.values():
            if cfg.api_key:
                secrets.add(cfg.api_key)
    for key_name, value in os.environ.items():
        upper = key_name.upper()
        trimmed = value.strip()
        if not trimmed:
            continue
        if any(token in upper for token in ("API_KEY", "API_TOKEN", "SECRET", "TOKEN", "PASSWORD", "PASSWD")):
            secrets.add(trimmed)
        if upper in ("DATABASE_URL", "DB_URL") or "://" in trimmed:
            secrets.update(_extract_dsn_passwords(trimmed))
    return {s for s in secrets if s}


def sanitize_error_message(message: str, secrets: Optional[Set[str]] = None) -> str:
    """Ensure no API keys, bearer tokens, or DB passwords ever appear in logs or client messages."""
    sanitized = _DSN_CREDENTIALS_RE.sub(r"\1[REDACTED]\3", str(message))
    active_secrets = collect_secret_values() if secrets is None else secrets
    for secret in sorted(active_secrets, key=len, reverse=True):
        if secret and secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return sanitized
