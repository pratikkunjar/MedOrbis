"""Centralized LLM factory for multi-provider execution.

Supports Google Gemini (`google-genai`), Groq (OpenAI-compatible endpoint via
`openai`), and Cloudflare Workers AI (OpenAI-compatible endpoint via `httpx`)
with per-agent isolation, bounded retries with exponential backoff, per-provider
concurrency control, timeout enforcement, and secret redaction.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import logging
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Set

import httpx
import openai
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from config import (
    AgentLLMConfig,
    DEFAULT_CLOUDFLARE_BASE_URL_TEMPLATE,
    DEFAULT_GROQ_BASE_URL,
    GEMINI_FREE_TIER_MODEL_PRIORITY,
    collect_secret_values,
    sanitize_error_message,
)

logger = logging.getLogger("octochains.llm_factory")


# ==============================================================================
# Exception Hierarchy
# ==============================================================================

class LLMError(Exception):
    """Base exception for LLM provider failures (never exposes API secrets)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        agent_name: str,
        retryable: bool = False,
        status_code: Optional[int] = None,
    ):
        self.provider = provider
        self.agent_name = agent_name
        self.retryable = retryable
        self.status_code = status_code
        super().__init__(sanitize_error_message(message))


class LLMConfigurationError(LLMError):
    """Missing or invalid provider configuration (not retryable)."""

    def __init__(self, message: str, *, provider: str, agent_name: str):
        super().__init__(message, provider=provider, agent_name=agent_name, retryable=False)


class LLMAuthenticationError(LLMError):
    """Invalid API key or insufficient permissions (401/403, not retryable)."""

    def __init__(self, message: str, *, provider: str, agent_name: str, status_code: int = 401):
        super().__init__(
            message, provider=provider, agent_name=agent_name, retryable=False, status_code=status_code
        )


class LLMBadRequestError(LLMError):
    """Invalid model ID or malformed request (400/404/422, not retryable)."""

    def __init__(self, message: str, *, provider: str, agent_name: str, status_code: int = 400):
        super().__init__(
            message, provider=provider, agent_name=agent_name, retryable=False, status_code=status_code
        )


class LLMRateLimitError(LLMError):
    """Rate limit or quota exceeded (429, retryable with backoff)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        agent_name: str,
        retry_after: Optional[float] = None,
    ):
        self.retry_after = retry_after
        super().__init__(
            message, provider=provider, agent_name=agent_name, retryable=True, status_code=429
        )


class LLMTransientError(LLMError):
    """Temporary server/network/timeout error (5xx/timeout, retryable unless exhausted)."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        agent_name: str,
        status_code: Optional[int] = None,
        retryable: bool = True,
    ):
        super().__init__(
            message,
            provider=provider,
            agent_name=agent_name,
            retryable=retryable,
            status_code=status_code,
        )


class LLMEmptyResponseError(LLMError):
    """Provider returned an empty or whitespace-only response."""

    def __init__(self, message: str, *, provider: str, agent_name: str):
        super().__init__(message, provider=provider, agent_name=agent_name, retryable=True)


# ==============================================================================
# Per-Provider Concurrency Registry
# ==============================================================================

class ProviderConcurrencyManager:
    """Maintains per-loop, per-credential semaphores to respect provider limits."""

    def __init__(self) -> None:
        self._semaphores: Dict[tuple[int, str], asyncio.Semaphore] = {}

    @staticmethod
    def bucket_key(config: AgentLLMConfig) -> str:
        if config.provider == "cloudflare" and config.account_id:
            identity = config.account_id
        else:
            identity = hashlib.sha256(config.api_key.encode("utf-8")).hexdigest()[:12]
        return f"{config.provider}:{identity}"

    def get_semaphore(self, config: AgentLLMConfig) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        key = (id(loop), self.bucket_key(config))
        semaphore = self._semaphores.get(key)
        if semaphore is None:
            semaphore = asyncio.Semaphore(max(1, config.max_concurrency))
            self._semaphores[key] = semaphore
        return semaphore


_CONCURRENCY_MANAGER = ProviderConcurrencyManager()

GEMINI_MODEL_DISCOVERY_CACHE_TTL_SECONDS = 15 * 60.0


@dataclass(frozen=True)
class _ModelDiscoveryCacheEntry:
    models: tuple[str, ...]
    expires_at: float


class GeminiModelDiscoveryCache:
    """Process-level async TTL cache for verified Gemini free-tier model lists.

    Entries are keyed by ``(ProviderConcurrencyManager.bucket_key(config), candidates)``
    so separate credentials/projects and candidate lists never share cache state.
    """

    def __init__(self, ttl_seconds: float = GEMINI_MODEL_DISCOVERY_CACHE_TTL_SECONDS) -> None:
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self._entries: Dict[tuple[str, tuple[str, ...]], _ModelDiscoveryCacheEntry] = {}
        self._locks: Dict[tuple[int, tuple[str, tuple[str, ...]]], asyncio.Lock] = {}

    @staticmethod
    def make_key(
        config: AgentLLMConfig,
        candidates: tuple[str, ...],
    ) -> tuple[str, tuple[str, ...]]:
        return (ProviderConcurrencyManager.bucket_key(config), tuple(candidates))

    def get_lock(self, key: tuple[str, tuple[str, ...]]) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        loop_key = (id(loop), key)
        lock = self._locks.get(loop_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[loop_key] = lock
        return lock

    def get(self, key: tuple[str, tuple[str, ...]]) -> Optional[tuple[str, ...]]:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if time.monotonic() >= entry.expires_at:
            self._entries.pop(key, None)
            return None
        return entry.models

    def set(self, key: tuple[str, tuple[str, ...]], models: tuple[str, ...]) -> None:
        if not models or self.ttl_seconds <= 0:
            return
        self._entries[key] = _ModelDiscoveryCacheEntry(
            models=tuple(models),
            expires_at=time.monotonic() + self.ttl_seconds,
        )

    def invalidate(self, key: tuple[str, tuple[str, ...]]) -> None:
        self._entries.pop(key, None)

    def invalidate_if_contains(self, key: tuple[str, tuple[str, ...]], model: str) -> bool:
        entry = self._entries.get(key)
        if entry is not None and model in entry.models:
            self._entries.pop(key, None)
            return True
        return False

    def clear(self) -> None:
        self._entries.clear()
        self._locks.clear()


_GEMINI_MODEL_DISCOVERY_CACHE = GeminiModelDiscoveryCache()


def clear_gemini_model_discovery_cache() -> None:
    """Clear the process-level Gemini model discovery cache."""
    _GEMINI_MODEL_DISCOVERY_CACHE.clear()


def _parse_retry_after(headers: Optional[httpx.Headers | Dict[str, str]]) -> Optional[float]:
    if not headers:
        return None
    val = headers.get("retry-after") or headers.get("Retry-After")
    if not val:
        return None
    try:
        seconds = float(val)
        return max(0.0, min(seconds, 30.0))
    except ValueError:
        return None


# ==============================================================================
# Base LLM Client with Retry / Backoff / Timeout / Sanitization
# ==============================================================================

class BaseLLMClient(ABC):
    """Common execution wrapper for all provider clients."""

    def __init__(
        self,
        config: AgentLLMConfig,
        concurrency_manager: Optional[ProviderConcurrencyManager] = None,
    ):
        self.config = config
        self._concurrency_manager = concurrency_manager or _CONCURRENCY_MANAGER
        self._secrets: Set[str] = collect_secret_values({config.agent_name: config})
        if config.api_key:
            self._secrets.add(config.api_key)

    @property
    def active_model(self) -> str:
        """Return the model currently selected/used by this client."""
        return self.config.model

    def _sanitize(self, text: str) -> str:
        return sanitize_error_message(text, self._secrets)

    def _validate_config(self) -> None:
        if not self.config.api_key:
            raise LLMConfigurationError(
                f"Missing API key/token for {self.config.agent_name} (provider: {self.config.provider}).",
                provider=self.config.provider,
                agent_name=self.config.agent_name,
            )
        if self.config.provider == "cloudflare" and not self.config.account_id:
            raise LLMConfigurationError(
                f"Missing CLOUDFLARE_ACCOUNT_ID for {self.config.agent_name}.",
                provider=self.config.provider,
                agent_name=self.config.agent_name,
            )

    def _prepare_request(self) -> None:
        """Hook called once at the start of agenerate() before retry attempts."""
        return None

    def _outer_call_timeout(self) -> Optional[float]:
        """Per-attempt timeout enforced around _call_provider() in agenerate().

        Providers that enforce per-model timeouts across an internal fallback
        chain override this to return None so an outer wait_for does not cancel
        fallback attempts prematurely.
        """
        return self.config.timeout_seconds

    @abstractmethod
    async def _call_provider(self, prompt: str) -> str:
        """Perform a single provider request and return non-empty text."""

    async def agenerate(self, prompt: str) -> str:
        """Execute LLM request asynchronously with concurrency control and retries."""
        self._validate_config()
        self._prepare_request()
        semaphore = self._concurrency_manager.get_semaphore(self.config)
        max_attempts = 1 + max(0, self.config.max_retries)
        outer_timeout = self._outer_call_timeout()
        last_error: Optional[LLMError] = None

        for attempt in range(max_attempts):
            try:
                async with semaphore:
                    if outer_timeout is not None:
                        text = await asyncio.wait_for(
                            self._call_provider(prompt),
                            timeout=outer_timeout,
                        )
                    else:
                        text = await self._call_provider(prompt)
                cleaned = (text or "").strip()
                if not cleaned:
                    raise LLMEmptyResponseError(
                        f"{self.config.provider} returned an empty response for {self.config.agent_name}.",
                        provider=self.config.provider,
                        agent_name=self.config.agent_name,
                    )
                return cleaned

            except asyncio.TimeoutError as exc:
                last_error = LLMTransientError(
                    f"{self.config.provider} request timed out after {self.config.timeout_seconds}s.",
                    provider=self.config.provider,
                    agent_name=self.config.agent_name,
                )
                logger.warning(
                    "[%s] Timeout on attempt %d/%d (%s/%s)",
                    self.config.agent_name,
                    attempt + 1,
                    max_attempts,
                    self.config.provider,
                    self.config.model,
                )
            except LLMError as exc:
                last_error = exc
                if not exc.retryable:
                    logger.error(
                        "[%s] Non-retryable error (%s/%s): %s",
                        self.config.agent_name,
                        self.config.provider,
                        self.config.model,
                        self._sanitize(str(exc)),
                    )
                    raise
                logger.warning(
                    "[%s] Retryable error on attempt %d/%d (%s/%s): %s",
                    self.config.agent_name,
                    attempt + 1,
                    max_attempts,
                    self.config.provider,
                    self.config.model,
                    self._sanitize(str(exc)),
                )
            except Exception as exc:  # Defensive fallback for unexpected SDK exceptions
                last_error = LLMTransientError(
                    self._sanitize(f"Unexpected {self.config.provider} error: {exc}"),
                    provider=self.config.provider,
                    agent_name=self.config.agent_name,
                )
                logger.warning(
                    "[%s] Unexpected error on attempt %d/%d (%s/%s): %s",
                    self.config.agent_name,
                    attempt + 1,
                    max_attempts,
                    self.config.provider,
                    self.config.model,
                    self._sanitize(str(exc)),
                )

            if attempt < max_attempts - 1:
                if isinstance(last_error, LLMRateLimitError) and last_error.retry_after is not None:
                    delay = min(last_error.retry_after, self.config.retry_max_delay)
                else:
                    exp_delay = self.config.retry_base_delay * (2 ** attempt)
                    jitter = random.uniform(0.0, 0.35 * exp_delay)
                    delay = min(exp_delay + jitter, self.config.retry_max_delay)
                await asyncio.sleep(delay)

        assert last_error is not None
        raise last_error

    def generate(self, prompt: str) -> str:
        """Synchronous convenience wrapper compatible with the OctoChains framework `llm_callable` contract."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.agenerate(prompt))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.agenerate(prompt)).result()

    async def aclose(self) -> None:
        """Optional cleanup hook for underlying async transports."""
        return None


# ==============================================================================
# Provider Implementations
# ==============================================================================

class GeminiLLMClient(BaseLLMClient):
    """Google Gemini provider using the official `google-genai` SDK.

    Verifies project-level free-tier model availability before generation and
    falls back across approved free-tier models only on model-not-found or
    model-unavailable errors (never on authentication or invalid-key errors).
    """

    _AUTH_ERROR_MARKERS = (
        "api key",
        "api_key_invalid",
        "invalid api key",
        "permission denied",
        "unauthenticated",
        "unauthorized",
    )
    _MODEL_UNAVAILABLE_MARKERS = (
        "not found",
        "not supported",
        "not available",
        "unavailable",
        "deprecated",
        "retired",
        "shut down",
        "unknown model",
        "does not exist",
    )

    def __init__(
        self,
        config: AgentLLMConfig,
        concurrency_manager: Optional[ProviderConcurrencyManager] = None,
        discovery_cache: Optional[GeminiModelDiscoveryCache] = None,
    ):
        super().__init__(config, concurrency_manager=concurrency_manager)
        http_timeout_ms = max(1, int(config.timeout_seconds * 1000))
        self._client = (
            genai.Client(
                api_key=config.api_key,
                http_options=genai_types.HttpOptions(timeout=http_timeout_ms),
            )
            if config.api_key
            else None
        )
        self._discovery_cache = discovery_cache or _GEMINI_MODEL_DISCOVERY_CACHE
        self._accessible_models: Optional[tuple[str, ...]] = None
        self._selected_model: Optional[str] = None
        self._timed_out_models: Set[str] = set()
        self._request_failed_models: Set[str] = set()
        self._permanently_unavailable_models: Set[str] = set()
        self._last_request_succeeded: Optional[bool] = None

    def _prepare_request(self) -> None:
        self._timed_out_models.clear()
        self._request_failed_models.clear()
        if self._last_request_succeeded is False and self._accessible_models:
            for candidate in self._accessible_models:
                if candidate not in self._permanently_unavailable_models:
                    self._selected_model = candidate
                    break
        self._last_request_succeeded = None

    def _outer_call_timeout(self) -> Optional[float]:
        # GeminiLLMClient enforces config.timeout_seconds individually on
        # models.list() and each generate_content() fallback attempt.
        return None

    @property
    def active_model(self) -> str:
        return self._selected_model or self.config.model

    def _free_tier_candidates(self) -> tuple[str, ...]:
        allowed = set(GEMINI_FREE_TIER_MODEL_PRIORITY)
        raw_chain = self.config.fallback_models or (self.config.model,)
        filtered: list[str] = []
        for candidate in raw_chain:
            normalized = candidate.strip().removeprefix("models/")
            if normalized in allowed and normalized not in filtered:
                filtered.append(normalized)
        if not filtered:
            raise LLMConfigurationError(
                f"No free-tier Gemini models configured for {self.config.agent_name}. "
                f"Paid-only models are disabled.",
                provider="gemini",
                agent_name=self.config.agent_name,
            )
        return tuple(filtered)

    def _classify_api_error(self, exc: genai_errors.APIError) -> tuple[LLMError, bool]:
        """Classify Gemini APIError into (LLMError, should_fallback_to_next_model)."""
        code = getattr(exc, "code", None)
        raw_text = str(exc)
        lower_msg = raw_text.lower()
        msg = self._sanitize(f"Gemini API error (HTTP {code}): {exc}")

        # Never fallback on invalid API keys, permissions, or auth errors
        if code in (401, 403) or any(marker in lower_msg for marker in self._AUTH_ERROR_MARKERS):
            return (
                LLMAuthenticationError(
                    msg,
                    provider="gemini",
                    agent_name=self.config.agent_name,
                    status_code=code or 401,
                ),
                False,
            )

        if code == 429:
            return (
                LLMRateLimitError(msg, provider="gemini", agent_name=self.config.agent_name),
                False,
            )

        is_model_unavailable = (
            code == 404
            or (code == 503)
            or (
                code == 400
                and "model" in lower_msg
                and any(marker in lower_msg for marker in self._MODEL_UNAVAILABLE_MARKERS)
            )
            or ("model" in lower_msg and "unavailable" in lower_msg)
        )
        if is_model_unavailable:
            if code in (400, 404, 422):
                err: LLMError = LLMBadRequestError(
                    msg,
                    provider="gemini",
                    agent_name=self.config.agent_name,
                    status_code=code,
                )
            else:
                err = LLMTransientError(
                    msg,
                    provider="gemini",
                    agent_name=self.config.agent_name,
                    status_code=code,
                )
            return err, True

        if code in (400, 422):
            return (
                LLMBadRequestError(
                    msg, provider="gemini", agent_name=self.config.agent_name, status_code=code
                ),
                False,
            )

        return (
            LLMTransientError(
                msg, provider="gemini", agent_name=self.config.agent_name, status_code=code
            ),
            False,
        )

    def _apply_discovered_models(self, accessible: tuple[str, ...]) -> None:
        self._accessible_models = accessible
        if (
            self._selected_model is None
            or self._selected_model not in accessible
            or self._selected_model in self._permanently_unavailable_models
        ):
            for candidate in accessible:
                if candidate not in self._permanently_unavailable_models:
                    self._selected_model = candidate
                    break
            else:
                self._selected_model = accessible[0]

    async def verify_and_filter_models(self) -> tuple[str, ...]:
        """Verify model availability against the agent's own Gemini project."""
        if self._accessible_models is not None:
            self._apply_discovered_models(self._accessible_models)
            return self._accessible_models

        assert self._client is not None
        candidates = self._free_tier_candidates()
        cache_key = self._discovery_cache.make_key(self.config, candidates)

        cached = self._discovery_cache.get(cache_key)
        if cached is not None:
            self._apply_discovered_models(cached)
            logger.debug(
                "[%s] Reusing cached Gemini project models=%s; selected model=%s",
                self.config.agent_name,
                list(cached),
                self._selected_model,
            )
            return cached

        lock = self._discovery_cache.get_lock(cache_key)
        async with lock:
            cached = self._discovery_cache.get(cache_key)
            if cached is not None:
                self._apply_discovered_models(cached)
                logger.debug(
                    "[%s] Reusing cached Gemini project models=%s; selected model=%s",
                    self.config.agent_name,
                    list(cached),
                    self._selected_model,
                )
                return cached

            try:
                async def _fetch_project_models() -> Set[str]:
                    pager = await self._client.aio.models.list()
                    models_set: Set[str] = set()
                    if hasattr(pager, "__aiter__"):
                        async for model_info in pager:
                            name = getattr(model_info, "name", None)
                            actions = getattr(model_info, "supported_actions", None)
                            if name and (not actions or "generateContent" in actions):
                                models_set.add(str(name).removeprefix("models/"))
                    else:
                        for model_info in pager:
                            name = getattr(model_info, "name", None)
                            actions = getattr(model_info, "supported_actions", None)
                            if name and (not actions or "generateContent" in actions):
                                models_set.add(str(name).removeprefix("models/"))
                    return models_set

                project_models = await asyncio.wait_for(
                    _fetch_project_models(),
                    timeout=self.config.timeout_seconds,
                )
            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                raise LLMTransientError(
                    self._sanitize(
                        f"Gemini model list verification timed out after {self.config.timeout_seconds}s."
                    ),
                    provider="gemini",
                    agent_name=self.config.agent_name,
                ) from exc
            except genai_errors.APIError as exc:
                classified, _ = self._classify_api_error(exc)
                raise classified from exc
            except (httpx.HTTPError, ConnectionError, OSError) as exc:
                raise LLMTransientError(
                    self._sanitize(f"Gemini model list verification error: {exc}"),
                    provider="gemini",
                    agent_name=self.config.agent_name,
                ) from exc

            accessible = tuple(m for m in candidates if m in project_models)
            if not accessible:
                raise LLMBadRequestError(
                    f"None of the configured free-tier Gemini models {list(candidates)} are "
                    f"accessible for {self.config.agent_name}'s Gemini project.",
                    provider="gemini",
                    agent_name=self.config.agent_name,
                    status_code=404,
                )

            self._discovery_cache.set(cache_key, accessible)
            self._apply_discovered_models(accessible)
            logger.info(
                "[%s] Verified Gemini project models=%s; selected model=%s",
                self.config.agent_name,
                list(accessible),
                self._selected_model,
            )
            return accessible

    async def _call_provider(self, prompt: str) -> str:
        assert self._client is not None
        accessible = await self.verify_and_filter_models()
        excluded = (
            self._permanently_unavailable_models
            | self._timed_out_models
            | self._request_failed_models
        )
        eligible = [m for m in accessible if m not in excluded]
        if not eligible:
            self._last_request_succeeded = False
            raise LLMTransientError(
                f"All eligible free-tier Gemini models failed or timed out for {self.config.agent_name}.",
                provider="gemini",
                agent_name=self.config.agent_name,
                retryable=False,
            )

        start_idx = eligible.index(self._selected_model) if self._selected_model in eligible else 0
        remaining_candidates = eligible[start_idx:]
        last_error: Optional[LLMError] = None

        for idx, candidate_model in enumerate(remaining_candidates):
            self._selected_model = candidate_model
            has_next = idx < len(remaining_candidates) - 1
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=candidate_model,
                        contents=prompt,
                        config=genai_types.GenerateContentConfig(
                            temperature=self.config.temperature,
                        ),
                    ),
                    timeout=self.config.timeout_seconds,
                )
                text = getattr(response, "text", None)
                if text:
                    self._last_request_succeeded = True
                    return text
                candidates = getattr(response, "candidates", None) or []
                parts_text = []
                for candidate in candidates:
                    content = getattr(candidate, "content", None)
                    for part in (getattr(content, "parts", None) or []):
                        part_text = getattr(part, "text", None)
                        if part_text:
                            parts_text.append(part_text)
                self._last_request_succeeded = True
                return "\n".join(parts_text)

            except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
                self._timed_out_models.add(candidate_model)
                timeout_err = LLMTransientError(
                    self._sanitize(
                        f"Gemini model '{candidate_model}' timed out after {self.config.timeout_seconds}s."
                    ),
                    provider="gemini",
                    agent_name=self.config.agent_name,
                    retryable=False,
                )
                last_error = timeout_err
                if has_next and self.config.fallback_on_timeout:
                    next_model = remaining_candidates[idx + 1]
                    logger.warning(
                        "[%s] Gemini model '%s' timed out after %ss; falling back to '%s'",
                        self.config.agent_name,
                        candidate_model,
                        self.config.timeout_seconds,
                        next_model,
                    )
                    self._selected_model = next_model
                    continue
                logger.error(
                    "[%s] Gemini model '%s' timed out after %ss; stopping without retrying timed-out model.",
                    self.config.agent_name,
                    candidate_model,
                    self.config.timeout_seconds,
                )
                self._last_request_succeeded = False
                raise timeout_err from exc

            except genai_errors.APIError as exc:
                classified, should_fallback = self._classify_api_error(exc)
                last_error = classified
                if not should_fallback:
                    if not classified.retryable:
                        self._last_request_succeeded = False
                    raise classified from exc

                self._request_failed_models.add(candidate_model)
                if classified.status_code in (400, 404):
                    self._permanently_unavailable_models.add(candidate_model)
                if classified.status_code == 404 or (
                    classified.status_code == 400 and should_fallback
                ):
                    cache_key = self._discovery_cache.make_key(
                        self.config, self._free_tier_candidates()
                    )
                    self._discovery_cache.invalidate_if_contains(cache_key, candidate_model)

                if has_next:
                    next_model = remaining_candidates[idx + 1]
                    logger.warning(
                        "[%s] Gemini model '%s' unavailable/not found (%s); falling back to '%s'",
                        self.config.agent_name,
                        candidate_model,
                        self._sanitize(str(classified)),
                        next_model,
                    )
                    self._selected_model = next_model
                    continue

                classified.retryable = False
                self._last_request_succeeded = False
                logger.error(
                    "[%s] Gemini fallback chain exhausted at '%s' (%s); skipping outer retries.",
                    self.config.agent_name,
                    candidate_model,
                    self._sanitize(str(classified)),
                )
                raise classified from exc

            except (httpx.HTTPError, ConnectionError, OSError) as exc:
                raise LLMTransientError(
                    self._sanitize(f"Gemini connection error: {exc}"),
                    provider="gemini",
                    agent_name=self.config.agent_name,
                ) from exc

        self._last_request_succeeded = False
        assert last_error is not None
        last_error.retryable = False
        raise last_error


class GroqLLMClient(BaseLLMClient):
    """Groq provider using Groq's OpenAI-compatible API (`https://api.groq.com/openai/v1`)."""

    def __init__(
        self,
        config: AgentLLMConfig,
        concurrency_manager: Optional[ProviderConcurrencyManager] = None,
    ):
        super().__init__(config, concurrency_manager=concurrency_manager)
        base_url = config.base_url or DEFAULT_GROQ_BASE_URL
        self._client = (
            openai.AsyncOpenAI(
                api_key=config.api_key,
                base_url=base_url,
                timeout=config.timeout_seconds,
                max_retries=0,
            )
            if config.api_key
            else None
        )

    async def _call_provider(self, prompt: str) -> str:
        assert self._client is not None
        try:
            completion = await self._client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
            )
            choices = getattr(completion, "choices", None) or []
            if not choices:
                return ""
            message = choices[0].message
            return (getattr(message, "content", None) or "")

        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise LLMAuthenticationError(
                self._sanitize(f"Groq authentication error: {exc}"),
                provider="groq",
                agent_name=self.config.agent_name,
                status_code=getattr(exc, "status_code", 401) or 401,
            ) from exc
        except (openai.BadRequestError, openai.NotFoundError, openai.UnprocessableEntityError) as exc:
            raise LLMBadRequestError(
                self._sanitize(f"Groq invalid request/model error: {exc}"),
                provider="groq",
                agent_name=self.config.agent_name,
                status_code=getattr(exc, "status_code", 400) or 400,
            ) from exc
        except openai.RateLimitError as exc:
            response = getattr(exc, "response", None)
            retry_after = _parse_retry_after(getattr(response, "headers", None))
            raise LLMRateLimitError(
                self._sanitize(f"Groq rate limit exceeded: {exc}"),
                provider="groq",
                agent_name=self.config.agent_name,
                retry_after=retry_after,
            ) from exc
        except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as exc:
            raise LLMTransientError(
                self._sanitize(f"Groq transient error: {exc}"),
                provider="groq",
                agent_name=self.config.agent_name,
                status_code=getattr(exc, "status_code", None),
            ) from exc
        except openai.APIStatusError as exc:
            status = getattr(exc, "status_code", 500) or 500
            msg = self._sanitize(f"Groq API status {status}: {exc}")
            if status in (401, 403):
                raise LLMAuthenticationError(
                    msg, provider="groq", agent_name=self.config.agent_name, status_code=status
                ) from exc
            if 400 <= status < 500 and status != 429:
                raise LLMBadRequestError(
                    msg, provider="groq", agent_name=self.config.agent_name, status_code=status
                ) from exc
            raise LLMTransientError(
                msg, provider="groq", agent_name=self.config.agent_name, status_code=status
            ) from exc

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()


class CloudflareWorkersAIClient(BaseLLMClient):
    """Cloudflare Workers AI via its OpenAI-compatible `/ai/v1/chat/completions` endpoint."""

    def __init__(
        self,
        config: AgentLLMConfig,
        concurrency_manager: Optional[ProviderConcurrencyManager] = None,
    ):
        super().__init__(config, concurrency_manager=concurrency_manager)
        base_url = config.base_url
        if not base_url and config.account_id:
            base_url = DEFAULT_CLOUDFLARE_BASE_URL_TEMPLATE.format(account_id=config.account_id)
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions" if base_url else ""
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(config.timeout_seconds))

    async def _call_provider(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.config.temperature,
        }

        try:
            response = await self._http_client.post(self._endpoint, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTransientError(
                self._sanitize(f"Cloudflare Workers AI timed out: {exc}"),
                provider="cloudflare",
                agent_name=self.config.agent_name,
            ) from exc
        except httpx.TransportError as exc:
            raise LLMTransientError(
                self._sanitize(f"Cloudflare Workers AI transport error: {exc}"),
                provider="cloudflare",
                agent_name=self.config.agent_name,
            ) from exc

        status = response.status_code
        if status >= 400:
            detail = self._extract_error_detail(response)
            msg = self._sanitize(f"Cloudflare Workers AI HTTP {status}: {detail}")
            if status in (401, 403):
                raise LLMAuthenticationError(
                    msg, provider="cloudflare", agent_name=self.config.agent_name, status_code=status
                )
            if status in (400, 404, 422):
                raise LLMBadRequestError(
                    msg, provider="cloudflare", agent_name=self.config.agent_name, status_code=status
                )
            if status == 429:
                raise LLMRateLimitError(
                    msg,
                    provider="cloudflare",
                    agent_name=self.config.agent_name,
                    retry_after=_parse_retry_after(response.headers),
                )
            raise LLMTransientError(
                msg, provider="cloudflare", agent_name=self.config.agent_name, status_code=status
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMTransientError(
                "Cloudflare Workers AI returned invalid JSON.",
                provider="cloudflare",
                agent_name=self.config.agent_name,
                status_code=status,
            ) from exc

        # Standard OpenAI-compatible response shape
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str):
                return content

        # Fallback for native Cloudflare response shape if ever returned
        result = data.get("result")
        if isinstance(result, dict):
            native_text = result.get("response")
            if isinstance(native_text, str):
                return native_text

        if data.get("success") is False:
            errors = data.get("errors") or []
            raise LLMBadRequestError(
                self._sanitize(f"Cloudflare Workers AI error: {errors}"),
                provider="cloudflare",
                agent_name=self.config.agent_name,
            )

        return ""

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            return response.text[:300]
        if isinstance(body, dict):
            if body.get("errors"):
                return str(body["errors"])
            if body.get("error"):
                return str(body["error"])
        return str(body)[:300]

    async def aclose(self) -> None:
        await self._http_client.aclose()


# ==============================================================================
# Centralized Factory
# ==============================================================================

class LLMFactory:
    """Factory that builds independent, provider-specific LLM clients from configs."""

    _REGISTRY = {
        "gemini": GeminiLLMClient,
        "groq": GroqLLMClient,
        "cloudflare": CloudflareWorkersAIClient,
    }

    @classmethod
    def create(cls, config: AgentLLMConfig) -> BaseLLMClient:
        provider = config.provider.lower().strip()
        client_cls = cls._REGISTRY.get(provider)
        if client_cls is None:
            raise LLMConfigurationError(
                f"Unsupported provider '{config.provider}' for agent '{config.agent_name}'.",
                provider=config.provider,
                agent_name=config.agent_name,
            )
        return client_cls(config)

    @classmethod
    def create_all(cls, configs: Dict[str, AgentLLMConfig]) -> Dict[str, BaseLLMClient]:
        return {agent_name: cls.create(cfg) for agent_name, cfg in configs.items()}

