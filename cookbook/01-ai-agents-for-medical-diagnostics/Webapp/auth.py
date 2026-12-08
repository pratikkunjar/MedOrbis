"""Authentication, password hashing, JWT, and Google Sign-In utilities."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.exceptions import GoogleAuthError
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
from jwt import InvalidTokenError
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

from config import AuthConfig, load_auth_config, load_environment, sanitize_error_message
from database.models import User
from database.repositories import get_user_by_id
from database.session import session_scope

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_GOOGLE_ISSUERS = ("accounts.google.com", "https://accounts.google.com")
_ALLOWED_AUTH_PROVIDERS = ("local", "google")

_PASSWORD_HASHER = PasswordHash((Argon2Hasher(),))
_BEARER_SCHEME = HTTPBearer(auto_error=False)

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


class AuthConfigurationError(RuntimeError):
    """Raised when required authentication or OAuth settings are missing."""


class InvalidCredentialsError(Exception):
    """Raised when email/password login or token verification fails."""


@dataclass(frozen=True)
class AuthenticatedUser:
    """Immutable authenticated user identity attached to protected requests."""

    id: uuid.UUID
    email: str
    auth_provider: str
    is_active: bool = True


@dataclass(frozen=True)
class GoogleIdentity:
    """Verified Google OAuth subject and email extracted from a Google ID token."""

    sub: str
    email: str
    full_name: Optional[str] = None


def normalize_and_validate_email(email: str) -> str:
    """Normalize and validate an email address."""
    cleaned = (email or "").strip().lower()
    if not cleaned or len(cleaned) > 320 or not _EMAIL_RE.match(cleaned):
        raise ValueError("Please provide a valid email address.")
    return cleaned


def validate_password(password: str) -> str:
    """Validate password length and format constraints without modifying characters."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password is required.")
    if "\x00" in password:
        raise ValueError("Password contains invalid characters.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at most {MAX_PASSWORD_LENGTH} characters long."
        )
    return password


def hash_password(password: str) -> str:
    """Hash a validated plaintext password using Argon2id."""
    validate_password(password)
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, hashed_password: Optional[str]) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    if not plain_password or not hashed_password or "\x00" in plain_password:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(plain_password, hashed_password))
    except Exception:
        return False


def create_access_token(
    user: User | AuthenticatedUser,
    *,
    auth_config: Optional[AuthConfig] = None,
) -> tuple[str, int]:
    """Sign a short-lived JWT access token for an authenticated user."""
    load_environment()
    cfg = auth_config or load_auth_config()
    if not cfg.is_configured():
        raise AuthConfigurationError("JWT_SECRET_KEY is not configured.")

    now = datetime.now(timezone.utc)
    expires_delta = timedelta(minutes=cfg.access_token_expire_minutes)
    exp = now + expires_delta
    payload = {
        "sub": str(user.id),
        "auth_provider": user.auth_provider,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)
    return token, int(expires_delta.total_seconds())


def decode_access_token(
    token: str,
    *,
    auth_config: Optional[AuthConfig] = None,
) -> Dict[str, Any]:
    """Decode and validate an application JWT access token."""
    load_environment()
    cfg = auth_config or load_auth_config()
    if not cfg.is_configured():
        raise AuthConfigurationError("JWT_SECRET_KEY is not configured.")

    if not token or not token.strip():
        raise InvalidCredentialsError("Missing access token.")

    try:
        payload = jwt.decode(
            token.strip(),
            cfg.jwt_secret_key,
            algorithms=[cfg.jwt_algorithm],
            options={"require": ["sub", "exp", "iat"]},
        )
    except InvalidTokenError as exc:
        raise InvalidCredentialsError("Invalid or expired access token.") from exc

    if payload.get("type") != "access":
        raise InvalidCredentialsError("Invalid token type.")

    try:
        uuid.UUID(str(payload["sub"]))
    except ValueError as exc:
        raise InvalidCredentialsError("Invalid token subject.") from exc

    return payload


def verify_google_id_token(
    raw_id_token: str,
    *,
    auth_config: Optional[AuthConfig] = None,
) -> GoogleIdentity:
    """Verify a Google Sign-In ID token using Google's official verification library."""
    load_environment()
    cfg = auth_config or load_auth_config()
    if not cfg.is_google_oauth_configured() or not cfg.google_client_id:
        raise AuthConfigurationError("GOOGLE_CLIENT_ID is not configured.")

    cleaned_token = (raw_id_token or "").strip()
    if not cleaned_token:
        raise InvalidCredentialsError("Google ID token is required.")

    try:
        idinfo = google_id_token.verify_oauth2_token(
            cleaned_token,
            google_requests.Request(),
            audience=cfg.google_client_id,
        )
    except (ValueError, GoogleAuthError) as exc:
        raise InvalidCredentialsError("Invalid or expired Google ID token.") from exc

    if not isinstance(idinfo, dict):
        raise InvalidCredentialsError("Invalid Google token payload.")

    if idinfo.get("iss") not in _GOOGLE_ISSUERS:
        raise InvalidCredentialsError("Invalid Google token issuer.")

    if idinfo.get("aud") != cfg.google_client_id:
        raise InvalidCredentialsError("Invalid Google token audience.")

    exp = idinfo.get("exp")
    if exp is not None:
        try:
            if float(exp) <= datetime.now(timezone.utc).timestamp():
                raise InvalidCredentialsError("Google ID token has expired.")
        except (TypeError, ValueError) as exc:
            raise InvalidCredentialsError("Invalid Google token expiration.") from exc

    sub = str(idinfo.get("sub") or "").strip()
    if not sub or len(sub) > 255:
        raise InvalidCredentialsError("Google token is missing a valid subject.")

    if idinfo.get("email_verified") is not True:
        raise InvalidCredentialsError("Google account email is not verified.")

    try:
        email = normalize_and_validate_email(str(idinfo.get("email") or ""))
    except ValueError as exc:
        raise InvalidCredentialsError("Google token is missing a valid email.") from exc

    raw_name = idinfo.get("name")
    full_name = str(raw_name).strip()[:255] if isinstance(raw_name, str) and raw_name.strip() else None
    return GoogleIdentity(sub=sub, email=email, full_name=full_name)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
) -> AuthenticatedUser:
    """FastAPI dependency resolving the authenticated user from a Bearer JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(credentials.credentials)
    except AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    user_id = payload["sub"]
    try:
        with session_scope() as db_session:
            user = get_user_by_id(db_session, user_id)
            if (
                user is None
                or not user.is_active
                or user.auth_provider not in _ALLOWED_AUTH_PROVIDERS
            ):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or inactive user account.",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return AuthenticatedUser(
                id=user.id,
                email=user.email,
                auth_provider=user.auth_provider,
                is_active=user.is_active,
            )
    except HTTPException:
        raise
    except Exception as exc:
        safe_msg = sanitize_error_message(str(exc).split("[SQL:", 1)[0].split("[parameters:", 1)[0].strip())
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Authentication service unavailable: {safe_msg or type(exc).__name__}",
        ) from exc
