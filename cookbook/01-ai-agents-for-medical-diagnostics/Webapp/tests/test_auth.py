"""Offline tests for registration, login, Google Sign-In, JWT auth, and user ownership."""

from __future__ import annotations

import json
import sys
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import jwt
import pytest
from fastapi.testclient import TestClient
from google.auth.exceptions import GoogleAuthError
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import auth as auth_mod  # noqa: E402
import config as cfg_mod  # noqa: E402
import main as main_mod  # noqa: E402
from database.models import AnalysisSession, ChatMessage, MedicalReport, User  # noqa: E402
from llm_factory import BaseLLMClient  # noqa: E402

SAMPLE_REPORT = (
    "Patient ID: AUTH-TEST-1\n"
    "BP: 124/78 mmHg, HR: 74 bpm.\n"
    "ECG: Normal sinus rhythm.\n"
    "Symptoms: Mild intermittent fatigue.\n"
)


class _AuthFakeLLMClient(BaseLLMClient):
    async def _call_provider(self, _prompt: str) -> str:
        if self.config.agent_name == "MultidisciplinaryTeam":
            if self.config.temperature == 0.0:
                return (
                    "## Supported Health Concerns\n"
                    "- Cardiovascular Findings (Cardiologist): BP 124/78 mmHg, HR 74 bpm.\n\n"
                    "## Specialist Disagreements\n- None.\n\n"
                    "## Missing Specialist Reports\n- None.\n\n"
                    "## Combined Suggested Next Steps\n- Routine clinical follow-up.\n\n"
                    "## Overall Summary\n- Preliminary summary only."
                )
            return "Documented BP is 124/78 mmHg and HR is 74 bpm."
        heading_map = {
            "Cardiologist": "Cardiovascular Findings",
            "Psychologist": "Psychological Findings",
            "Pulmonologist": "Pulmonary Findings",
            "Neurologist": "Neurological Findings",
        }
        return (
            f"## {heading_map[self.config.agent_name]}\n"
            "- Documented BP 124/78 mmHg, HR 74 bpm, normal sinus rhythm, mild fatigue.\n\n"
            "## Possible Interpretations\n- Non-specific preliminary finding.\n\n"
            "## Missing Information\n- Longitudinal labs not provided.\n\n"
            "## Suggested Next Steps\n- Routine physician follow-up."
        )


@pytest.fixture()
def auth_test_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg_mod, "load_environment", lambda: [])
    monkeypatch.setattr(main_mod, "load_environment", lambda: [])
    monkeypatch.setattr(auth_mod, "load_environment", lambda: [])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "unit-test-super-secret-jwt-key-123456")
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "45")
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "test-google-client-id.apps.googleusercontent.com")
    for k, v in {
        "GEMINI_CARDIOLOGIST_API_KEY": "gem-cardio-key",
        "GEMINI_AGGREGATOR_API_KEY": "gem-agg-key",
        "GROQ_PSYCHOLOGIST_API_KEY": "groq-psych-key",
        "GROQ_NEUROLOGIST_API_KEY": "groq-neuro-key",
        "CLOUDFLARE_ACCOUNT_ID": "cf-acc",
        "CLOUDFLARE_API_TOKEN": "cf-tok",
        "LLM_MAX_RETRIES": "1",
        "LLM_RETRY_BASE_DELAY": "0.01",
    }.items():
        monkeypatch.setenv(k, v)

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
    yield engine
    engine.dispose()


def test_register_and_login_with_argon2_jwt_and_safe_errors(
    auth_test_env,
    caplog: pytest.LogCaptureFixture,
):
    engine = auth_test_env
    client = TestClient(main_mod.app)

    # Validation errors
    assert client.post("/auth/register", json={"email": "bad-email", "password": "StrongPass123!"}).status_code == 400
    assert client.post("/auth/register", json={"email": "user@example.com", "password": "short"}).status_code == 400

    # Successful registration
    reg_resp = client.post(
        "/auth/register",
        json={"email": "  Alice@Example.com ", "password": "StrongPassword123!"},
    )
    assert reg_resp.status_code == 201
    reg_body = reg_resp.json()
    assert reg_body["email"] == "alice@example.com"
    assert reg_body["auth_provider"] == "local"
    assert "hashed_password" not in reg_body
    assert "password" not in reg_body

    with Session(engine) as db:
        stored_user = db.exec(select(User)).one()
        assert stored_user.email == "alice@example.com"
        assert stored_user.hashed_password is not None
        assert stored_user.hashed_password != "StrongPassword123!"
        assert stored_user.hashed_password.startswith("$argon2id$")
        assert auth_mod.verify_password("StrongPassword123!", stored_user.hashed_password)

    # Duplicate email rejection (case-insensitive)
    dup_resp = client.post(
        "/auth/register",
        json={"email": "alice@example.com", "password": "AnotherPassword123!"},
    )
    assert dup_resp.status_code == 409

    # Login wrong password and unknown email return identical 401 without user enumeration
    wrong_pw = client.post(
        "/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword999!"},
    )
    unknown_email = client.post(
        "/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword999!"},
    )
    assert wrong_pw.status_code == 401
    assert unknown_email.status_code == 401
    assert wrong_pw.json() == unknown_email.json() == {"error": "Invalid email or password."}

    # Successful login issues JWT with configured expiry
    login_resp = client.post(
        "/auth/login",
        json={"email": "ALICE@example.com", "password": "StrongPassword123!"},
    )
    assert login_resp.status_code == 200
    login_data = login_resp.json()
    assert login_data["token_type"] == "bearer"
    assert login_data["expires_in"] == 45 * 60
    assert login_data["user"] == {
        "id": reg_body["id"],
        "email": "alice@example.com",
        "auth_provider": "local",
    }

    payload = auth_mod.decode_access_token(login_data["access_token"])
    assert payload["sub"] == reg_body["id"]
    assert payload["exp"] - payload["iat"] == 45 * 60

    # Passwords and tokens must never appear in logs
    assert "StrongPassword123!" not in caplog.text
    assert login_data["access_token"] not in caplog.text


def test_expired_and_invalid_jwt_rejected(auth_test_env):
    engine = auth_test_env
    client = TestClient(main_mod.app)

    client.post(
        "/auth/register",
        json={"email": "exp@example.com", "password": "ValidPassword123!"},
    )
    with Session(engine) as db:
        user = db.exec(select(User)).one()

    expired_payload = {
        "sub": str(user.id),
        "auth_provider": "local",
        "type": "access",
        "iat": int((datetime.now(timezone.utc) - timedelta(hours=2)).timestamp()),
        "exp": int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()),
    }
    expired_token = jwt.encode(
        expired_payload,
        "unit-test-super-secret-jwt-key-123456",
        algorithm="HS256",
    )

    assert client.get(f"/download_log/{uuid.uuid4()}").status_code == 401
    assert (
        client.get(
            f"/download_log/{uuid.uuid4()}",
            headers={"Authorization": f"Bearer {expired_token}"},
        ).status_code
        == 401
    )
    assert (
        client.get(
            f"/download_log/{uuid.uuid4()}",
            headers={"Authorization": "Bearer invalid.jwt.token"},
        ).status_code
        == 401
    )


def test_google_sign_in_verification_and_no_email_merge(
    auth_test_env,
    monkeypatch: pytest.MonkeyPatch,
):
    engine = auth_test_env
    client = TestClient(main_mod.app)
    expected_aud = "test-google-client-id.apps.googleusercontent.com"

    # Pre-register local password user with same email
    local_reg = client.post(
        "/auth/register",
        json={"email": "shared@example.com", "password": "LocalPassword123!"},
    )
    assert local_reg.status_code == 201
    local_id = local_reg.json()["id"]

    # Mock Google's official verify_oauth2_token
    token_payloads: Dict[str, dict] = {
        "valid-google-token": {
            "sub": "google-subject-001",
            "email": "Shared@Example.com",
            "email_verified": True,
            "aud": expected_aud,
            "iss": "https://accounts.google.com",
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
            "name": "Shared User",
        },
        "expired-google-token": {
            "sub": "google-subject-001",
            "email": "shared@example.com",
            "email_verified": True,
            "aud": expected_aud,
            "iss": "https://accounts.google.com",
            "exp": int((datetime.now(timezone.utc) - timedelta(minutes=1)).timestamp()),
        },
        "wrong-aud-token": {
            "sub": "google-subject-001",
            "email": "shared@example.com",
            "email_verified": True,
            "aud": "other-client.apps.googleusercontent.com",
            "iss": "https://accounts.google.com",
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=15)).timestamp()),
        },
    }

    def fake_verify_oauth2_token(raw_token, _request, audience=None):
        if raw_token == "bad-signature-token":
            raise GoogleAuthError("Bad signature")
        if raw_token not in token_payloads:
            raise ValueError("Invalid token")
        payload = token_payloads[raw_token]
        if audience is not None and payload["aud"] != audience:
            raise ValueError("Token has wrong audience")
        return payload

    monkeypatch.setattr(
        auth_mod.google_id_token,
        "verify_oauth2_token",
        fake_verify_oauth2_token,
    )

    # Reject invalid, expired, and wrong-audience Google tokens
    assert client.post("/auth/google", json={"id_token": "bad-signature-token"}).status_code == 401
    assert client.post("/auth/google", json={"id_token": "expired-google-token"}).status_code == 401
    assert client.post("/auth/google", json={"id_token": "wrong-aud-token"}).status_code == 401

    # Valid new Google identity creates separate Google user (NEVER merges with local user)
    g1 = client.post("/auth/google", json={"id_token": "valid-google-token"})
    assert g1.status_code == 200
    g1_body = g1.json()
    assert g1_body["token_type"] == "bearer"
    assert g1_body["user"]["auth_provider"] == "google"
    assert g1_body["user"]["email"] == "shared@example.com"
    assert g1_body["user"]["id"] != local_id

    # Re-signing in with existing Google identity returns the same Google user UUID
    g2 = client.post("/auth/google", json={"id_token": "valid-google-token"})
    assert g2.status_code == 200
    assert g2.json()["user"]["id"] == g1_body["user"]["id"]

    with Session(engine) as db:
        users = list(db.exec(select(User).order_by(User.auth_provider)).all())
        assert len(users) == 2
        google_user = [u for u in users if u.auth_provider == "google"][0]
        local_user = [u for u in users if u.auth_provider == "local"][0]
        assert google_user.hashed_password is None
        assert google_user.google_sub == "google-subject-001"
        assert local_user.google_sub is None
        assert local_user.hashed_password is not None


def test_user_ownership_isolation_across_analyze_chat_and_download_log(
    auth_test_env,
    monkeypatch: pytest.MonkeyPatch,
):
    engine = auth_test_env
    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(lambda cfg: _AuthFakeLLMClient(cfg)),
    )

    client = TestClient(main_mod.app)

    # Register and log in User A (local) and User B (local)
    client.post("/auth/register", json={"email": "usera@example.com", "password": "PasswordA123!"})
    client.post("/auth/register", json={"email": "userb@example.com", "password": "PasswordB123!"})

    login_a = client.post("/auth/login", json={"email": "usera@example.com", "password": "PasswordA123!"}).json()
    login_b = client.post("/auth/login", json={"email": "userb@example.com", "password": "PasswordB123!"}).json()
    user_a_id = uuid.UUID(login_a["user"]["id"])
    headers_a = {"Authorization": f"Bearer {login_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {login_b['access_token']}"}

    # Unauthenticated /analyze, /chat, /download_log rejected with 401
    assert (
        client.post(
            "/analyze",
            files={"file": ("r.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
        ).status_code
        == 401
    )
    assert client.post("/chat", data={"session_id": str(uuid.uuid4()), "message": "Hi"}).status_code == 401
    assert client.get(f"/download_log/{uuid.uuid4()}").status_code == 401

    # User A runs /analyze -> persisted under User A (not system user)
    analyze_resp = client.post(
        "/analyze",
        headers=headers_a,
        files={"file": ("usera_report.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert analyze_resp.status_code == 200
    events = [json.loads(line) for line in analyze_resp.text.splitlines() if line.strip()]
    session_a_id = events[-1]["session_id"]

    # Spoofing user_id in form payload on /chat does NOT override authenticated user A
    chat_a = client.post(
        "/chat",
        headers=headers_a,
        data={
            "session_id": session_a_id,
            "message": "What is my BP?",
            "user_id": login_b["user"]["id"],
        },
    )
    assert chat_a.status_code == 200
    assert "124/78" in chat_a.json()["reply"]

    # User A can download own trace log
    dl_a = client.get(f"/download_log/{session_a_id}", headers=headers_a)
    assert dl_a.status_code == 200
    assert "AUTH-TEST-1" in dl_a.text

    # User B CANNOT access User A's analysis, chat, or trace log
    assert client.get(f"/download_log/{session_a_id}", headers=headers_b).status_code == 404
    assert (
        client.post(
            "/chat",
            headers=headers_b,
            data={"session_id": session_a_id, "message": "Steal summary"},
        ).status_code
        == 404
    )

    with Session(engine) as db:
        users = list(db.exec(select(User)).all())
        assert all(u.auth_provider != "system" for u in users)

        report = db.exec(select(MedicalReport)).one()
        sess = db.exec(select(AnalysisSession)).one()
        chats: List[ChatMessage] = list(db.exec(select(ChatMessage)).all())
        assert report.user_id == user_a_id
        assert sess.user_id == user_a_id
        assert len(chats) == 2
        assert all(msg.user_id == user_a_id for msg in chats)
