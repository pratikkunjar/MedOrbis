"""Offline integration tests for POST /analyze database persistence."""

from __future__ import annotations

import json
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import auth as auth_mod  # noqa: E402
import config as cfg_mod  # noqa: E402
import main as main_mod  # noqa: E402
from database.models import (  # noqa: E402
    AnalysisSession,
    MedicalReport,
    SpecialistReport,
    User,
    ValidationResult,
)
from database.repositories import create_local_user  # noqa: E402
from llm_factory import BaseLLMClient, LLMTransientError  # noqa: E402

SAMPLE_REPORT = (
    "Patient ID: TEST-901\n"
    "BP: 132/84 mmHg, HR: 82 bpm.\n"
    "ECG: Occasional PACs.\n"
    "Spirometry: Mildly reduced PEF.\n"
    "Symptoms: Poor sleep and tension headaches.\n"
)


class _FakeClient(BaseLLMClient):
    def __init__(self, cfg, response_text: str = "", fail_exc: Exception | None = None, on_call=None):
        super().__init__(cfg)
        self._response_text = response_text
        self._fail_exc = fail_exc
        self._on_call = on_call

    async def _call_provider(self, _prompt: str) -> str:
        if self._on_call is not None:
            self._on_call(self.config.agent_name)
        if self._fail_exc is not None:
            raise self._fail_exc
        return self._response_text


def _parse_ndjson(raw_text: str) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in raw_text.splitlines() if line.strip()]


@pytest.fixture()
def sqlite_scope(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg_mod, "load_environment", lambda: [])
    monkeypatch.setattr(main_mod, "load_environment", lambda: [])
    monkeypatch.setattr(auth_mod, "load_environment", lambda: [])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "test-analyze-jwt-secret-key-32bytes-min")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")
    for k, v in {
        "GEMINI_CARDIOLOGIST_API_KEY": "gem-cardio-test-1",
        "GEMINI_AGGREGATOR_API_KEY": "gem-agg-test-2",
        "GROQ_PSYCHOLOGIST_API_KEY": "groq-psych-test-3",
        "GROQ_NEUROLOGIST_API_KEY": "groq-neuro-test-4",
        "CLOUDFLARE_ACCOUNT_ID": "cf-acc-test-5",
        "CLOUDFLARE_API_TOKEN": "cf-tok-test-6",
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

    lifecycle_events: List[str] = []

    @contextmanager
    def _test_session_scope():
        lifecycle_events.append("enter")
        session = Session(engine)
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
            lifecycle_events.append("exit")

    with Session(engine) as db_session:
        owner = create_local_user(
            db_session,
            email="analyze-owner@example.com",
            hashed_password=auth_mod.hash_password("AnalyzePass123!"),
        )
        owner_id = owner.id
        token, _ = auth_mod.create_access_token(owner)
    auth_headers = {"Authorization": f"Bearer {token}"}

    monkeypatch.setattr(main_mod, "session_scope", _test_session_scope)
    monkeypatch.setattr(auth_mod, "session_scope", _test_session_scope)
    yield engine, lifecycle_events, owner_id, auth_headers
    engine.dispose()


def _valid_specialist_text(role: str) -> str:
    heading_map = {
        "Cardiologist": "Cardiovascular Findings",
        "Psychologist": "Psychological Findings",
        "Pulmonologist": "Pulmonary Findings",
        "Neurologist": "Neurological Findings",
    }
    return (
        f"## {heading_map[role]}\n"
        "- Documented BP 132/84 mmHg, HR 82 bpm, PACs, PEF reduction, poor sleep, and tension headaches.\n\n"
        "## Possible Interpretations\n"
        "- Findings may relate to stress-linked autonomic symptoms; remains unconfirmed.\n\n"
        "## Missing Information\n"
        "- Prior baseline ECG and medication history are not provided.\n\n"
        "## Suggested Next Steps\n"
        "- Recommend clinical review with primary physician."
    )


def _valid_consensus_text(missing_line: str = "- None; all 4 specialist reports completed.") -> str:
    return (
        "## Supported Health Concerns\n"
        "- Cardiovascular Findings (Cardiologist): Occasional PACs with BP 132/84 mmHg.\n"
        "- Psychological Findings (Psychologist): Poor sleep.\n"
        "- Pulmonary Findings (Pulmonologist): Mildly reduced PEF.\n"
        "- Neurological Findings (Neurologist): Tension headaches.\n\n"
        "## Specialist Disagreements\n"
        "- None identified across available specialist reports.\n\n"
        "## Missing Specialist Reports\n"
        f"{missing_line}\n\n"
        "## Combined Suggested Next Steps\n"
        "- Coordinate clinical follow-up for ECG, spirometry, and sleep evaluation.\n\n"
        "## Overall Summary\n"
        "- Findings remain preliminary pending physician review."
    )


def test_completed_analysis_persists_short_lived_sessions(
    sqlite_scope,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, lifecycle, owner_id, auth_headers = sqlite_scope

    def on_call(agent_name: str) -> None:
        # At LLM execution time, the initial DB sessions must already be closed.
        lifecycle.append(f"llm:{agent_name}")

    def fake_create(cfg):
        if cfg.agent_name == "MultidisciplinaryTeam":
            return _FakeClient(cfg, response_text=_valid_consensus_text(), on_call=on_call)
        return _FakeClient(cfg, response_text=_valid_specialist_text(cfg.agent_name), on_call=on_call)

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("patient_report.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    session_id = events[0]["session_id"]
    assert events[0]["type"] == "session_started"
    assert events[-1]["type"] == "consensus"

    # Three short-lived sessions: auth check + initial record before LLMs, completion after LLMs.
    assert lifecycle[:4] == ["enter", "exit", "enter", "exit"]
    assert lifecycle[-2:] == ["enter", "exit"]
    assert lifecycle.count("enter") == 3
    assert lifecycle.count("exit") == 3

    with Session(engine) as db:
        users = list(db.exec(select(User)).all())
        assert len(users) == 1
        assert users[0].id == owner_id
        assert users[0].auth_provider == "local"

        report = db.exec(select(MedicalReport)).one()
        assert report.user_id == owner_id
        assert report.filename == "patient_report.txt"
        assert report.content_type == "text/plain"
        assert report.extracted_text == SAMPLE_REPORT.strip()

        sess = db.exec(select(AnalysisSession).where(AnalysisSession.id == uuid.UUID(session_id))).one()
        assert sess.user_id == owner_id
        assert sess.status == "completed"
        assert sess.consensus_text == _valid_consensus_text()
        assert "--- Cardiologist (" in (sess.traces_text or "")
        assert "[Cardiologist]" in (sess.compact_chat_context or "")
        assert "MultidisciplinaryTeam=" in (sess.provider_summary or "")
        assert sess.completed_agents_json == ["Cardiologist", "Psychologist", "Pulmonologist", "Neurologist"]
        assert sess.failed_agents_json == {}

        specs = list(db.exec(select(SpecialistReport)).all())
        assert len(specs) == 4
        assert all(s.status == "success" and s.elapsed_ms is not None for s in specs)

        vals = list(db.exec(select(ValidationResult)).all())
        assert sum(1 for v in vals if v.layer == "layer1_specialist") == 4
        assert sum(1 for v in vals if v.layer == "layer2_final") == 1


def test_partial_specialist_failure_persists_completed_with_partial_failures(
    sqlite_scope,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, _, _, auth_headers = sqlite_scope

    def fake_create(cfg):
        if cfg.agent_name == "Pulmonologist":
            return _FakeClient(
                cfg,
                fail_exc=LLMTransientError(
                    "Cloudflare timeout",
                    provider=cfg.provider,
                    agent_name=cfg.agent_name,
                ),
            )
        if cfg.agent_name == "MultidisciplinaryTeam":
            return _FakeClient(
                cfg,
                response_text=_valid_consensus_text("- Pulmonologist unavailable due to timeout."),
            )
        return _FakeClient(cfg, response_text=_valid_specialist_text(cfg.agent_name))

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("partial.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    session_id = events[0]["session_id"]
    assert any(ev["type"] == "agent_failed" and ev["role"] == "Pulmonologist" for ev in events)
    assert events[-1]["type"] == "consensus"

    with Session(engine) as db:
        sess = db.exec(select(AnalysisSession).where(AnalysisSession.id == uuid.UUID(session_id))).one()
        assert sess.status == "completed_with_partial_failures"
        assert "Pulmonologist" in sess.failed_agents_json
        assert len(sess.completed_agents_json) == 3

        pulmo = db.exec(
            select(SpecialistReport).where(SpecialistReport.role == "Pulmonologist")
        ).one()
        assert pulmo.status == "failed"
        assert pulmo.report_text is None
        assert "Cloudflare timeout" in (pulmo.error_message or "")

        vals = list(db.exec(select(ValidationResult)).all())
        assert sum(1 for v in vals if v.layer == "layer1_specialist") == 3
        assert sum(1 for v in vals if v.layer == "layer2_final") == 1


def test_total_specialist_failure_persists_failed_session_as_not_completed(
    sqlite_scope,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, _, _, auth_headers = sqlite_scope
    aggregator_executed = False

    def on_call(agent_name: str) -> None:
        nonlocal aggregator_executed
        if agent_name == "MultidisciplinaryTeam":
            aggregator_executed = True

    def fake_create(cfg):
        return _FakeClient(
            cfg,
            fail_exc=LLMTransientError(
                f"{cfg.agent_name} upstream 503",
                provider=cfg.provider,
                agent_name=cfg.agent_name,
            ),
            on_call=on_call,
        )

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("fail_all.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    session_id = events[0]["session_id"]
    assert events[-1]["type"] == "error"
    assert not any(ev["type"] == "aggregator_started" for ev in events)
    assert aggregator_executed is False
    assert client.get(f"/download_log/{session_id}", headers=auth_headers).status_code == 404
    assert client.post("/chat", headers=auth_headers, data={"session_id": session_id, "message": "Hi"}).status_code == 404

    with Session(engine) as db:
        sess = db.exec(select(AnalysisSession).where(AnalysisSession.id == uuid.UUID(session_id))).one()
        assert sess.status == "failed"
        assert "All specialist agents failed" in (sess.error_message or "")
        assert sess.completed_agents_json == []
        assert len(sess.failed_agents_json) == 4
        specs = list(db.exec(select(SpecialistReport)).all())
        assert len(specs) == 4
        assert all(s.status == "failed" and s.report_text is None for s in specs)


def test_aggregator_failure_persists_partial_specialists_and_layer1_validations(
    sqlite_scope,
    monkeypatch: pytest.MonkeyPatch,
):
    engine, _, _, auth_headers = sqlite_scope

    def fake_create(cfg):
        if cfg.agent_name == "MultidisciplinaryTeam":
            return _FakeClient(
                cfg,
                fail_exc=LLMTransientError(
                    "Aggregator Gemini 503",
                    provider=cfg.provider,
                    agent_name=cfg.agent_name,
                ),
            )
        if cfg.agent_name == "Neurologist":
            return _FakeClient(
                cfg,
                fail_exc=LLMTransientError(
                    "Neurologist Groq timeout",
                    provider=cfg.provider,
                    agent_name=cfg.agent_name,
                ),
            )
        return _FakeClient(cfg, response_text=_valid_specialist_text(cfg.agent_name))

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("agg_fail.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    session_id = events[0]["session_id"]
    assert events[-1]["type"] == "error"
    assert "aggregation failed" in events[-1]["error"].lower()
    assert client.get(f"/download_log/{session_id}", headers=auth_headers).status_code == 404
    assert client.post("/chat", headers=auth_headers, data={"session_id": session_id, "message": "Hi"}).status_code == 404

    with Session(engine) as db:
        sess = db.exec(select(AnalysisSession).where(AnalysisSession.id == uuid.UUID(session_id))).one()
        assert sess.status == "failed"
        assert "Aggregator Gemini 503" in (sess.error_message or "")
        assert set(sess.completed_agents_json) == {"Cardiologist", "Psychologist", "Pulmonologist"}
        assert "Neurologist" in sess.failed_agents_json

        specs = list(db.exec(select(SpecialistReport)).all())
        assert len(specs) == 4
        vals = list(db.exec(select(ValidationResult)).all())
        assert sum(1 for v in vals if v.layer == "layer1_specialist") == 3
        assert sum(1 for v in vals if v.layer == "layer2_final") == 0


def test_database_persistence_failure_does_not_corrupt_stream_or_leak_secrets(
    sqlite_scope,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    _, _, _, auth_headers = sqlite_scope
    db_secret = "NeonSuperSecret42"
    monkeypatch.setenv("DATABASE_URL", f"postgres://neon:{db_secret}@ep-demo.neon.tech/neondb")

    @contextmanager
    def _broken_scope():
        raise RuntimeError(
            f"psycopg failed for postgres://neon:{db_secret}@ep-demo.neon.tech/neondb "
            f"[parameters: {{'extracted_text': {SAMPLE_REPORT.strip()!r}}}]"
        )
        yield  # pragma: no cover

    monkeypatch.setattr(main_mod, "session_scope", _broken_scope)

    def fake_create(cfg):
        if cfg.agent_name == "MultidisciplinaryTeam":
            return _FakeClient(cfg, response_text=_valid_consensus_text())
        return _FakeClient(cfg, response_text=_valid_specialist_text(cfg.agent_name))

    monkeypatch.setattr(main_mod.LLMFactory, "create", staticmethod(fake_create))

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=auth_headers,
        files={"file": ("db_fail.txt", SAMPLE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = _parse_ndjson(resp.text)
    session_id = events[0]["session_id"]
    assert events[0]["type"] == "session_started"
    assert events[-1]["type"] == "consensus"

    assert db_secret not in caplog.text
    assert "TEST-901" not in caplog.text
    assert "Database completion persistence failed" in caplog.text
