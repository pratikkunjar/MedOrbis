"""Unit tests for the two-layer deterministic Python validation module."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

WEBAPP_DIR = Path(__file__).resolve().parents[1]
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import validation as val

SOURCE_REPORT = """Medical Case Report
Patient ID: SYNTH-1001
Age: 62
Gender: Male
Date of Report: 2025-01-03

Chief Complaint:
Patient reports intermittent palpitations, high blood pressure readings,
shortness of breath on exertion, restless sleep, and tension headaches.

Recent Results:
BP: 135/82 mmHg, HR: 80 bpm.
ECG: Sinus rhythm with occasional premature atrial contractions (PACs).
Mini-Mental State Exam (MMSE): Score 19/30.
Medications: Simvastatin 20 mg daily.
"""


def _valid_cardio_report() -> str:
    return """1. Cardiovascular Findings
Documented intermittent palpitations, BP 135/82 mmHg, HR 80 bpm, and ECG showing sinus rhythm with occasional premature atrial contractions (PACs).

2. Possible Interpretations
These findings may suggest a benign atrial ectopy or arrhythmia associated with palpitations, though this is not a confirmed diagnosis.

3. Missing Information
Echocardiogram, Holter monitor duration, and cardiac troponin results are not provided.

4. Suggested Next Steps
Consider follow-up 24-hour Holter monitoring based on the documented palpitations and PACs.
"""


def test_layer1_pass_valid_specialist_report():
    res = val.validate_specialist_report("Cardiologist", _valid_cardio_report(), SOURCE_REPORT)
    assert res.status == "pass"
    assert res.warning_count == 0
    assert res.issues == ()
    assert "required_headings" in res.checked_fields
    assert "do not guarantee medical accuracy" in res.limitation_note.lower()


def test_layer1_synonym_and_paraphrase_evidence_heuristic_passes():
    # Uses synonyms ("dyspnea", "breathlessness", "pulmonary") for source "shortness of breath"
    pulmo_report = """1. Pulmonary Findings
Patient reports dyspnea and breathlessness on exertion.

2. Possible Interpretations
Exertional breathlessness may be associated with respiratory or cardiac factors and cannot be determined from symptoms alone.

3. Missing Information
Spirometry, oxygen saturation, and chest imaging are not provided.

4. Suggested Next Steps
No specific pulmonary imaging is justified until baseline clinical review is completed.
"""
    res = val.validate_specialist_report("Pulmonologist", pulmo_report, SOURCE_REPORT)
    assert res.status == "pass"
    assert res.warning_count == 0


def test_layer1_explicit_word_limit_and_tolerance():
    base_header = (
        "1. Cardiovascular Findings\nPalpitations and BP 135/82 mmHg.\n"
        "2. Possible Interpretations\nMay suggest arrhythmia.\n"
        "3. Missing Information\nEchocardiogram not provided.\n"
        "4. Suggested Next Steps\nConsider clinical follow-up.\n"
    )
    base_words = len(base_header.split())

    # Exactly at 250 words -> pass
    exact_250 = base_header + ("palpitations " * (250 - base_words))
    res_250 = val.validate_specialist_report("Cardiologist", exact_250, SOURCE_REPORT)
    assert res_250.word_count == 250
    assert res_250.status == "pass"

    # 275 words (> 250 configured limit, <= 400 fail limit) -> warn (NO silent pass!)
    at_275 = base_header + ("palpitations " * (275 - base_words))
    res_275 = val.validate_specialist_report("Cardiologist", at_275, SOURCE_REPORT)
    assert res_275.word_count == 275
    assert res_275.status == "warn"
    assert any(i.code == "word_limit_exceeded" for i in res_275.issues)

    # > 400 words -> fail
    over_400 = base_header + ("palpitations " * (410 - base_words))
    res_410 = val.validate_specialist_report("Cardiologist", over_400, SOURCE_REPORT)
    assert res_410.status == "fail"
    assert any(i.code == "word_limit_exceeded_severe" for i in res_410.issues)


def test_layer1_context_aware_insufficient_info_vs_placeholder_empty():
    insufficient_report = """1. Pulmonary Findings
No relevant respiratory findings documented; the available report contains insufficient pulmonary evidence for further interpretation.

2. Possible Interpretations
Cannot be determined from the available report.

3. Missing Information
Spirometry and oxygen saturation are not provided.

4. Suggested Next Steps
None specifically justified by the documented findings.
"""
    res_ok = val.validate_specialist_report("Pulmonologist", insufficient_report, "Patient has mild ankle sprain.")
    assert res_ok.status == "pass"
    assert res_ok.has_substantive_findings is False

    placeholder_report = """1. Pulmonary Findings
N/A

2. Possible Interpretations
...

3. Missing Information
N/A

4. Suggested Next Steps
N/A
"""
    res_bad = val.validate_specialist_report("Pulmonologist", placeholder_report, SOURCE_REPORT)
    assert res_bad.status == "fail"
    assert any(i.code == "empty_section_body" for i in res_bad.issues)


def test_layer1_numeric_validation_distinguishes_ratios_dates_and_dosages():
    # Ratios (135, 82, 19), dates (2025-01-03), list numbers (1..4), and 24-hour duration should not fail
    valid_report = """1. Cardiovascular Findings
On 2025-01-03, systolic BP was 135 mmHg and diastolic was 82 mmHg with HR 80 bpm; Simvastatin 20 mg is documented.

2. Possible Interpretations
Possible atrial ectopy.

3. Missing Information
Echo not provided.

4. Suggested Next Steps
Consider 24-hour Holter review.
"""
    res_ok = val.validate_specialist_report("Cardiologist", valid_report, SOURCE_REPORT)
    assert res_ok.status == "pass"

    # Unmatched non-dosage clinical value (92 bpm) -> warn (not fail)
    warn_report = valid_report.replace("HR 80 bpm", "HR 92 bpm")
    res_warn = val.validate_specialist_report("Cardiologist", warn_report, SOURCE_REPORT)
    assert res_warn.status == "warn"
    assert any(i.code == "unmatched_clinical_measurement" for i in res_warn.issues)

    # Unsupported dosage (50 mg) -> fail
    fail_report = valid_report + "\nRecommend Metoprolol 50 mg."
    res_fail = val.validate_specialist_report("Cardiologist", fail_report, SOURCE_REPORT)
    assert res_fail.status == "fail"
    assert any(i.code == "unsupported_dosage_value" for i in res_fail.issues)


def test_layer1_context_aware_strong_language_negation():
    cautious_report = """1. Neurological Findings
Documented tension headaches and MMSE score 19/30.

2. Possible Interpretations
This is not a confirmed diagnosis of dementia, and migraine cannot be confirmed or completely ruled out from this summary alone.

3. Missing Information
Brain MRI and symptom onset duration are not provided.

4. Suggested Next Steps
Clinical neurological follow-up may be considered.
"""
    res_ok = val.validate_specialist_report("Neurologist", cautious_report, SOURCE_REPORT)
    assert res_ok.status == "pass"

    overconfident_report = cautious_report.replace(
        "This is not a confirmed diagnosis of dementia, and migraine cannot be confirmed or completely ruled out from this summary alone.",
        "This is a confirmed diagnosis of Alzheimer dementia and definitely caused by vascular disease.",
    )
    res_warn = val.validate_specialist_report("Neurologist", overconfident_report, SOURCE_REPORT)
    assert res_warn.status in ("warn", "fail")
    assert any(i.code in ("confirmed_diagnosis", "causal_overstatement") for i in res_warn.issues)


def test_attach_quality_warnings_preserves_original_report():
    bad_report = "Short invalid output."
    res = val.validate_specialist_report("Cardiologist", bad_report, SOURCE_REPORT)
    assert res.status == "fail"

    annotated = val.attach_quality_warnings(bad_report, res)
    assert bad_report == "Short invalid output."
    assert annotated.startswith(bad_report)
    assert "[BACKEND QUALITY NOTICE - Status: FAIL" in annotated


def test_layer2_final_validation_pass_without_forced_uncertainty_words():
    # Adequately supported consensus without explicit uncertainty boilerplate should pass
    cardio = _valid_cardio_report()
    psych = """1. Psychological Findings
Restless sleep is documented.
2. Possible Interpretations
Sleep disturbance may reflect stress or primary insomnia.
3. Missing Information
Duration not provided.
4. Suggested Next Steps
Discuss sleep hygiene."""
    originals = {"Cardiologist": cardio, "Psychologist": psych}
    val_map = {
        role: val.validate_specialist_report(role, txt, SOURCE_REPORT)
        for role, txt in originals.items()
    }
    # Mark Pulmonologist as insufficient-evidence-only -> omitted name should NOT warn!
    pulmo_insufficient = """1. Pulmonary Findings
No relevant respiratory findings documented; insufficient pulmonary evidence.
2. Possible Interpretations
Cannot be determined.
3. Missing Information
Spirometry not provided.
4. Suggested Next Steps
None specifically justified."""
    originals["Pulmonologist"] = pulmo_insufficient
    val_map["Pulmonologist"] = val.validate_specialist_report("Pulmonologist", pulmo_insufficient, "Mild ankle sprain.")

    consensus = """1. Supported Health Concerns
- Intermittent palpitations with documented PACs and BP 135/82 mmHg (Cardiologist).
- Restless sleep documented in the report (Psychologist).

2. Specialist Disagreements
No disagreements identified between available specialists.

3. Missing Specialist Reports
Neurologist report was unavailable due to upstream error.

4. Combined Suggested Next Steps
- 24-hour Holter monitoring (Cardiologist).
- Sleep hygiene counseling (Psychologist).

5. Overall Summary
Available Cardiologist and Psychologist reports summarize the documented palpitations and sleep disturbance; Neurologist review is missing.
"""
    final_res = val.validate_final_consensus(
        consensus,
        original_specialist_reports=originals,
        failed_agents={"Neurologist": "Timeout"},
        source_report=SOURCE_REPORT,
        specialist_validations=val_map,
    )
    assert final_res.status == "pass"
    assert final_res.warning_count == 0
    assert final_res.quality_label == "Quality-checked (0 warnings)"
    assert "Validated Report" not in final_res.quality_label


def test_layer2_detects_missing_disclosure_contradiction_and_untraced_claims():
    originals = {
        "Cardiologist": _valid_cardio_report(),
    }
    bad_consensus = """1. Supported Health Concerns
- Confirmed diagnosis of severe heart failure, definitely caused by Simvastatin 50 mg (Cardiologist and Neurologist).

2. Specialist Disagreements
None.

3. Missing Specialist Reports
No missing specialist reports; all 4 specialists completed.

4. Combined Suggested Next Steps
Prescribe Furosemide 40 mg daily.

5. Overall Summary
Confirmed diagnosis.
"""
    final_res = val.validate_final_consensus(
        bad_consensus,
        original_specialist_reports=originals,
        failed_agents={"Neurologist": "HTTP 503", "Pulmonologist": "HTTP 401"},
        source_report=SOURCE_REPORT,
    )
    assert final_res.status == "fail"
    assert final_res.failure_count >= 4
    assert final_res.warning_count >= 1
    assert final_res.issue_count == final_res.warning_count + final_res.failure_count
    codes = {i.code for i in final_res.issues}
    assert "omitted_failed_specialist" in codes
    assert "missing_report_contradiction" in codes
    assert "untraced_dosage_claim" in codes
    assert "unauthorized_prescribing" in codes
    assert final_res.quality_label.startswith("Quality-checked (")
    assert "Validated Report" not in str(final_res.to_dict())


# ==============================================================================
# Backend Integration Tests (Mocked Providers Only - No Live API Calls)
# ==============================================================================

def _setup_mocked_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    from contextlib import contextmanager
    from sqlalchemy import event
    from sqlalchemy.pool import StaticPool
    from sqlmodel import Session, SQLModel, create_engine
    import auth as auth_mod
    import config as cfg_mod
    import main as main_mod
    from database.repositories import create_local_user

    monkeypatch.setattr(cfg_mod, "load_environment", lambda: [])
    monkeypatch.setattr(main_mod, "load_environment", lambda: [])
    monkeypatch.setattr(auth_mod, "load_environment", lambda: [])
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("JWT_SECRET_KEY", "test-validation-jwt-secret-key-32b")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")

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
    for k, v in {
        "GEMINI_CARDIOLOGIST_API_KEY": "mock-gem-1",
        "GEMINI_AGGREGATOR_API_KEY": "mock-gem-2",
        "GROQ_PSYCHOLOGIST_API_KEY": "mock-groq-1",
        "GROQ_NEUROLOGIST_API_KEY": "mock-groq-2",
        "CLOUDFLARE_ACCOUNT_ID": "mock-cf-acc",
        "CLOUDFLARE_API_TOKEN": "mock-cf-tok",
    }.items():
        monkeypatch.setenv(k, v)

    with _sqlite_scope() as db_session:
        user = create_local_user(
            db_session,
            email="validation-tester@example.com",
            hashed_password=auth_mod.hash_password("TestPassword123!"),
        )
        token, _ = auth_mod.create_access_token(user)
    return {"Authorization": f"Bearer {token}"}


def _load_db_context(session_id: str):
    import main as main_mod
    from database.repositories import get_session_context

    with main_mod.session_scope() as db_session:
        return get_session_context(db_session, session_id)


def test_backend_pipeline_attaches_warnings_preserves_originals_and_passes_failing_reports(
    monkeypatch: pytest.MonkeyPatch,
):
    import json
    from fastapi.testclient import TestClient
    import main as main_mod
    from llm_factory import BaseLLMClient

    headers = _setup_mocked_env(monkeypatch)

    captured_agg_prompts: list[str] = []

    class _MockClient(BaseLLMClient):
        def __init__(self, cfg, response_text: str):
            super().__init__(cfg)
            self._response_text = response_text

        async def _call_provider(self, prompt: str) -> str:
            if self.config.agent_name == "MultidisciplinaryTeam":
                captured_agg_prompts.append(prompt)
            return self._response_text

    # Cardiologist returns a failing report (missing headings, too short, novel dosage)
    # Psychologist, Pulmonologist, Neurologist return warnings/passes
    mock_outputs = {
        "Cardiologist": "Prescribe Metoprolol 50 mg.",
        "Psychologist": """1. Psychological Findings
Restless sleep is documented.
2. Possible Interpretations
Sleep disturbance may reflect stress.
3. Missing Information
Duration not provided.
4. Suggested Next Steps
Sleep hygiene discussion.""",
        "Pulmonologist": """1. Pulmonary Findings
Shortness of breath on exertion documented.
2. Possible Interpretations
Cannot be determined without objective pulmonary tests.
3. Missing Information
Spirometry and chest imaging not provided.
4. Suggested Next Steps
Clinical follow-up may be considered.""",
        "Neurologist": """1. Neurological Findings
Tension headaches and MMSE 19/30 documented.
2. Possible Interpretations
May reflect tension-type headache; not a confirmed diagnosis.
3. Missing Information
Brain MRI not provided.
4. Suggested Next Steps
Neurological review.""",
        "MultidisciplinaryTeam": """1. Supported Health Concerns
- Restless sleep (Psychologist).
- Exertional shortness of breath (Pulmonologist).
- Tension headaches and MMSE 19/30 (Neurologist).

2. Specialist Disagreements
None identified.

3. Missing Specialist Reports
None missing.

4. Combined Suggested Next Steps
- Clinical follow-up and sleep hygiene (Psychologist, Pulmonologist, Neurologist).

5. Overall Summary
Available specialist outputs summarized cautiously; unverified Cardiologist dosage claim excluded.
""",
    }

    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(lambda cfg: _MockClient(cfg, mock_outputs[cfg.agent_name])),
    )

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=headers,
        files={"file": ("report.txt", SOURCE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200

    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_types = [e["type"] for e in events]
    # NDJSON event schema preserved (no new validation events added)
    assert set(event_types) <= {
        "session_started",
        "agent_started",
        "agent_processing",
        "agent_done",
        "aggregator_started",
        "consensus",
    }

    cardio_done = [e for e in events if e["type"] == "agent_done" and e["role"] == "Cardiologist"][0]
    # Original specialist report in stream and session_store must NOT be overwritten with notices
    assert cardio_done["result"] == "Prescribe Metoprolol 50 mg."

    consensus_ev = [e for e in events if e["type"] == "consensus"][0]
    sid = consensus_ev["session_id"]
    stored = _load_db_context(sid)
    assert stored is not None
    assert stored["original_reports"]["Cardiologist"] == "Prescribe Metoprolol 50 mg."

    # Failing Cardiologist report STILL reached the Aggregator with quality notice attached
    assert len(captured_agg_prompts) == 1
    agg_prompt = captured_agg_prompts[0]
    assert "Prescribe Metoprolol 50 mg." in agg_prompt
    assert "[BACKEND QUALITY NOTICE - Status: FAIL" in agg_prompt

    # Backend quality report combines Layer 1 + Layer 2 (Cardiologist fail -> overall FAIL)
    q_report = stored["quality_report"]
    assert q_report["specialist_validation"]["Cardiologist"]["status"] == "fail"
    assert q_report["specialist_validation"]["Cardiologist"]["failure_count"] >= 1
    assert q_report["status"] == "fail"
    assert q_report["failure_count"] >= 1
    assert q_report["issue_count"] == q_report["warning_count"] + q_report["failure_count"]
    assert q_report["label"].startswith("Quality-checked (")
    assert "failure" in q_report["label"]
    assert "do not guarantee medical accuracy" in q_report["limitation_note"].lower()

    log_resp = client.get(f"/download_log/{sid}", headers=headers)
    assert log_resp.status_code == 200
    assert "Quality Status: Quality-checked (" in log_resp.text
    assert "[OVERALL: FAIL]" in log_resp.text
    assert "Layer 1 (Specialist Validation):" in log_resp.text
    assert "Layer 2 (Final Consensus Validation):" in log_resp.text
    assert "Cardiologist: status=fail" in log_resp.text
    assert "Validated Report" not in log_resp.text


def test_backend_pipeline_partial_failure_and_layer2_fail_preserved(monkeypatch: pytest.MonkeyPatch):
    import json
    from fastapi.testclient import TestClient
    import main as main_mod
    from llm_factory import BaseLLMClient, LLMTransientError

    headers = _setup_mocked_env(monkeypatch)

    class _PartialClient(BaseLLMClient):
        async def _call_provider(self, prompt: str) -> str:
            if self.config.agent_name == "Pulmonologist":
                raise LLMTransientError("Upstream timeout", provider="cloudflare", agent_name="Pulmonologist")
            if self.config.agent_name == "MultidisciplinaryTeam":
                # Omit failed Pulmonologist and falsely claim none missing -> Layer 2 must fail!
                return """1. Supported Health Concerns
- Palpitations (Cardiologist).
2. Specialist Disagreements
None.
3. Missing Specialist Reports
No missing specialist reports.
4. Combined Suggested Next Steps
Follow-up.
5. Overall Summary
Complete."""
            return _valid_cardio_report() if self.config.agent_name == "Cardiologist" else (
                "1. Psychological Findings\nRestless sleep.\n2. Possible Interpretations\nStress.\n"
                "3. Missing Information\nDuration.\n4. Suggested Next Steps\nCounseling."
                if self.config.agent_name == "Psychologist"
                else "1. Neurological Findings\nHeadache.\n2. Possible Interpretations\nTension.\n"
                "3. Missing Information\nMRI.\n4. Suggested Next Steps\nReview."
            )

    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(lambda cfg: _PartialClient(cfg)),
    )

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=headers,
        files={"file": ("report.txt", SOURCE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    consensus_ev = [e for e in events if e["type"] == "consensus"][0]
    sid = consensus_ev["session_id"]

    final_val = _load_db_context(sid)["quality_report"]["final_validation"]
    assert final_val["status"] == "fail"
    codes = {i["code"] for i in final_val["issues"]}
    assert "omitted_failed_specialist" in codes
    assert "missing_report_contradiction" in codes


# ==============================================================================
# Overall Quality Summary & Severity Separation Tests
# ==============================================================================

def _make_issue(severity: str, code: str = "test_code") -> val.ValidationIssue:
    return val.ValidationIssue(code=code, severity=severity, field="test", message=f"{severity} issue")


def _make_spec_result(role: str, issues: list[val.ValidationIssue]) -> val.SpecialistValidationResult:
    w, f, total = val._count_severities(issues)
    return val.SpecialistValidationResult(
        role=role,
        status=val._compute_status(issues),
        warning_count=w,
        failure_count=f,
        issue_count=total,
        issues=tuple(issues),
    )


def _make_final_result(issues: list[val.ValidationIssue]) -> val.FinalValidationResult:
    w, f, total = val._count_severities(issues)
    return val.FinalValidationResult(
        status=val._compute_status(issues),
        warning_count=w,
        failure_count=f,
        issue_count=total,
        issues=tuple(issues),
        quality_label=val.format_quality_label(w, f),
    )


def test_overall_quality_layer1_warnings_and_layer2_pass():
    specs = {
        "Cardiologist": _make_spec_result("Cardiologist", [_make_issue("warn"), _make_issue("warn")]),
        "Psychologist": _make_spec_result("Psychologist", []),
    }
    final_res = _make_final_result([])
    summary = val.summarize_overall_quality(specs, final_res)

    assert summary.status == "warn"
    assert summary.warning_count == 2
    assert summary.failure_count == 0
    assert summary.issue_count == 2
    assert summary.quality_label == "Quality-checked (2 warnings)"


def test_overall_quality_layer1_failure_and_layer2_pass_is_fail():
    specs = {
        "Cardiologist": _make_spec_result("Cardiologist", [_make_issue("fail")]),
        "Psychologist": _make_spec_result("Psychologist", []),
    }
    final_res = _make_final_result([])
    summary = val.summarize_overall_quality(specs, final_res)

    assert summary.status == "fail"
    assert summary.warning_count == 0  # failures are NOT counted as warnings
    assert summary.failure_count == 1
    assert summary.issue_count == 1
    assert summary.quality_label == "Quality-checked (0 warnings, 1 failure)"


def test_overall_quality_layer1_pass_and_layer2_warnings():
    specs = {
        "Cardiologist": _make_spec_result("Cardiologist", []),
        "Psychologist": _make_spec_result("Psychologist", []),
    }
    final_res = _make_final_result([_make_issue("warn")])
    summary = val.summarize_overall_quality(specs, final_res)

    assert summary.status == "warn"
    assert summary.warning_count == 1
    assert summary.failure_count == 0
    assert summary.issue_count == 1
    assert summary.quality_label == "Quality-checked (1 warning)"


def test_overall_quality_both_layers_pass():
    specs = {
        "Cardiologist": _make_spec_result("Cardiologist", []),
        "Psychologist": _make_spec_result("Psychologist", []),
        "Pulmonologist": _make_spec_result("Pulmonologist", []),
        "Neurologist": _make_spec_result("Neurologist", []),
    }
    final_res = _make_final_result([])
    summary = val.summarize_overall_quality(specs, final_res)

    assert summary.status == "pass"
    assert summary.warning_count == 0
    assert summary.failure_count == 0
    assert summary.issue_count == 0
    assert summary.quality_label == "Quality-checked (0 warnings)"


def test_overall_quality_mixed_specialists_and_download_log_breakdown(monkeypatch: pytest.MonkeyPatch):
    import json
    from fastapi.testclient import TestClient
    import main as main_mod
    from llm_factory import BaseLLMClient

    headers = _setup_mocked_env(monkeypatch)

    # Mix: Cardiologist=pass, Psychologist=warn (missing 1 heading),
    # Pulmonologist=warn (missing 1 heading), Neurologist=fail (unsupported dosage + missing headings),
    # MultidisciplinaryTeam=pass
    mock_outputs = {
        "Cardiologist": _valid_cardio_report(),
        "Psychologist": """1. Psychological Findings
Restless sleep is documented.
2. Possible Interpretations
May relate to stress.
3. Missing Information
Duration not provided.""",
        "Pulmonologist": """1. Pulmonary Findings
Shortness of breath on exertion documented.
2. Possible Interpretations
Cannot be determined from symptoms alone.
3. Missing Information
Spirometry not provided.""",
        "Neurologist": "Neurology recommends Gabapentin 300 mg.",
        "MultidisciplinaryTeam": """1. Supported Health Concerns
- Palpitations and PACs (Cardiologist).
- Restless sleep (Psychologist).
- Shortness of breath on exertion (Pulmonologist).
- Neurological note cautiously excluded unverified dosing (Neurologist).

2. Specialist Disagreements
None identified.

3. Missing Specialist Reports
None missing.

4. Combined Suggested Next Steps
- 24-hour Holter monitoring (Cardiologist).

5. Overall Summary
Mixed-quality specialist outputs reviewed cautiously across Cardiologist, Psychologist, Pulmonologist, and Neurologist.
""",
    }

    class _MixedClient(BaseLLMClient):
        async def _call_provider(self, prompt: str) -> str:
            return mock_outputs[self.config.agent_name]

    monkeypatch.setattr(
        main_mod.LLMFactory,
        "create",
        staticmethod(lambda cfg: _MixedClient(cfg)),
    )

    client = TestClient(main_mod.app)
    resp = client.post(
        "/analyze",
        headers=headers,
        files={"file": ("report.txt", SOURCE_REPORT.encode("utf-8"), "text/plain")},
    )
    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    sid = [e for e in events if e["type"] == "consensus"][0]["session_id"]

    q_report = _load_db_context(sid)["quality_report"]
    spec_vals = q_report["specialist_validation"]
    assert spec_vals["Cardiologist"]["status"] == "pass"
    assert spec_vals["Psychologist"]["status"] == "warn"
    assert spec_vals["Pulmonologist"]["status"] == "warn"
    assert spec_vals["Neurologist"]["status"] == "fail"
    assert q_report["final_validation"]["status"] == "pass"

    # Overall must be FAIL because Neurologist failed, even though Layer 2 passed!
    overall = q_report["overall_summary"]
    assert overall["status"] == "fail"
    assert overall["specialist_warning_count"] >= 2
    assert overall["specialist_failure_count"] >= 2
    assert overall["final_warning_count"] == 0
    assert overall["final_failure_count"] == 0
    assert overall["warning_count"] == overall["specialist_warning_count"]
    assert overall["failure_count"] == overall["specialist_failure_count"]
    assert overall["issue_count"] == overall["warning_count"] + overall["failure_count"]

    log_resp = client.get(f"/download_log/{sid}", headers=headers)
    assert log_resp.status_code == 200
    log_text = log_resp.text
    assert "[OVERALL: FAIL]" in log_text
    assert "Overall Quality Status: FAIL" in log_text
    assert "Cardiologist: status=pass" in log_text
    assert "Psychologist: status=warn" in log_text
    assert "Pulmonologist: status=warn" in log_text
    assert "Neurologist: status=fail" in log_text
    assert "Layer 2 (Final Consensus Validation): status=pass" in log_text
    assert "Validated Report" not in log_text


