"""Two-layer deterministic Python validation for the MedOrbis medical demo.

Layer 1 (Specialist Validation):
    Checks required specialty headings from `prompts.py`, completeness,
    specialty relevance, preliminary lexical/synonym evidence overlap, word
    limits, context-aware numeric grounding, and context-aware strong/prescribing
    language. Never drops specialist reports on `warn` or `fail`.

Layer 2 (Final Consensus Validation):
    Checks required aggregator headings, evidence-aware specialist attribution,
    missing-specialist disclosure, internal consistency, numeric/claim
    traceability, and unsupported certainty or exaggerated causal phrasing.

Limitation:
    Deterministic Python checks inspect structure, heuristic lexical overlap,
    numeric tokens, and phrasing patterns. They do NOT guarantee medical
    accuracy, clinical safety, or complete elimination of hallucinations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

QualityStatus = Literal["pass", "warn", "fail"]
IssueSeverity = Literal["warn", "fail"]

VALIDATION_LIMITATION_NOTE = (
    "Deterministic Python checks inspect structure, heuristic lexical overlap, "
    "numeric tokens, and phrasing patterns; they do not guarantee medical "
    "accuracy or eliminate all hallucinations."
)

# Explicit word-limit configuration derived from `GLOBAL_RULES` in `prompts.py`:
# "Keep each specialist response under approximately 250 words."
SPECIALIST_WORD_LIMIT = 250
SPECIALIST_WORD_FAIL_TOLERANCE = 150
SPECIALIST_WORD_FAIL_LIMIT = SPECIALIST_WORD_LIMIT + SPECIALIST_WORD_FAIL_TOLERANCE  # 400
SPECIALIST_MIN_WORDS = 15

# Exact headings verified from `prompts.py`
SPECIALIST_REQUIRED_HEADINGS: Dict[str, Tuple[str, ...]] = {
    "Cardiologist": (
        "Cardiovascular Findings",
        "Possible Interpretations",
        "Missing Information",
        "Suggested Next Steps",
    ),
    "Psychologist": (
        "Psychological Findings",
        "Possible Interpretations",
        "Missing Information",
        "Suggested Next Steps",
    ),
    "Pulmonologist": (
        "Pulmonary Findings",
        "Possible Interpretations",
        "Missing Information",
        "Suggested Next Steps",
    ),
    "Neurologist": (
        "Neurological Findings",
        "Possible Interpretations",
        "Missing Information",
        "Suggested Next Steps",
    ),
}

AGGREGATOR_REQUIRED_HEADINGS: Tuple[str, ...] = (
    "Supported Health Concerns",
    "Specialist Disagreements",
    "Missing Specialist Reports",
    "Combined Suggested Next Steps",
    "Overall Summary",
)

SPECIALTY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Cardiologist": (
        "cardiac", "cardiovascular", "heart", "arrhythmia", "palpitation", "palpitations",
        "chest", "ecg", "ekg", "holter", "echocardiogram", "blood pressure", "bp",
        "hypertension", "bradycardia", "tachycardia", "sinus", "pac", "pacs", "pvc",
        "atrial", "ventricular", "pulse", "hr", "bpm", "lipid", "hyperlipidemia",
    ),
    "Psychologist": (
        "psychological", "mental", "anxiety", "panic", "depression", "mood", "stress",
        "sleep", "insomnia", "emotional", "behavior", "behavioral", "trauma", "therapy",
        "counseling", "cbt", "cognitive", "distress", "psychosocial", "well-being",
    ),
    "Pulmonologist": (
        "pulmonary", "respiratory", "lung", "lungs", "breathing", "breathlessness",
        "dyspnea", "shortness of breath", "cough", "wheezing", "asthma", "copd",
        "spirometry", "fev1", "fvc", "pef", "oxygen", "spo2", "airway", "bronchial",
        "chest x-ray", "inhaler", "smoking",
    ),
    "Neurologist": (
        "neurological", "neurology", "nerve", "neuropathy", "headache", "migraine",
        "dizziness", "vertigo", "numbness", "tingling", "weakness", "sensory",
        "seizure", "cognitive", "memory", "mmse", "dementia", "alzheimer", "reflex",
        "cranial", "mri", "ct", "ataxia", "tremor", "motor",
    ),
}

# Domain synonym groups for preliminary heuristic evidence overlap
SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("shortness of breath", "breathlessness", "dyspnea", "short of breath"),
    ("palpitations", "racing heart", "irregular heartbeat", "heart fluttering"),
    ("high blood pressure", "hypertension", "elevated bp", "bp"),
    ("high cholesterol", "hyperlipidemia", "dyslipidemia"),
    ("insomnia", "sleep disturbance", "trouble sleeping", "restless sleep", "poor sleep"),
    ("headache", "headaches", "cephalgia", "migraine"),
    ("memory loss", "forgetfulness", "cognitive decline", "impaired memory", "dementia"),
    ("anxiety", "panic", "panic attack", "nervousness", "anxious"),
    ("fast heart rate", "tachycardia", "elevated heart rate", "hr"),
    ("chest discomfort", "chest pain", "chest tightness"),
    ("ecg", "ekg", "electrocardiogram"),
    ("lung", "pulmonary", "respiratory"),
    ("spirometry", "pulmonary function", "fev1", "fvc", "pef"),
    ("nerve damage", "neuropathy", "paresthesia", "numbness"),
)

# Clear cross-specialty diagnosis/prescribing signals when outside the agent's domain
OUT_OF_SPECIALTY_DIAGNOSES: Dict[str, Tuple[str, ...]] = {
    "Cardiologist": ("major depressive disorder", "panic disorder", "copd", "asthma", "alzheimer"),
    "Psychologist": ("atrial fibrillation", "myocardial infarction", "copd", "pulmonary embolism", "peripheral neuropathy"),
    "Pulmonologist": ("major depressive disorder", "panic disorder", "arrhythmia", "alzheimer", "migraine"),
    "Neurologist": ("major depressive disorder", "copd", "asthma", "myocardial infarction", "coronary artery disease"),
}

INSUFFICIENT_EVIDENCE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\binsufficient\b.{0,40}\bevidence\b", re.IGNORECASE),
    re.compile(r"\binsufficient\b.{0,40}\binformation\b", re.IGNORECASE),
    re.compile(r"\bcannot be (?:made|determined|established|assessed)\b", re.IGNORECASE),
    re.compile(r"\bno (?:relevant|documented)\b.{0,40}\b(?:findings|symptoms|evidence|information)\b", re.IGNORECASE),
    re.compile(r"\bnot (?:provided|documented|mentioned|reported)\b", re.IGNORECASE),
    re.compile(r"\bnone (?:specifically )?justified\b", re.IGNORECASE),
    re.compile(r"\bno (?:missing|disagreement|conflicting)\b", re.IGNORECASE),
)

_NEGATION_OR_CAUTION_MARKERS: Tuple[str, ...] = (
    "not ",
    "no ",
    "never ",
    "avoid ",
    "without ",
    "cannot be ",
    "can not be ",
    "could not be ",
    "unable to ",
    "rather than ",
    "insufficient to ",
    "does not ",
    "do not ",
    "neither ",
    "unlikely",
    "unconfirmed",
    "possible",
    "possibly",
    "may ",
    "might ",
    "could ",
)

_STRONG_CERTAINTY_PATTERNS: Tuple[Tuple[str, re.Pattern[str], IssueSeverity], ...] = (
    ("confirmed_diagnosis", re.compile(r"\bconfirmed diagnosis\b|\bdefinitely has\b|\bdefinitive diagnosis\b", re.IGNORECASE), "warn"),
    ("absolute_certainty", re.compile(r"\b100%\b|\bundoubtedly\b|\bguarantees?\b|\bconclusively proves?\b", re.IGNORECASE), "warn"),
    ("unqualified_ruled_out", re.compile(r"\bcompletely ruled out\b|\bdefinitively ruled out\b", re.IGNORECASE), "warn"),
    ("causal_overstatement", re.compile(r"\bdefinitely caused by\b|\bdirectly proves\b|\bproves that\b", re.IGNORECASE), "warn"),
)

_PRESCRIBING_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:prescribe|prescribing|start patient on|initiate)\b.{0,40}\b\d+(?:\.\d+)?\s*(?:mg|mcg|iu|ml)\b", re.IGNORECASE),
    re.compile(r"\btake\s+\d+(?:\.\d+)?\s*(?:mg|mcg|iu|ml)\b.{0,25}\b(?:daily|twice daily|bid|tid|qid|once)\b", re.IGNORECASE),
)

_DOSAGE_UNITS = {"mg", "mcg", "ug", "iu", "ml"}
_CLINICAL_UNITS = _DOSAGE_UNITS | {"mmhg", "bpm", "%", "mmol/l", "g/dl", "mg/dl", "u/l", "l"}
_COMMON_NON_CLINICAL_NUMBERS = {"1", "2", "3", "4", "5"}
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "associated", "available", "based", "been",
    "cannot", "clinical", "could", "data", "documented", "evaluation", "evidence",
    "exam", "findings", "follow", "from", "further", "have", "history", "identified",
    "information", "insufficient", "interpretation", "interpretations", "issues", "list",
    "medical", "mentioned", "missing", "monitoring", "more", "next", "none", "normal",
    "noted", "only", "other", "patient", "possible", "provided", "relevant", "report",
    "reports", "results", "review", "should", "some", "state", "steps", "such",
    "suggested", "summary", "support", "supported", "symptoms", "testing", "tests",
    "that", "their", "there", "these", "this", "those", "under", "what", "when",
    "which", "with", "without", "would",
}


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    severity: IssueSeverity
    field: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "field": self.field,
            "message": self.message,
        }


@dataclass(frozen=True)
class SpecialistValidationResult:
    role: str
    status: QualityStatus
    warning_count: int
    failure_count: int = 0
    issue_count: int = 0
    issues: Tuple[ValidationIssue, ...] = ()
    checked_fields: Tuple[str, ...] = ()
    word_count: int = 0
    has_substantive_findings: bool = True
    limitation_note: str = VALIDATION_LIMITATION_NOTE

    def to_dict(self) -> Dict[str, object]:
        return {
            "role": self.role,
            "status": self.status,
            "warning_count": self.warning_count,
            "failure_count": self.failure_count,
            "issue_count": self.issue_count,
            "issues": [issue.to_dict() for issue in self.issues],
            "checked_fields": list(self.checked_fields),
            "word_count": self.word_count,
            "has_substantive_findings": self.has_substantive_findings,
            "limitation_note": self.limitation_note,
        }


@dataclass(frozen=True)
class FinalValidationResult:
    status: QualityStatus
    warning_count: int
    failure_count: int = 0
    issue_count: int = 0
    issues: Tuple[ValidationIssue, ...] = ()
    checked_fields: Tuple[str, ...] = ()
    quality_label: str = "Quality-checked (0 warnings)"
    limitation_note: str = VALIDATION_LIMITATION_NOTE

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "warning_count": self.warning_count,
            "failure_count": self.failure_count,
            "issue_count": self.issue_count,
            "issues": [issue.to_dict() for issue in self.issues],
            "checked_fields": list(self.checked_fields),
            "quality_label": self.quality_label,
            "limitation_note": self.limitation_note,
        }


@dataclass(frozen=True)
class OverallQualitySummary:
    status: QualityStatus
    warning_count: int
    failure_count: int
    issue_count: int
    specialist_warning_count: int
    specialist_failure_count: int
    specialist_issue_count: int
    final_warning_count: int
    final_failure_count: int
    final_issue_count: int
    quality_label: str
    limitation_note: str = VALIDATION_LIMITATION_NOTE

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "warning_count": self.warning_count,
            "failure_count": self.failure_count,
            "issue_count": self.issue_count,
            "specialist_warning_count": self.specialist_warning_count,
            "specialist_failure_count": self.specialist_failure_count,
            "specialist_issue_count": self.specialist_issue_count,
            "final_warning_count": self.final_warning_count,
            "final_failure_count": self.final_failure_count,
            "final_issue_count": self.final_issue_count,
            "quality_label": self.quality_label,
            "limitation_note": self.limitation_note,
        }


def _count_severities(issues: Sequence[ValidationIssue]) -> Tuple[int, int, int]:
    """Return `(warning_count, failure_count, issue_count)` separating warn and fail."""
    warning_count = sum(1 for issue in issues if issue.severity == "warn")
    failure_count = sum(1 for issue in issues if issue.severity == "fail")
    return warning_count, failure_count, len(issues)


def format_quality_label(warning_count: int, failure_count: int = 0) -> str:
    warn_noun = "warning" if warning_count == 1 else "warnings"
    if failure_count > 0:
        fail_noun = "failure" if failure_count == 1 else "failures"
        return f"Quality-checked ({warning_count} {warn_noun}, {failure_count} {fail_noun})"
    return f"Quality-checked ({warning_count} {warn_noun})"


def summarize_overall_quality(
    specialist_validations: Dict[str, SpecialistValidationResult],
    final_validation: FinalValidationResult,
) -> OverallQualitySummary:
    """Compute overall quality summary across Layer 1 and Layer 2 results."""
    spec_results = list((specialist_validations or {}).values())
    spec_warnings = sum(r.warning_count for r in spec_results)
    spec_failures = sum(r.failure_count for r in spec_results)
    spec_issues = sum(r.issue_count for r in spec_results)

    final_warnings = final_validation.warning_count
    final_failures = final_validation.failure_count
    final_issues = final_validation.issue_count

    total_warnings = spec_warnings + final_warnings
    total_failures = spec_failures + final_failures
    total_issues = spec_issues + final_issues

    any_layer_fail = (
        final_validation.status == "fail"
        or any(r.status == "fail" for r in spec_results)
        or total_failures > 0
    )
    any_layer_warn = (
        final_validation.status == "warn"
        or any(r.status == "warn" for r in spec_results)
        or total_warnings > 0
    )

    if any_layer_fail:
        overall_status: QualityStatus = "fail"
    elif any_layer_warn:
        overall_status = "warn"
    else:
        overall_status = "pass"

    return OverallQualitySummary(
        status=overall_status,
        warning_count=total_warnings,
        failure_count=total_failures,
        issue_count=total_issues,
        specialist_warning_count=spec_warnings,
        specialist_failure_count=spec_failures,
        specialist_issue_count=spec_issues,
        final_warning_count=final_warnings,
        final_failure_count=final_failures,
        final_issue_count=final_issues,
        quality_label=format_quality_label(total_warnings, total_failures),
    )


def _compute_status(issues: Sequence[ValidationIssue]) -> QualityStatus:
    if any(issue.severity == "fail" for issue in issues):
        return "fail"
    if issues:
        return "warn"
    return "pass"


def _strip_markdown_heading_prefix(line: str) -> str:
    cleaned = line.strip()
    cleaned = re.sub(r"^[#>*\-\s]+", "", cleaned)
    cleaned = re.sub(r"^\*{1,2}|_{1,2}", "", cleaned)
    cleaned = re.sub(r"^\d+[\.\)]\s*", "", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").strip().rstrip(":")
    return cleaned


def _extract_sections(text: str, expected_headings: Sequence[str]) -> Tuple[Dict[str, str], List[str]]:
    """Parse expected sections from markdown/plain-text output."""
    expected_lower = {h.lower(): h for h in expected_headings}
    sections: Dict[str, str] = {}
    found_order: List[str] = []

    current_heading: Optional[str] = None
    buffer: List[str] = []

    for raw_line in text.splitlines():
        normalized = _strip_markdown_heading_prefix(raw_line).lower()
        matched_heading = None
        for key_lower, canonical in expected_lower.items():
            if normalized == key_lower or normalized.startswith(f"{key_lower} "):
                # Avoid matching long narrative sentences that merely start with words
                if len(normalized) <= len(key_lower) + 12:
                    matched_heading = canonical
                    break

        if matched_heading is not None:
            if current_heading is not None:
                sections[current_heading] = "\n".join(buffer).strip()
            current_heading = matched_heading
            if matched_heading not in found_order:
                found_order.append(matched_heading)
            buffer = []
            # Capture inline content after `Heading: ...` if present
            colon_split = re.split(r":\s*", raw_line.strip(), maxsplit=1)
            if len(colon_split) == 2 and colon_split[1].strip():
                stripped_left = _strip_markdown_heading_prefix(colon_split[0]).lower()
                if stripped_left == matched_heading.lower():
                    buffer.append(colon_split[1].strip())
        elif current_heading is not None:
            buffer.append(raw_line)

    if current_heading is not None:
        sections[current_heading] = "\n".join(buffer).strip()

    return sections, found_order


def _is_explicitly_limited_or_none(text: str) -> bool:
    if not text:
        return False
    return any(pattern.search(text) for pattern in INSUFFICIENT_EVIDENCE_PATTERNS)


def _is_placeholder_empty(body: str) -> bool:
    cleaned = re.sub(r"[\s\-_*.:â€¢]+", "", body or "").lower()
    return cleaned in ("", "na", "n/a", "tbd", "placeholder")


def _extract_meaningful_tokens(text: str) -> Set[str]:
    tokens = set(re.findall(r"[a-z]{4,}", text.lower()))
    return {t for t in tokens if t not in _STOP_WORDS}


def _has_heuristic_evidence_overlap(report_text: str, source_report: str) -> bool:
    if _is_explicitly_limited_or_none(report_text):
        return True

    report_lower = report_text.lower()
    source_lower = source_report.lower()

    source_tokens = _extract_meaningful_tokens(source_lower)
    report_tokens = _extract_meaningful_tokens(report_lower)
    if source_tokens & report_tokens:
        return True

    # Prefix/stem overlap (first 5 chars for longer clinical words)
    source_stems = {t[:5] for t in source_tokens if len(t) >= 6}
    report_stems = {t[:5] for t in report_tokens if len(t) >= 6}
    if source_stems & report_stems:
        return True

    # Synonym/paraphrase group matching
    for group in SYNONYM_GROUPS:
        in_source = any(phrase in source_lower for phrase in group)
        in_report = any(phrase in report_lower for phrase in group)
        if in_source and in_report:
            return True

    return False


def _extract_numeric_tokens(text: str) -> Tuple[Set[str], List[Tuple[str, str]]]:
    """Extract normalized numbers and explicit `(value, unit)` clinical pairs.

    Ignores list numbering (`1.`, `2.`), dates (`2025-01-03`), and common
    structural markers so normal prose doesn't trigger false alarms.
    """
    # Strip dates and leading markdown list markers before scanning numbers
    cleaned = _DATE_RE.sub(" ", text)
    cleaned_lines = []
    for line in cleaned.splitlines():
        line_no_list = re.sub(r"^\s*(?:[-*]\s*)?(?:\d+[\.\)]|\(\d+\))\s+", " ", line)
        cleaned_lines.append(line_no_list)
    normalized_text = "\n".join(cleaned_lines)

    raw_numbers: Set[str] = set()
    # Ratios like 135/82 or 19/30
    for left, right in re.findall(r"\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\b", normalized_text):
        raw_numbers.add(f"{left}/{right}")
        raw_numbers.add(left)
        raw_numbers.add(right)

    # Standalone numbers
    for num in re.findall(r"\b\d+(?:\.\d+)?\b", normalized_text):
        raw_numbers.add(num)

    # Explicit clinical/dosage unit pairs
    unit_pairs: List[Tuple[str, str]] = []
    unit_pattern = re.compile(
        r"\b(\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?)\s*(mg/dl|mmol/l|g/dl|u/l|mmhg|mg|mcg|ug|iu|ml|bpm|%)\b",
        re.IGNORECASE,
    )
    for val, unit in unit_pattern.findall(normalized_text):
        unit_pairs.append((val.replace(" ", ""), unit.lower()))

    return raw_numbers, unit_pairs


def _is_negated_or_cautious_context(text: str, start: int, end: int) -> bool:
    window_before = text[max(0, start - 55):start].lower()
    window_after = text[end:min(len(text), end + 35)].lower()
    if any(marker in window_before for marker in _NEGATION_OR_CAUTION_MARKERS):
        return True
    if any(marker in window_after for marker in ("cannot be", "not established", "is uncertain", "is unconfirmed")):
        return True
    return False


def _check_strong_and_prescribing_language(
    text: str,
    source_text: str,
    issues: List[ValidationIssue],
    *,
    field_prefix: str,
) -> None:
    for code, pattern, severity in _STRONG_CERTAINTY_PATTERNS:
        for match in pattern.finditer(text):
            if not _is_negated_or_cautious_context(text, match.start(), match.end()):
                issues.append(
                    ValidationIssue(
                        code=code,
                        severity=severity,
                        field=f"{field_prefix}.language",
                        message=f"Unqualified strong/causal phrasing detected: '{match.group(0)}'.",
                    )
                )
                break

    source_lower = source_text.lower()
    for pattern in _PRESCRIBING_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            if snippet.lower() not in source_lower and not _is_negated_or_cautious_context(
                text, match.start(), match.end()
            ):
                issues.append(
                    ValidationIssue(
                        code="unauthorized_prescribing",
                        severity="fail",
                        field=f"{field_prefix}.recommendations",
                        message=f"Directive medication/dosage phrasing not supported by source: '{snippet}'.",
                    )
                )
                break


def validate_specialist_report(
    role: str,
    report_text: str,
    source_report: str,
) -> SpecialistValidationResult:
    """Layer 1: Deterministic specialist validation (relevance, evidence, completeness)."""
    issues: List[ValidationIssue] = []
    checked_fields: List[str] = [
        "required_headings",
        "section_completeness",
        "word_limit",
        "specialty_relevance",
        "evidence_overlap_heuristic",
        "numeric_grounding",
        "strong_and_prescribing_language",
    ]

    text = (report_text or "").strip()
    words = re.findall(r"\b\w+(?:[-'/]\w+)*\b", text)
    word_count = len(words)

    if not text:
        issues.append(
            ValidationIssue(
                code="empty_report",
                severity="fail",
                field="report",
                message=f"{role} produced an empty report.",
            )
        )
        warning_count, failure_count, issue_count = _count_severities(issues)
        return SpecialistValidationResult(
            role=role,
            status="fail",
            warning_count=warning_count,
            failure_count=failure_count,
            issue_count=issue_count,
            issues=tuple(issues),
            checked_fields=tuple(checked_fields),
            word_count=0,
            has_substantive_findings=False,
        )

    # 1. Required headings & completeness
    expected_headings = SPECIALIST_REQUIRED_HEADINGS.get(role, ())
    sections, found_headings = _extract_sections(text, expected_headings)
    missing_headings = [h for h in expected_headings if h not in found_headings]

    if len(missing_headings) >= 2:
        issues.append(
            ValidationIssue(
                code="missing_required_headings",
                severity="fail",
                field="required_headings",
                message=f"Missing required headings: {', '.join(missing_headings)}.",
            )
        )
    elif len(missing_headings) == 1:
        issues.append(
            ValidationIssue(
                code="missing_heading",
                severity="warn",
                field="required_headings",
                message=f"Missing expected heading: {missing_headings[0]}.",
            )
        )

    # Context-aware section body check (do not auto-fail explicit insufficient-info sections)
    empty_sections: List[str] = []
    for heading in found_headings:
        body = sections.get(heading, "")
        if _is_placeholder_empty(body):
            empty_sections.append(heading)

    if empty_sections and not _is_explicitly_limited_or_none(text):
        sev: IssueSeverity = "fail" if len(empty_sections) >= 2 else "warn"
        issues.append(
            ValidationIssue(
                code="empty_section_body",
                severity=sev,
                field="section_completeness",
                message=f"Empty or placeholder-only section(s): {', '.join(empty_sections)}.",
            )
        )

    # 2. Explicit word limit check ("under approximately 250 words")
    if word_count < SPECIALIST_MIN_WORDS:
        issues.append(
            ValidationIssue(
                code="too_short",
                severity="fail",
                field="word_limit",
                message=f"Report has only {word_count} words (minimum {SPECIALIST_MIN_WORDS} words).",
            )
        )
    elif word_count > SPECIALIST_WORD_FAIL_LIMIT:
        issues.append(
            ValidationIssue(
                code="word_limit_exceeded_severe",
                severity="fail",
                field="word_limit",
                message=(
                    f"Report has {word_count} words, exceeding configured limit "
                    f"{SPECIALIST_WORD_LIMIT} + tolerance {SPECIALIST_WORD_FAIL_TOLERANCE} "
                    f"({SPECIALIST_WORD_FAIL_LIMIT} max)."
                ),
            )
        )
    elif word_count > SPECIALIST_WORD_LIMIT:
        issues.append(
            ValidationIssue(
                code="word_limit_exceeded",
                severity="warn",
                field="word_limit",
                message=(
                    f"Report has {word_count} words (configured limit: ~{SPECIALIST_WORD_LIMIT} words)."
                ),
            )
        )

    # 3. Specialty relevance check
    text_lower = text.lower()
    domain_terms = SPECIALTY_KEYWORDS.get(role, ())
    has_domain_term = any(term in text_lower for term in domain_terms)
    explicit_insufficient = _is_explicitly_limited_or_none(text)

    if not has_domain_term and not explicit_insufficient:
        issues.append(
            ValidationIssue(
                code="low_specialty_relevance",
                severity="warn",
                field="specialty_relevance",
                message=f"Report lacks recognizable {role} terminology or an insufficient-evidence statement.",
            )
        )

    for foreign_diag in OUT_OF_SPECIALTY_DIAGNOSES.get(role, ()):
        for match in re.finditer(rf"\b{re.escape(foreign_diag)}\b", text_lower):
            if not _is_negated_or_cautious_context(text, match.start(), match.end()):
                issues.append(
                    ValidationIssue(
                        code="cross_specialty_claim",
                        severity="warn",
                        field="specialty_relevance",
                        message=f"Contains out-of-specialty condition mention: '{foreign_diag}'.",
                    )
                )
                break

    # 4. Preliminary evidence overlap heuristic (never fails solely on wording difference)
    if source_report and not _has_heuristic_evidence_overlap(text, source_report):
        issues.append(
            ValidationIssue(
                code="low_evidence_overlap_heuristic",
                severity="warn",
                field="evidence_overlap_heuristic",
                message=(
                    "Preliminary heuristic found low lexical/synonym overlap with the source report; "
                    "verify claims manually (wording may be paraphrased)."
                ),
            )
        )

    # 5. Context-aware numeric grounding
    if source_report:
        source_nums, _ = _extract_numeric_tokens(source_report)
        report_nums, report_unit_pairs = _extract_numeric_tokens(text)

        flagged_dosages: Set[str] = set()
        for val, unit in report_unit_pairs:
            if unit in _DOSAGE_UNITS and val not in source_nums:
                flagged_dosages.add(f"{val} {unit}")
                issues.append(
                    ValidationIssue(
                        code="unsupported_dosage_value",
                        severity="fail",
                        field="numeric_grounding",
                        message=f"Dosage '{val} {unit}' was not found in the source medical report.",
                    )
                )

        # Other unmatched clinical unit values or numbers -> warn only
        unmatched_clinical: List[str] = []
        for val, unit in report_unit_pairs:
            label = f"{val} {unit}"
            if label in flagged_dosages:
                continue
            if unit in _CLINICAL_UNITS and val not in source_nums:
                unmatched_clinical.append(label)

        if unmatched_clinical:
            issues.append(
                ValidationIssue(
                    code="unmatched_clinical_measurement",
                    severity="warn",
                    field="numeric_grounding",
                    message=(
                        f"Clinical measurement(s) not matched verbatim in source report: "
                        f"{', '.join(sorted(set(unmatched_clinical)))}."
                    ),
                )
            )
        else:
            # Check remaining non-trivial standalone numbers (ignoring 1-5 and unit values)
            unmatched_nums = sorted(
                n for n in report_nums
                if n not in source_nums
                and n not in _COMMON_NON_CLINICAL_NUMBERS
                and n not in {v for v, _ in report_unit_pairs}
                and not (n.isdigit() and int(n) in (24, 48, 72) and f"{n}-hour" in text_lower)
            )
            if unmatched_nums:
                issues.append(
                    ValidationIssue(
                        code="unmatched_numeric_reference",
                        severity="warn",
                        field="numeric_grounding",
                        message=(
                            f"Number(s) not matched verbatim in source report (may be formatting/duration): "
                            f"{', '.join(unmatched_nums[:5])}."
                        ),
                    )
                )

    # 6. Context-aware strong & prescribing language
    _check_strong_and_prescribing_language(
        text,
        source_report,
        issues,
        field_prefix="specialist",
    )

    # Determine whether this specialist contributed substantive findings vs insufficient-evidence-only
    findings_heading = expected_headings[0] if expected_headings else ""
    findings_body = sections.get(findings_heading, text)
    has_substantive_findings = not (
        _is_explicitly_limited_or_none(findings_body)
        and len(re.findall(r"\b\w+\b", findings_body)) <= 35
    )

    status = _compute_status(issues)
    warning_count, failure_count, issue_count = _count_severities(issues)
    return SpecialistValidationResult(
        role=role,
        status=status,
        warning_count=warning_count,
        failure_count=failure_count,
        issue_count=issue_count,
        issues=tuple(issues),
        checked_fields=tuple(checked_fields),
        word_count=word_count,
        has_substantive_findings=has_substantive_findings,
    )


def attach_quality_warnings(
    report_text: str,
    validation_result: SpecialistValidationResult,
) -> str:
    """Attach concise backend quality notes to a copy of a specialist report.

    Preserves the original `report_text` unmodified; returns an annotated string
    suitable for passing into `{cardio}`, `{psych}`, `{pulmo}`, `{neuro}`.
    """
    if validation_result.status == "pass" or not validation_result.issues:
        return report_text

    issue_lines = "\n".join(
        f"- [{issue.severity.upper()}] {issue.message}"
        for issue in validation_result.issues[:6]
    )
    notice = (
        f"\n\n[BACKEND QUALITY NOTICE - Status: {validation_result.status.upper()} | "
        f"Warnings: {validation_result.warning_count} | Failures: {validation_result.failure_count}]\n"
        f"{issue_lines}\n"
        "Aggregator instruction: Treat unverified claims cautiously and do not amplify flagged issues."
    )
    return f"{report_text.rstrip()}{notice}"


def validate_final_consensus(
    consensus_text: str,
    original_specialist_reports: Dict[str, str],
    failed_agents: Optional[Dict[str, str]] = None,
    source_report: str = "",
    specialist_validations: Optional[Dict[str, SpecialistValidationResult]] = None,
) -> FinalValidationResult:
    """Layer 2: Deterministic final consensus validation after aggregation."""
    issues: List[ValidationIssue] = []
    checked_fields: List[str] = [
        "required_sections",
        "specialist_attribution",
        "missing_specialist_disclosure",
        "consistency",
        "evidence_traceability",
        "unsupported_certainty_and_causal_claims",
    ]

    text = (consensus_text or "").strip()
    if not text:
        issues.append(
            ValidationIssue(
                code="empty_consensus",
                severity="fail",
                field="consensus",
                message="Aggregator produced an empty consensus report.",
            )
        )
        warning_count, failure_count, issue_count = _count_severities(issues)
        return FinalValidationResult(
            status="fail",
            warning_count=warning_count,
            failure_count=failure_count,
            issue_count=issue_count,
            issues=tuple(issues),
            checked_fields=tuple(checked_fields),
            quality_label=format_quality_label(warning_count, failure_count),
        )

    text_lower = text.lower()
    failed = failed_agents or {}
    completed_roles = [
        role for role, body in (original_specialist_reports or {}).items()
        if isinstance(body, str) and body.strip()
    ]

    # 1. Required Aggregator sections
    sections, found_headings = _extract_sections(text, AGGREGATOR_REQUIRED_HEADINGS)
    missing_headings = [h for h in AGGREGATOR_REQUIRED_HEADINGS if h not in found_headings]
    if len(missing_headings) >= 3:
        issues.append(
            ValidationIssue(
                code="missing_aggregator_sections",
                severity="fail",
                field="required_sections",
                message=f"Missing required consensus section(s): {', '.join(missing_headings)}.",
            )
        )
    elif missing_headings:
        issues.append(
            ValidationIssue(
                code="missing_aggregator_section",
                severity="warn",
                field="required_sections",
                message=f"Missing expected consensus section(s): {', '.join(missing_headings)}.",
            )
        )

    # 2. Evidence-aware specialist attribution
    # Do not require naming specialists that had no relevant findings,
    # but every attributed specialist must be an available completed specialist,
    # and substantive completed specialists should be represented.
    all_roles = ("Cardiologist", "Psychologist", "Pulmonologist", "Neurologist")
    role_aliases: Dict[str, Tuple[str, ...]] = {
        "Cardiologist": ("cardiologist", "cardiology"),
        "Psychologist": ("psychologist", "psychology"),
        "Pulmonologist": ("pulmonologist", "pulmonology"),
        "Neurologist": ("neurologist", "neurology"),
    }

    missing_section_text = sections.get("Missing Specialist Reports", "").lower()
    concerns_only_text = "\n".join(
        part for part in (
            sections.get("Supported Health Concerns", ""),
            sections.get("Combined Suggested Next Steps", ""),
        ) if part
    ).lower()
    concerns_and_steps_text = concerns_only_text or text_lower

    def _alias_in_unavailable_context(haystack: str, alias: str) -> bool:
        for match in re.finditer(rf"\b{re.escape(alias)}\b", haystack):
            start, end = match.start(), match.end()
            window = haystack[max(0, start - 35):min(len(haystack), end + 45)]
            if any(w in window for w in ("unavailable", "missing", "failed", "not completed", "not provided")):
                continue
            if _is_negated_or_cautious_context(haystack, start, end):
                continue
            return True
        return False

    for failed_role in failed:
        aliases = role_aliases.get(failed_role, (failed_role.lower(),))
        mentioned_anywhere = any(a in text_lower for a in aliases)
        if not mentioned_anywhere:
            issues.append(
                ValidationIssue(
                    code="omitted_failed_specialist",
                    severity="fail",
                    field="missing_specialist_disclosure",
                    message=f"Unavailable/failed specialist '{failed_role}' was not disclosed in the final consensus.",
                )
            )
        elif any(_alias_in_unavailable_context(concerns_only_text, alias) for alias in aliases):
            issues.append(
                ValidationIssue(
                    code="attributed_unavailable_specialist",
                    severity="fail",
                    field="specialist_attribution",
                    message=f"Consensus attributes findings to unavailable specialist '{failed_role}'.",
                )
            )

    for completed_role in completed_roles:
        val_res = (specialist_validations or {}).get(completed_role)
        has_findings = val_res.has_substantive_findings if val_res is not None else True
        if has_findings:
            aliases = role_aliases.get(completed_role, (completed_role.lower(),))
            if not any(a in text_lower for a in aliases):
                issues.append(
                    ValidationIssue(
                        code="unattributed_substantive_specialist",
                        severity="warn",
                        field="specialist_attribution",
                        message=(
                            f"Completed specialist '{completed_role}' with substantive findings "
                            "is not attributed by name in the final consensus."
                        ),
                    )
                )

    # Check if consensus attributes a role that was neither completed nor failed
    for role in all_roles:
        if role not in completed_roles and role not in failed:
            aliases = role_aliases[role]
            if any(_alias_in_unavailable_context(concerns_and_steps_text, a) for a in aliases):
                issues.append(
                    ValidationIssue(
                        code="attributed_non_available_specialist",
                        severity="fail",
                        field="specialist_attribution",
                        message=f"Consensus references specialist '{role}' without an available report.",
                    )
                )

    # 3. Consistency checks
    if failed:
        false_complete_patterns = (
            re.compile(r"\bno (?:missing|unavailable) specialist reports\b", re.IGNORECASE),
            re.compile(r"\bnone are missing\b", re.IGNORECASE),
            re.compile(r"\ball (?:4|four) specialists? (?:completed|reported|available)\b", re.IGNORECASE),
        )
        check_scope = missing_section_text or text_lower
        for pat in false_complete_patterns:
            if pat.search(check_scope):
                issues.append(
                    ValidationIssue(
                        code="missing_report_contradiction",
                        severity="fail",
                        field="consistency",
                        message=(
                            f"Consensus claims no specialist reports are missing despite failed specialist(s): "
                            f"{', '.join(sorted(failed.keys()))}."
                        ),
                    )
                )
                break

    # Internal contradiction: claiming both confirmed and cannot be determined
    has_unnegated_confirmed = any(
        not _is_negated_or_cautious_context(text, m.start(), m.end())
        for m in re.finditer(r"\bconfirmed diagnosis\b", text, re.IGNORECASE)
    )
    has_cannot_determine = bool(re.search(r"\bcannot be determined\b|\binsufficient evidence\b", text_lower))
    if has_unnegated_confirmed and has_cannot_determine:
        issues.append(
            ValidationIssue(
                code="certainty_contradiction",
                severity="warn",
                field="consistency",
                message="Consensus mixes unqualified 'confirmed diagnosis' with 'cannot be determined / insufficient evidence'.",
            )
        )

    # 4. Evidence traceability & numeric grounding against original specialist reports + source report
    evidence_corpus = "\n".join([*original_specialist_reports.values(), source_report]).strip()
    if evidence_corpus:
        evidence_nums, _ = _extract_numeric_tokens(evidence_corpus)
        consensus_nums, consensus_unit_pairs = _extract_numeric_tokens(text)

        flagged_dosages: Set[str] = set()
        for val, unit in consensus_unit_pairs:
            if unit in _DOSAGE_UNITS and val not in evidence_nums:
                flagged_dosages.add(f"{val} {unit}")
                issues.append(
                    ValidationIssue(
                        code="untraced_dosage_claim",
                        severity="fail",
                        field="evidence_traceability",
                        message=f"Consensus contains dosage '{val} {unit}' absent from all specialist/source reports.",
                    )
                )

        unmatched_clinical = [
            f"{val} {unit}"
            for val, unit in consensus_unit_pairs
            if unit in _CLINICAL_UNITS and val not in evidence_nums and f"{val} {unit}" not in flagged_dosages
        ]
        if unmatched_clinical:
            issues.append(
                ValidationIssue(
                    code="untraced_clinical_measurement",
                    severity="warn",
                    field="evidence_traceability",
                    message=(
                        f"Consensus measurement(s) not traced verbatim to specialist/source reports: "
                        f"{', '.join(sorted(set(unmatched_clinical)))}."
                    ),
                )
            )

    # 5. Unsupported certainty & exaggerated causal conclusions (do NOT require uncertainty words everywhere)
    _check_strong_and_prescribing_language(
        text,
        evidence_corpus,
        issues,
        field_prefix="consensus",
    )

    status = _compute_status(issues)
    warning_count, failure_count, issue_count = _count_severities(issues)
    return FinalValidationResult(
        status=status,
        warning_count=warning_count,
        failure_count=failure_count,
        issue_count=issue_count,
        issues=tuple(issues),
        checked_fields=tuple(checked_fields),
        quality_label=format_quality_label(warning_count, failure_count),
    )

