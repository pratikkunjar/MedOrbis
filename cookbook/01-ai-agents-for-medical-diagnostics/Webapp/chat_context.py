"""Deterministic compact context builder for `/chat` follow-up requests.

Constructs a structured, bounded case context from completed specialist
outputs, the multidisciplinary consensus, failed-agent metadata, validation
status, and bounded source-report evidence without making any LLM calls.

Limitations:
    - Relies on deterministic heading and line matching rather than clinical
      semantic parsing.
    - Long source reports are deterministically excerpted to a fixed character
      and line budget, prioritizing lines with clinical measurements, units,
      and documented section labels.
    - Does not replace full original reports or raw compliance trace logs stored
      in `session_store` for `/download_log/{session_id}`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SPECIALIST_ROLES: Tuple[str, ...] = (
    "Cardiologist",
    "Psychologist",
    "Pulmonologist",
    "Neurologist",
)

ORIGINAL_REPORT_MAX_CHARS = 1200
ORIGINAL_REPORT_MAX_LINES = 18
SPECIALIST_BODY_MAX_CHARS = 1400
CONSENSUS_SUMMARY_MAX_CHARS = 900

CHAT_CONTEXT_LIMITATION_NOTE = (
    "Deterministic extraction bounds long source excerpts and deduplicates repeated lines; "
    "deterministic validation does not guarantee medical accuracy."
)

_SPECIALIST_HEADINGS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "findings",
        (
            "cardiovascular findings",
            "psychological findings",
            "pulmonary findings",
            "neurological findings",
            "findings",
        ),
    ),
    ("interpretations", ("possible interpretations", "interpretations")),
    ("missing", ("missing information",)),
    ("next_steps", ("suggested next steps", "next steps")),
)

_CONSENSUS_HEADINGS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("concerns", ("supported health concerns",)),
    ("disagreements", ("specialist disagreements",)),
    ("missing_reports", ("missing specialist reports",)),
    ("next_steps", ("combined suggested next steps", "suggested next steps")),
    ("summary", ("overall summary",)),
)

_TRACE_BANNER_RE = re.compile(
    r"^---\s*(Cardiologist|Psychologist|Pulmonologist|Neurologist)\s*\([^)]*\)"
    r"(?:\s*\[FAILED\])?\s*---\s*$",
    re.IGNORECASE,
)

_CLINICAL_EVIDENCE_RE = re.compile(
    r"(?:\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*"
    r"(?:mmhg|bpm|mg|mcg|ug|iu|ml|%|mmol/l|g/dl|mg/dl|u/l|l|years?|yrs?|weeks?|days?|months?|hours?|h)"
    r"|\b(?:bp|hr|ecg|ekg|mmse|fev1|fvc|pef|spo2|age|patient|chief complaint|history|"
    r"medications?|labs?|diagnostic|exam|neurological|spirometry|findings?)\b)",
    re.IGNORECASE,
)


def _clean_line(line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return ""
    stripped = re.sub(r"^[\-\*\u2022]+\s+", "", stripped)
    return stripped.strip()


def _normalize_for_dedup(text: str) -> str:
    lowered = re.sub(r"[^a-z0-9./%+\-\s]", " ", text.lower())
    return re.sub(r"\s+", " ", lowered).strip()


def _dedup_lines(lines: Iterable[str]) -> List[str]:
    seen: set[str] = set()
    kept: List[str] = []
    for raw in lines:
        cleaned = _clean_line(raw)
        if not cleaned:
            continue
        key = _normalize_for_dedup(cleaned)
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        kept.append(cleaned)
    return kept


def _truncate_lines_to_budget(lines: Sequence[str], max_chars: int) -> Tuple[List[str], bool]:
    if max_chars <= 0:
        return [], bool(lines)
    selected: List[str] = []
    used = 0
    truncated = False
    for line in lines:
        addition = len(line) + (1 if selected else 0)
        if used + addition > max_chars:
            if not selected:
                selected.append(line[: max(1, max_chars - 3)].rstrip() + "...")
            truncated = True
            break
        selected.append(line)
        used += addition
    return selected, truncated


def _match_heading(
    raw_line: str,
    heading_specs: Tuple[Tuple[str, Tuple[str, ...]], ...],
) -> Tuple[Optional[str], str]:
    stripped = raw_line.strip()
    if not stripped or len(stripped) > 100:
        return None, ""
    cleaned = re.sub(r"^[#>\*\-\s]+", "", stripped)
    cleaned = re.sub(r"^(\d+[\.\)]\s*)", "", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").strip()

    heading_part = cleaned
    inline_rest = ""
    if ":" in cleaned:
        left, right = cleaned.split(":", 1)
        heading_part = left.strip()
        inline_rest = right.strip()

    normalized_heading = re.sub(r"[:\-\s]+$", "", heading_part.lower())
    for key, aliases in heading_specs:
        if normalized_heading in aliases:
            return key, inline_rest
    return None, ""


def _extract_named_sections(
    text: str,
    heading_specs: Tuple[Tuple[str, Tuple[str, ...]], ...],
) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {"_unheaded": []}
    for key, _ in heading_specs:
        sections[key] = []

    current_key = "_unheaded"
    for raw_line in (text or "").splitlines():
        if not raw_line.strip():
            continue
        matched_key, inline_rest = _match_heading(raw_line, heading_specs)
        if matched_key is not None:
            current_key = matched_key
            if inline_rest:
                sections[current_key].append(inline_rest)
            continue
        cleaned = _clean_line(raw_line)
        if cleaned:
            sections[current_key].append(cleaned)
    return sections


def _extract_bounded_original_evidence(
    original_data: str,
    *,
    max_chars: int = ORIGINAL_REPORT_MAX_CHARS,
    max_lines: int = ORIGINAL_REPORT_MAX_LINES,
) -> str:
    raw_lines = [
        line.strip()
        for line in (original_data or "").splitlines()
        if line.strip() and not re.fullmatch(r"[-=_*]{3,}", line.strip())
    ]
    if not raw_lines:
        return "- No original medical report text provided."

    full_joined = "\n".join(raw_lines)
    if len(full_joined) <= max_chars and len(raw_lines) <= max_lines:
        return "\n".join(f"- {line}" for line in raw_lines)

    # Prioritize clinically specific / numeric lines while preserving document order.
    prioritized_indices = [
        idx for idx, line in enumerate(raw_lines) if _CLINICAL_EVIDENCE_RE.search(line)
    ]
    fallback_indices = [
        idx for idx, line in enumerate(raw_lines) if idx not in set(prioritized_indices)
    ]
    candidate_order = prioritized_indices + fallback_indices

    chosen_indices: List[int] = []
    used_chars = 0
    for idx in candidate_order:
        if len(chosen_indices) >= max_lines:
            break
        line = raw_lines[idx]
        line_cost = len(line) + 3  # "- " prefix + newline
        if used_chars + line_cost > max_chars:
            if not chosen_indices:
                chosen_indices.append(idx)
            continue
        chosen_indices.append(idx)
        used_chars += line_cost

    chosen_indices.sort()
    lines_out = [f"- {raw_lines[idx]}" for idx in chosen_indices]
    if len(lines_out) < len(raw_lines):
        lines_out.append(
            f"- [Excerpt truncated deterministically to <= {max_chars} chars / {max_lines} lines; "
            f"{len(raw_lines) - len(chosen_indices)} source line(s) omitted.]"
        )
    return "\n".join(lines_out)


def _format_failed_reason(raw_reason: str) -> str:
    cleaned = re.sub(r"\s+", " ", (raw_reason or "").strip())
    if not cleaned:
        return "analysis failed"
    return cleaned[:160] + ("..." if len(cleaned) > 160 else "")


def _parse_reports_from_traces(traces_text: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Fallback parser if a session entry only provides `traces`."""
    reports: Dict[str, str] = {}
    failed: Dict[str, str] = {}
    current_role: Optional[str] = None
    current_failed = False
    buffer: List[str] = []

    def _flush() -> None:
        if not current_role:
            return
        body = "\n".join(buffer).strip()
        if current_failed:
            failed[current_role] = body or "analysis failed"
        elif body:
            reports[current_role] = body

    for line in (traces_text or "").splitlines():
        match = _TRACE_BANNER_RE.match(line.strip())
        if match:
            _flush()
            current_role = match.group(1).capitalize()
            current_failed = "[failed]" in line.lower()
            buffer = []
            continue
        if current_role is not None:
            buffer.append(line)
    _flush()
    return reports, failed


def build_compact_chat_context(
    *,
    original_data: str,
    original_reports: Dict[str, str],
    consensus: str,
    failed_agents: Optional[Dict[str, str]] = None,
    quality_report: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a compact, evidence-preserving context string for `/chat`."""
    reports = original_reports or {}
    failed = failed_agents or {}

    specialist_blocks: List[str] = []
    missing_items: List[str] = []
    next_step_items: List[str] = []

    for role in SPECIALIST_ROLES:
        if role in failed:
            specialist_blocks.append(
                f"[{role}] FAILED / UNAVAILABLE: {_format_failed_reason(failed[role])}. "
                "Do not speculate for this specialty."
            )
            missing_items.append(f"[{role}] Report unavailable due to specialist failure.")
            continue

        raw_report = (reports.get(role) or "").strip()
        if not raw_report:
            specialist_blocks.append(f"[{role}] UNAVAILABLE: Report not provided.")
            missing_items.append(f"[{role}] Report not provided.")
            continue

        parsed = _extract_named_sections(raw_report, _SPECIALIST_HEADINGS)
        has_structured = any(
            parsed[k] for k in ("findings", "interpretations", "missing", "next_steps")
        )

        if not has_structured:
            unheaded = _dedup_lines(parsed["_unheaded"])
            bounded, _ = _truncate_lines_to_budget(unheaded, SPECIALIST_BODY_MAX_CHARS)
            specialist_blocks.append(f"[{role}] " + " ".join(bounded))
            continue

        role_parts: List[str] = []
        if parsed["findings"]:
            findings_lines = _dedup_lines(parsed["findings"])
            bounded_f, _ = _truncate_lines_to_budget(findings_lines, SPECIALIST_BODY_MAX_CHARS // 2)
            role_parts.append("Findings: " + " ".join(bounded_f))
        if parsed["interpretations"]:
            interp_lines = _dedup_lines(parsed["interpretations"])
            bounded_i, _ = _truncate_lines_to_budget(interp_lines, SPECIALIST_BODY_MAX_CHARS // 2)
            role_parts.append("Interpretations: " + " ".join(bounded_i))
        if parsed["_unheaded"] and not role_parts:
            unheaded = _dedup_lines(parsed["_unheaded"])
            bounded_u, _ = _truncate_lines_to_budget(unheaded, SPECIALIST_BODY_MAX_CHARS)
            role_parts.append(" ".join(bounded_u))

        if role_parts:
            specialist_blocks.append(f"[{role}] " + " | ".join(role_parts))
        else:
            specialist_blocks.append(f"[{role}] No findings or interpretations documented.")

        for line in _dedup_lines(parsed["missing"]):
            missing_items.append(f"[{role}] {line}")
        for line in _dedup_lines(parsed["next_steps"]):
            next_step_items.append(f"[{role}] {line}")

    consensus_sections = _extract_named_sections(consensus or "", _CONSENSUS_HEADINGS)

    disagreements = _dedup_lines(consensus_sections["disagreements"])
    if not disagreements:
        disagreements = ["None documented in consensus."]

    for line in _dedup_lines(consensus_sections["missing_reports"]):
        missing_items.append(f"[Consensus] {line}")
    dedup_missing = _dedup_lines(missing_items) or ["None explicitly noted."]

    for line in _dedup_lines(consensus_sections["next_steps"]):
        next_step_items.append(f"[Consensus] {line}")
    dedup_next_steps = _dedup_lines(next_step_items) or [
        "No specific next steps documented in reports or consensus."
    ]

    summary_lines = _dedup_lines(
        consensus_sections["concerns"]
        + consensus_sections["summary"]
        + consensus_sections["_unheaded"]
    )
    if not summary_lines and consensus.strip():
        summary_lines = _dedup_lines(consensus.splitlines())
    bounded_summary, summary_truncated = _truncate_lines_to_budget(
        summary_lines, CONSENSUS_SUMMARY_MAX_CHARS
    )
    if summary_truncated:
        bounded_summary.append("[Consensus summary truncated deterministically to bound context.]")

    evidence_excerpt = _extract_bounded_original_evidence(original_data)

    q_report = quality_report or {}
    q_status = str(q_report.get("status", "unknown")).upper()
    q_warn = q_report.get("warning_count", 0)
    q_fail = q_report.get("failure_count", 0)
    q_note = str(q_report.get("limitation_note") or CHAT_CONTEXT_LIMITATION_NOTE)

    validation_lines = [
        f"- Quality Check Status: {q_status} (warnings={q_warn}, failures={q_fail})",
        f"- Limitation: {q_note}",
    ]
    if CHAT_CONTEXT_LIMITATION_NOTE not in q_note:
        validation_lines.append(f"- Context Bound Note: {CHAT_CONTEXT_LIMITATION_NOTE}")

    final_val = q_report.get("final_validation") or {}
    for issue in (final_val.get("issues") or [])[:3]:
        msg = issue.get("message")
        sev = issue.get("severity")
        if msg:
            validation_lines.append(f"- Consensus Validation [{sev}]: {msg}")

    sections_out = [
        "DOCUMENTED SOURCE REPORT EVIDENCE (BOUNDED DETERMINISTIC EXCERPT):\n" + evidence_excerpt,
        "SPECIALIST FINDINGS & ATTRIBUTION:\n" + "\n".join(f"- {b}" for b in specialist_blocks),
        "CONSENSUS SUMMARY:\n"
        + ("\n".join(f"- {line}" for line in bounded_summary) if bounded_summary else "- N/A"),
        "SPECIALIST DISAGREEMENTS:\n" + "\n".join(f"- {line}" for line in disagreements),
        "MISSING INFORMATION & UNAVAILABLE SPECIALISTS:\n"
        + "\n".join(f"- {line}" for line in dedup_missing),
        "APPROVED NEXT STEPS (ONLY THOSE ALREADY IN REPORTS/CONSENSUS):\n"
        + "\n".join(f"- {line}" for line in dedup_next_steps),
        "VALIDATION & LIMITATIONS:\n" + "\n".join(validation_lines),
    ]
    return "\n\n".join(sections_out)


def build_compact_chat_context_from_session(context: Dict[str, Any]) -> str:
    """Build compact context from an existing session_store dictionary."""
    original_reports = context.get("original_reports") or {}
    failed_agents = context.get("failed_agents")
    if not original_reports and context.get("traces"):
        parsed_reports, parsed_failed = _parse_reports_from_traces(str(context["traces"]))
        original_reports = parsed_reports
        if failed_agents is None:
            failed_agents = parsed_failed

    return build_compact_chat_context(
        original_data=str(context.get("original_data") or ""),
        original_reports=original_reports,
        consensus=str(context.get("consensus") or ""),
        failed_agents=failed_agents,
        quality_report=context.get("quality_report"),
    )
