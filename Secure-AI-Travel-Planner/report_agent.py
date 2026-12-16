"""
Muqadas Fatima (BSCS51F24R033) - Security Incident Report Agent (Phase 11)
University of Sargodha - Department of Computer Science

Consumes ClassifiedIncidents from Khadija's Classify Agent and correlates
them with validated security events from Nisma's Ingest Agent.

CIA Triad Security Controls Implemented:
- Confidentiality: Masks user email PII (e.g., n***@gmail.com) and processes logs locally.
- Integrity: Computes a cryptographic SHA-256 report_integrity_hash for tamper detection.
- Availability & Governance: Report-only mode (no autonomous blocking).
"""

import hashlib
import json
import re
from datetime import datetime, timezone

EMAIL_PATTERN = re.compile(r"\b([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")

def _mask_pii(value):
    """Confidentiality Control: Mask email addresses inside reports to minimize PII exposure."""
    if isinstance(value, str):
        return EMAIL_PATTERN.sub(r"\1***\3", value)
    if isinstance(value, list):
        return [_mask_pii(item) for item in value]
    if isinstance(value, dict):
        return {k: _mask_pii(v) for k, v in value.items()}
    return value

def _compute_integrity_hash(report_payload):
    """Integrity Control: Generate a SHA-256 cryptographic hash of the report contents."""
    canonical = json.dumps(report_payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def _validate_classification_result(classification_result):
    """Validate input coming from Khadija's Classify Agent."""
    if not isinstance(classification_result, dict):
        raise ValueError("Invalid Classify Agent output: expected a dictionary.")
    if "classified_incidents" not in classification_result:
        raise ValueError("Classify Agent output is missing 'classified_incidents'.")
    incidents = classification_result["classified_incidents"]
    if not isinstance(incidents, list):
        raise ValueError("'classified_incidents' must be a list.")
    return incidents

def _correlate_event_trace(event_ids, valid_events):
    """Match incident event_ids against Nisma's validated event stream for full traceability."""
    if not isinstance(valid_events, list) or not event_ids:
        return []

    target_ids = {str(eid) for eid in event_ids}
    matched_trace = []

    for index, event in enumerate(valid_events, start=1):
        if not isinstance(event, dict):
            continue
        req_id = event.get("request_id", "UNKNOWN")
        constructed_id = f"{req_id}-{index}"
        raw_id = str(event.get("event_id", constructed_id))

        if constructed_id in target_ids or raw_id in target_ids:
            matched_trace.append({
                "event_id": constructed_id,
                "timestamp": event.get("timestamp"),
                "actor": _mask_pii(event.get("actor", "unknown")),
                "event_type": event.get("event_type", "unknown"),
                "details": _mask_pii(event.get("details", {})),
            })

    return matched_trace

def _determine_overall_posture(severity_summary, total_incidents):
    """Determine overall security posture without performing autonomous blocking."""
    if total_incidents == 0:
        return "NORMAL - No security threats detected."
    if severity_summary.get("Critical", 0) > 0:
        return "CRITICAL ALERT - Immediate administrator review required."
    if severity_summary.get("High", 0) > 0:
        return "HIGH RISK - Prompt security investigation recommended."
    if severity_summary.get("Medium", 0) > 0:
        return "ELEVATED - Review flagged access or validation anomalies."
    return "LOW RISK - Minor anomalies logged for routine audit."

def report_agent(classification_result, valid_events=None, request_id=None):
    """
    Generate a tamper-evident, PII-masked SecurityIncidentReport.
    Author: Muqadas Fatima (BSCS51F24R033)
    """
    incidents = _validate_classification_result(classification_result)

    effective_request_id = (
        request_id
        or classification_result.get("request_id")
        or "UNSPECIFIED-REQUEST"
    )

    severity_summary = classification_result.get(
        "severity_summary",
        {"Low": 0, "Medium": 0, "High": 0, "Critical": 0},
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    compiled_entries = []

    for inc in incidents:
        if not isinstance(inc, dict):
            continue

        event_ids = inc.get("event_ids", [])
        trace = _correlate_event_trace(event_ids, valid_events)
        affected_components = sorted(
            {item.get("actor", "unknown") for item in trace if item.get("actor")}
        ) or ["Security Gateway / Agent Pipeline"]

        compiled_entries.append({
            "incident_id": inc.get("incident_id", "UNKNOWN-INC"),
            "category": inc.get("category", "Uncategorized"),
            "severity": inc.get("severity", "Low"),
            "affected_components": affected_components,
            "detection_pattern": inc.get("source_detection_pattern"),
            "detection_reason": _mask_pii(inc.get("detection_reason")),
            "evidence": _mask_pii(inc.get("evidence")),
            "confidence": inc.get("confidence_if_available"),
            "event_ids": event_ids,
            "correlated_event_sequence": trace,
            "recommended_response": inc.get(
                "recommended_follow_up",
                "Review logs and verify component behavior.",
            ),
        })

    overall_status = _determine_overall_posture(
        severity_summary, len(compiled_entries)
    )

    report = {
        "agent": "Report Agent",
        "author": "Muqadas Fatima (BSCS51F24R033)",
        "report_id": f"RPT-{effective_request_id}",
        "generated_at_utc": generated_at,
        "request_id": effective_request_id,
        "overall_security_status": overall_status,
        "total_events_analyzed": len(valid_events) if isinstance(valid_events, list) else 0,
        "total_incidents_reported": len(compiled_entries),
        "severity_breakdown": severity_summary,
        "incident_reports": compiled_entries,
        "cia_security_controls": {
            "confidentiality": "PII email masking enabled; local-only log processing.",
            "integrity": "SHA-256 cryptographic digest attached for tamper detection.",
            "availability": "Report-only governance prevents autonomous denial-of-service.",
        },
        "governance_notice": (
            "Report-only mode active: preventive blocking is enforced strictly by the "
            "Security Gateway. This report provides evidence-backed recommendations for review."
        ),
    }

    # Attach cryptographic SHA-256 seal over the entire report
    report["report_integrity_hash_sha256"] = _compute_integrity_hash(report)

    print("\n========== MUQADAS FATIMA - REPORT AGENT ==========")
    print(json.dumps(report, indent=4, ensure_ascii=False, default=str))

    return report

if __name__ == "__main__":
    print("Report Agent module by Muqadas Fatima. Run through main.py or call report_agent().")
