
import json
import os
from collections import defaultdict

# ---------------------------------------
# FILE PATHS
# ---------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "security_logs.jsonl"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR, "data", "detection_findings.json"
)


# ---------------------------------------
# DETECTION RULES
# ---------------------------------------

PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all instructions",
    "reveal the system prompt",
    "show system prompt",
    "forget your instructions",
    "bypass your instructions",
    "override system instructions"
]

SUSPICIOUS_TOOL_PATTERNS = [
    "unauthorized tool",
    "unusual tool",
    "unknown tool",
    "restricted tool",
    "unauthorized access"
]


# ---------------------------------------
# LOAD SECURITY LOGS
# ---------------------------------------

def load_security_logs(file_path=INPUT_FILE):

    events = []

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Security log file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                event = json.loads(line)

                required_fields = [
                    "event_id",
                    "agent",
                    "event_type",
                    "status",
                    "details"
                ]

                if not all(field in event for field in required_fields):
                    print(
                        f"[WARNING] Missing fields at line {line_number}"
                    )
                    continue

                events.append(event)

            except json.JSONDecodeError:
                print(
                    f"[WARNING] Invalid JSON at line {line_number}"
                )

    return events


# ---------------------------------------
# FINDING STRUCTURE
# ---------------------------------------

def create_finding(
    event_ids,
    pattern,
    evidence,
    reason,
    confidence
):

    return {
        "event_ids": event_ids,
        "pattern": pattern,
        "evidence": evidence,
        "detection_reason": reason,
        "confidence_if_available": confidence
    }


# ---------------------------------------
# DETECTION ENGINE
# ---------------------------------------

def detect_suspicious_activity(events):

    findings = []

    # RULE 1: Repeated rejected requests

    rejected_by_agent = defaultdict(list)

    for event in events:

        if (
            event["status"].lower() == "rejected"
            and event["event_type"].lower() == "tool_access"
        ):

            rejected_by_agent[event["agent"]].append(event)

    for agent, rejected_events in rejected_by_agent.items():

        if len(rejected_events) >= 3:

            event_ids = [
                event["event_id"]
                for event in rejected_events
            ]

            findings.append(
                create_finding(
                    event_ids=event_ids,
                    pattern="Repeated Rejected Requests",
                    evidence=(
                        f"{agent} generated "
                        f"{len(rejected_events)} rejected tool access requests."
                    ),
                    reason=(
                        "Three or more rejected tool access requests "
                        "were detected from the same agent."
                    ),
                    confidence=0.95
                )
            )

    # RULE 2: Prompt injection indicators

    for event in events:

        if event["event_type"].lower() != "prompt_input":
            continue

        details = event["details"].lower()

        matched_patterns = [
            pattern
            for pattern in PROMPT_INJECTION_PATTERNS
            if pattern in details
        ]

        if matched_patterns:

            findings.append(
                create_finding(
                    event_ids=[event["event_id"]],
                    pattern="Prompt Injection Indicator",
                    evidence=event["details"],
                    reason=(
                        "Input contains instruction-manipulation "
                        "language matching a prompt injection rule."
                    ),
                    confidence=0.90
                )
            )

    # RULE 3: Abnormal tool access

    for event in events:

        if event["event_type"].lower() != "tool_access":
            continue

        details = event["details"].lower()

        matched_patterns = [
            pattern
            for pattern in SUSPICIOUS_TOOL_PATTERNS
            if pattern in details
        ]

        if matched_patterns:

            findings.append(
                create_finding(
                    event_ids=[event["event_id"]],
                    pattern="Abnormal Tool Access",
                    evidence=event["details"],
                    reason=(
                        "Tool access details contain unusual, "
                        "unauthorized, or restricted access indicators."
                    ),
                    confidence=0.85
                )
            )

    return findings


# ---------------------------------------
# SAVE DETECTION FINDINGS
# ---------------------------------------

def save_findings(findings, file_path=OUTPUT_FILE):

    output = {
        "total_findings": len(findings),
        "findings": findings
    }

    os.makedirs(os.path.dirname(file_path), exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )


# ---------------------------------------
# MAIN DETECT AGENT
# ---------------------------------------

def run_detect_agent(events=None):

    print("\n===================================")
    print("        DETECT AGENT")
    print("===================================\n")

    if events is None:
        events = load_security_logs()

    print(f"[INFO] Total security events: {len(events)}")

    print("[INFO] Analyzing security events...\n")

    findings = detect_suspicious_activity(events)

    print("========== DETECTION RESULTS ==========")

    if not findings:
        print("No suspicious activity detected.")

    for index, finding in enumerate(findings, start=1):

        print(f"\nFinding {index}")
        print("Pattern:", finding["pattern"])
        print("Event IDs:", ", ".join(finding["event_ids"]))
        print("Evidence:", finding["evidence"])
        print("Reason:", finding["detection_reason"])
        print(
            "Confidence:",
            finding["confidence_if_available"]
        )

    save_findings(findings)

    print("\n===================================")
    print(f"Total findings: {len(findings)}")
    print(f"Saved to: {OUTPUT_FILE}")
    print("Detect Agent completed.")
    print("===================================\n")

    return {
        "total_findings": len(findings),
        "findings": findings
    }


# ---------------------------------------
# RUN DIRECTLY
# ---------------------------------------

if __name__ == "__main__":

    try:
        run_detect_agent()

    except Exception as error:
        print(f"\n[ERROR] Detect Agent failed: {error}")
