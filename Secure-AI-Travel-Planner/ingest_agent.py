



import json
import os
import re
import hashlib
import uuid

from pathlib import Path
from datetime import datetime, timezone, timedelta

from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


# =========================================
# 1. CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR / "logs" / "security_logs.jsonl"
LOCK_FILE = BASE_DIR / "logs" / "account_locks.json"
VALIDATED_FILE = BASE_DIR / "logs" / "validated_events.json"

MAX_ATTEMPTS = 3
LOCK_TIME = 5

EVENT_CATEGORIES = {
    "security_gateway",
    "user_request",
    "agent_call",
    "tool_response",
    "output_validation"
}


# =========================================
# 2. DEMO USERS
# =========================================

USERS = {
    "nisma@gmail.com": "secret123",
    "user@gmail.com": "pass456"
}


# =========================================
# 3. VALIDATED EVENT SCHEMA
# =========================================

class ValidatedSecurityEvent(BaseModel):

    request_id: str
    timestamp: datetime
    event_type: str
    actor: str
    details: dict


# =========================================
# 4. ACCOUNT LOCK MANAGEMENT
# =========================================

def load_locks():

    if LOCK_FILE.exists():

        with open(LOCK_FILE, "r") as file:
            return json.load(file)

    return {}


def save_locks(data):

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(LOCK_FILE, "w") as file:
        json.dump(data, file, indent=4)


# =========================================
# 5. LOG INTEGRITY VERIFICATION
# =========================================

def verify_logs():

    if not LOG_FILE.exists():
        return True

    previous_hash = "0"

    with open(LOG_FILE, "r") as file:

        for line in file:

            if not line.strip():
                continue

            try:

                event = json.loads(line)

                saved_hash = event.pop("event_hash")

                if event["previous_hash"] != previous_hash:
                    return False

                calculated_hash = hashlib.sha256(
                    json.dumps(
                        event,
                        sort_keys=True
                    ).encode()
                ).hexdigest()

                if saved_hash != calculated_hash:
                    return False

                previous_hash = saved_hash

            except Exception:
                return False

    return True


# =========================================
# 6. RAW EVENT LOGGER
# =========================================

def log_event(request_id, event_type, actor, details):

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    if not verify_logs():
        print("WARNING: Cannot write to tampered log file!")
        return False

    previous_hash = "0"

    if LOG_FILE.exists() and LOG_FILE.stat().st_size > 0:

        last_event = None
        with open(LOG_FILE, "r") as file:

            for line in file:
                if line.strip():
                    last_event = json.loads(line)

        if last_event is not None:
            previous_hash = last_event["event_hash"]

    event = {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "actor": actor,
        "details": details,
        "previous_hash": previous_hash
    }

    event_hash = hashlib.sha256(
        json.dumps(event, sort_keys=True).encode()
    ).hexdigest()

    event["event_hash"] = event_hash

    with open(LOG_FILE, "a") as file:
        file.write(json.dumps(event) + "\n")

    return True


# =========================================
# 7. EVENT LOGGING HELPERS
# =========================================

def log_user_request(request_id, actor, details):

    log_event(
        request_id,
        "user_request",
        actor,
        details
    )


def log_agent_call(request_id, actor, details):

    log_event(
        request_id,
        "agent_call",
        actor,
        details
    )


def log_tool_response(request_id, actor, details):

    log_event(
        request_id,
        "tool_response",
        actor,
        details
    )


def log_output_validation(request_id, actor, details):

    log_event(
        request_id,
        "output_validation",
        actor,
        details
    )


# =========================================
# 8. EMAIL VALIDATION
# =========================================

def valid_email(email):

    pattern = r"^[A-Za-z0-9._%+-]+@gmail\.com$"

    return re.match(pattern, email) is not None


# =========================================
# 9. SECURITY GATEWAY / LOGIN
# =========================================

def login():

    if not verify_logs():

        print("SECURITY ALERT: Logs have been modified!")
        print("Login denied.")

        return False, None, None

    locks = load_locks()

    # Unique ID for this complete login session
    request_id = str(uuid.uuid4())

    while True:

        email = input("\nEnter Gmail: ").strip().lower()

        if not valid_email(email):

            print("Invalid Gmail format!")
            continue

        log_user_request(
            request_id,
            email,
            {"action": "login_request"}
        )

        # Check account lock
        user_lock = locks.get(email, {})
        lock_until = user_lock.get("locked_until")

        if lock_until:

            lock_time = datetime.fromisoformat(lock_until)

            if datetime.now(timezone.utc) < lock_time:

                print("\nACCOUNT LOCKED!")
                print("Try again after 5 minutes.")

                log_event(
                    request_id,
                    "security_gateway",
                    email,
                    {
                        "allowed": False,
                        "reason": "Account is locked"
                    }
                )

                return False, email, request_id

            else:

                locks.pop(email, None)
                save_locks(locks)

        password = input("Enter Password: ").strip()

        # Successful login
        if email in USERS and USERS[email] == password:

            locks.pop(email, None)
            save_locks(locks)

            log_event(
                request_id,
                "security_gateway",
                email,
                {
                    "allowed": True,
                    "reason": "Login successful"
                }
            )

            print("\nLogin successful!")
            print("Welcome:", email)

            return True, email, request_id

        # Failed login
        failed_attempts = locks.get(
            email, {}
        ).get("failed_attempts", 0)

        failed_attempts += 1

        print("\nWrong Gmail or Password!")

        log_event(
            request_id,
            "security_gateway",
            email,
            {
                "allowed": False,
                "reason": "Invalid credentials",
                "failed_attempts": failed_attempts
            }
        )

        if failed_attempts >= MAX_ATTEMPTS:

            lock_until = (
                datetime.now(timezone.utc)
                + timedelta(minutes=LOCK_TIME)
            )

            locks[email] = {
                "failed_attempts": failed_attempts,
                "locked_until": lock_until.isoformat()
            }

            save_locks(locks)

            log_event(
                request_id,
                "security_gateway",
                email,
                {
                    "allowed": False,
                    "reason": "Account blocked"
                }
            )

            print("\nACCOUNT BLOCKED!")
            print("Too many failed attempts.")

            return False, email, request_id

        else:

            locks[email] = {
                "failed_attempts": failed_attempts
            }

            save_locks(locks)

            print(
                "Remaining attempts:",
                MAX_ATTEMPTS - failed_attempts
            )


# =========================================
# 10. EVENT CATEGORY NORMALIZATION
# =========================================

def normalize_event_type(event_type):

    event_type = (
        event_type.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

    aliases = {
        "gateway": "security_gateway",
        "request": "user_request",
        "agent": "agent_call",
        "tool": "tool_response",
        "validation": "output_validation"
    }

    return aliases.get(event_type, event_type)


# =========================================
# 11. INGEST AGENT
# =========================================

def ingest_agent():

    print("\n--- Security Ingest Agent ---")

    valid_events = []
    flagged_events = []

    if not LOG_FILE.exists():

        print("No raw security events found.")
        return valid_events

    if not verify_logs():

        print("WARNING: Log tampering detected!")
        return valid_events

    with open(LOG_FILE, "r") as file:

        for line_number, line in enumerate(file, start=1):

            try:

                raw_event = json.loads(line)

                # Support old log format
                if "event_type" not in raw_event:

                    raw_event = {
                        "request_id": f"LEGACY-{line_number}",
                        "timestamp": raw_event.get("timestamp"),
                        "event_type": "security_gateway",
                        "actor": raw_event.get("user_id", "unknown"),
                        "details": {
                            "allowed": raw_event.get("allowed"),
                            "reason": raw_event.get("reason")
                        }
                    }

                # Normalize event category
                event_type = normalize_event_type(
                    raw_event.get("event_type", "")
                )

                if event_type not in EVENT_CATEGORIES:
                    raise ValueError("Unknown event category")

                # Normalize timestamp to UTC
                timestamp = datetime.fromisoformat(
                    raw_event["timestamp"].replace("Z", "+00:00")
                )

                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(
                        tzinfo=timezone.utc
                    )

                timestamp = timestamp.astimezone(timezone.utc)

                # Validate schema
                validated = ValidatedSecurityEvent(
                    request_id=raw_event.get("request_id"),
                    timestamp=timestamp,
                    event_type=event_type,
                    actor=raw_event.get("actor"),
                    details=raw_event.get("details")
                )

                valid_events.append(
                    validated.model_dump(mode="json")
                )

            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                ValidationError
            ) as error:

                flagged_events.append({
                    "line": line_number,
                    "reason": str(error)
                })

    # Save validated events
    VALIDATED_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(VALIDATED_FILE, "w") as file:

        json.dump(
            valid_events,
            file,
            indent=4
        )

    print("Total Raw Events:", len(valid_events) + len(flagged_events))
    print("Valid Events:", len(valid_events))
    print("Flagged Events:", len(flagged_events))

    if flagged_events:

        print("\nFlagged Records:")

        for event in flagged_events:
            print(event)

    print("\nValidated events ready for Detect Agent.")

    return valid_events


# =========================================
# 12. DEMO TRAVEL AGENTS
# =========================================

def travel_planner(email):

    print("\n===== TRAVEL PLANNER =====")

    request_id = str(uuid.uuid4())

    destination = input("Enter destination: ").strip()

    if not destination:

        print("Destination cannot be empty.")

        log_output_validation(
            request_id,
            "Output Validator",
            {
                "valid": False,
                "reason": "Empty destination"
            }
        )

        return

    log_user_request(
        request_id,
        email,
        {
            "action": "travel_request",
            "destination": destination
        }
    )

    agents = [
        "Flight Agent",
        "Hotel Agent",
        "Weather Agent",
        "Budget Agent"
    ]

    for agent in agents:

        log_agent_call(
            request_id,
            agent,
            {
                "action": "agent_started",
                "destination": destination
            }
        )

        print("\n", agent, "is working...")

        log_tool_response(
            request_id,
            agent + " Tool",
            {
                "status": "success",
                "message": "Demo response generated",
                "destination": destination
            }
        )

        print(agent, "completed.")

    # Output validation
    log_output_validation(
        request_id,
        "Output Validator",
        {
            "valid": True,
            "destination": destination
        }
    )

    print("\nTravel request processed successfully!")
    print("Destination:", destination)


# =========================================
# 13. DETECT AGENT / SECURITY MONITOR
# =========================================

def security_monitor(valid_events, current_request_id):

    print("\n--- Security Monitoring Agent ---")

    failed_users = {}

    for event in valid_events:

        # Ignore all previous login sessions
        if event["request_id"] != current_request_id:
            continue

        if event["event_type"] != "security_gateway":
            continue

        details = event["details"]

        if details.get("allowed") is False:

            email = event["actor"]

            failed_users[email] = (
                failed_users.get(email, 0) + 1
            )

    suspicious_found = False

    for email, attempts in failed_users.items():

        if attempts >= MAX_ATTEMPTS:

            suspicious_found = True

            print("\nSUSPICIOUS ACTIVITY DETECTED!")
            print("User:", email)
            print("Failed events:", attempts)

            api_key = os.getenv("GROQ_API_KEY", "").strip()

            if api_key:

                try:

                    llm = ChatGroq(
                        model="openai/gpt-oss-120b",
                        temperature=0,
                        api_key=api_key
                    )

                    response = llm.invoke(
                        f"""
                        Analyze these current login session events:

                        User: {email}
                        Failed attempts: {attempts}
                        Request ID: {current_request_id}

                        Rules:
                        1. Use only the information provided.
                        2. Never invent IP addresses, locations or devices.
                        3. Separate observed facts from possible threats.
                        4. Give a short risk assessment.
                        5. Suggest practical security actions.
                        6. AI must not make authentication decisions.
                        """
                    )

                    print("\nAI Security Analysis:")
                    print(response.content)

                except Exception as error:

                    print("AI analysis unavailable:", error)

            else:

                print("Groq API key not found.")

    if not suspicious_found:

        print("No suspicious activity detected in current login session.")


# =========================================
# 14. MAIN PROGRAM
# =========================================

if __name__ == "__main__":

    print("===== SECURE MULTI-AGENT TRAVEL PLANNER =====")

    result, email, current_request_id = login()

    if result:

        print("\nAccess Granted!")

        travel_planner(email)

    else:

        print("\nAccess Denied!")

    # Ingest Agent processes raw events
    validated_events = ingest_agent()

    # Detect Agent checks only current login session
    if current_request_id:

        security_monitor(
            validated_events,
            current_request_id
        )


