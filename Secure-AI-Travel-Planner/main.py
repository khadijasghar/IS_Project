"""
Secure Multi-Agent AI Travel Planner
University of Sargodha - Department of Computer Science

Group Members:
- Muqadas Fatima (BSCS51F24R033): Flight Agent, Report Agent & System Integration
- Nisma Irfan (BSCS51F24R016): Ingest Agent, Weather Agent
- Ruhma Fatima (BSCS51F24R012): Hotel Agent, Detect Agent
- Khadija Asghar (BSCS51F24R019): Budget Agent, Classify Agent, Itinerary Agent

Original teammate agent modules are imported and called without modification.

Khadija's Budget Agent and Classify Agent are AI-secured (Groq via ai_guard.py):
AI output is advisory only and always validated; rule-based results stay final.
"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

import ingest_agent
from flight_agent import search_flights          # Muqadas Fatima
from weather_agent import weather_agent_node     # Nisma Irfan
from hotel_agent import search_hotels            # Ruhma Fatima
from detect_agent import run_detect_agent        # Ruhma Fatima
from budget_agent import budget_agent            # Khadija Asghar
from itinerary_agent import itinerary_agent      # Khadija Asghar
from classify_agent import classify_agent        # Khadija Asghar
from report_agent import report_agent            # Muqadas Fatima

load_dotenv()

# Set AI_AGENTS_ENABLED=false in .env to run Khadija's agents rule-based only.
USE_AI = os.getenv("AI_AGENTS_ENABLED", "true").strip().lower() not in (
    "0", "false", "no", "off"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _friendly(value):
    """Convert None/bool to clear messages for display (keeps structure simple)."""
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, list):
        return [_friendly(v) for v in value]
    if isinstance(value, dict):
        return {k: _friendly(v) for k, v in value.items()}
    return value


def save_json(filename, data):
    """Save agent output dictionary as a formatted JSON file inside data/."""
    path = DATA_DIR / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(_friendly(data), f, indent=4, ensure_ascii=False, default=str)
    print(f"[SAVED] {path}")


def display(title, data):
    """Print structured JSON output cleanly in the console."""
    print("\n" + "=" * 58)
    print(title)
    print("=" * 58)
    print(json.dumps(_friendly(data), indent=4, ensure_ascii=False, default=str))


def safe_log(function_name, request_id, actor, details):
    """Safely record agent actions and tool responses via Nisma's Ingest Agent."""
    function = getattr(ingest_agent, function_name, None)
    if callable(function):
        try:
            function(request_id, actor, details)
        except Exception as exc:
            print(f"[LOG WARNING] {actor}: {exc}")


def ai_status_line(result, key):
    """Short, injection-safe AI status string for the audit log (no AI text)."""
    block = result.get(key) if isinstance(result, dict) else None
    if isinstance(block, dict):
        return str(block.get("ai_status", block.get("source", "n/a")))[:60]
    return "n/a"


def validate_request(destination, check_in, check_out, budget):
    """Phase 1.2 Input Security Guardrail: validate fields, dates, and positive budget."""
    errors = []
    if not destination:
        errors.append("Destination is required.")
    try:
        start = datetime.strptime(check_in, "%Y-%m-%d").date()
        end = datetime.strptime(check_out, "%Y-%m-%d").date()
        if end <= start:
            errors.append("Check-out date must be after check-in date.")
    except (TypeError, ValueError):
        errors.append("Dates must use YYYY-MM-DD format.")
    try:
        if float(budget) <= 0:
            errors.append("Budget must be greater than zero.")
    except (TypeError, ValueError):
        errors.append("Budget must be a positive number.")
    return errors


def run_travel_workflow(email):
    """Execute Phases 1 to 7 of the main travel-planning pipeline."""
    print("\n========== PHASE 1: USER TRAVEL REQUEST ==========")
    request_id = str(uuid.uuid4())

    origin = input("Departure city or IATA code (default ISB): ").strip() or "ISB"
    destination = input("Destination city or IATA code: ").strip()
    check_in = input("Check-in / Departure date (YYYY-MM-DD): ").strip()
    check_out = input("Check-out / Return date (YYYY-MM-DD): ").strip()

    while True:
        try:
            user_budget = float(input("Total budget (PKR): ").replace(",", "").strip())
            if user_budget > 0:
                break
        except ValueError:
            pass
        print("Enter a valid positive budget.")

    preference_text = input("Hotel preferences (comma-separated, optional): ").strip()
    preferences = [x.strip() for x in preference_text.split(",") if x.strip()]

    other_costs_text = input(
        "Other costs (optional, e.g. Meals=5000,Transport=3000): "
    ).strip()
    other_costs = []
    for item in other_costs_text.split(","):
        if "=" in item:
            label, amount = item.split("=", 1)
            amt_text = amount.strip()
            if amt_text and not any(
                amt_text.upper().startswith(prefix)
                for prefix in ("PKR", "RS", "USD", "US$", "EUR", "GBP", "$")
            ):
                amt_text = f"PKR {amt_text}"
            other_costs.append({
                "description": label.strip(),
                "amount": amt_text
            })

    errors = validate_request(destination, check_in, check_out, user_budget)
    if errors:
        print("\n[INPUT REJECTED]")
        for error in errors:
            print("-", error)
        safe_log("log_output_validation", request_id, "Input Guardrail",
                 {"valid": False, "errors": errors})
        return request_id

    nights = (
        datetime.strptime(check_out, "%Y-%m-%d").date()
        - datetime.strptime(check_in, "%Y-%m-%d").date()
    ).days

    request_data = {
        "request_id": request_id,
        "user": email,
        "origin": origin,
        "destination": destination,
        "check_in": check_in,
        "check_out": check_out,
        "trip_nights": nights,
        "budget": user_budget,
        "currency": "PKR",
        "preferences": preferences
    }
    ingest_agent.log_user_request(request_id, email, request_data)

    # PHASE 2: MUQADAS FATIMA (BSCS51F24R033) — FLIGHT AGENT
    print("\n========== PHASE 2: MUQADAS FATIMA - FLIGHT AGENT ==========")
    safe_log("log_agent_call", request_id, "Flight Agent (Muqadas Fatima)",
             {"action": "flight_search", "origin": origin, "destination": destination})
    try:
        flight_result = search_flights(
            destination=destination,
            check_in=check_in,
            check_out=check_out,
            origin=origin
        )
        flight_status = "error" if flight_result.get("error") else "success"
        safe_log("log_tool_response", request_id, "Flight Agent (Muqadas Fatima)",
                 {"status": flight_status, "flights_found": flight_result.get("total_flights_found", 0)})
    except Exception as exc:
        flight_result = {"flights": [], "error": str(exc), "price_verified": False}
        safe_log("log_tool_response", request_id, "Flight Agent (Muqadas Fatima)",
                 {"status": "error", "message": str(exc)})
    save_json("flight_result.json", flight_result)
    display("MUQADAS FATIMA - FLIGHT AGENT OUTPUT", flight_result)
        # PHASE 3: RUHMA FATIMA — HOTEL AGENT
    print("\n========== PHASE 3: RUHMA FATIMA - HOTEL AGENT ==========")
    safe_log("log_agent_call", request_id, "Hotel Agent",
             {"action": "hotel_search", "destination": destination})
    try:
        hotel_result = search_hotels(
            destination=destination,
            check_in=check_in,
            check_out=check_out,
            preferences=preferences
        )
        safe_log("log_tool_response", request_id, "Hotel Agent",
                 {"status": "success"})
    except Exception as exc:
        hotel_result = {"hotel": [], "error": str(exc)}
        safe_log("log_tool_response", request_id, "Hotel Agent",
                 {"status": "error", "message": str(exc)})
    save_json("hotel_result.json", hotel_result)
    display("HOTEL AGENT OUTPUT", hotel_result)

    # PHASE 4: NISMA IRFAN — WEATHER AGENT
    print("\n========== PHASE 4: NISMA IRFAN - WEATHER AGENT ==========")
    safe_log("log_agent_call", request_id, "Weather Agent",
             {"action": "weather_analysis", "destination": destination})
    try:
        weather_result = weather_agent_node({
            "request": {
                "destination": destination,
                "days": nights,
                "start_date": check_in,
                "end_date": check_out
            },
            "agent_notes": []
        })
        safe_log("log_tool_response", request_id, "Weather Agent",
                 {"status": "success"})
    except Exception as exc:
        weather_result = {"agent_notes": [], "error": str(exc)}
        safe_log("log_tool_response", request_id, "Weather Agent",
                 {"status": "error", "message": str(exc)})
    save_json("weather_result.json", weather_result)
    display("WEATHER AGENT OUTPUT", weather_result)

    # PHASE 5: KHADIJA ASGHAR — BUDGET AGENT
    print("\n========== PHASE 5: KHADIJA ASGHAR - BUDGET AGENT ==========")
    safe_log("log_agent_call", request_id, "Budget Agent",
             {"action": "budget_analysis", "currency": "PKR"})
    try:
        budget_result = budget_agent(
            user_budget=user_budget,
            flight_result=flight_result,
            hotel_result=hotel_result,
            trip_nights=nights,
            other_planned_costs=other_costs,
            preferred_currency="PKR",
            use_ai=USE_AI
        )
        # Fallback to rule-based is a normal outcome, so it is logged as
        # "success" (an "error" status would look like a rejected tool call
        # to the Detect Agent).
        safe_log("log_tool_response", request_id, "Budget Agent",
                 {"status": "success",
                  "ai_advice": ai_status_line(budget_result, "ai_advice")})
    except Exception as exc:
        budget_result = {"error": str(exc)}
        safe_log("log_tool_response", request_id, "Budget Agent",
                 {"status": "error", "message": str(exc)})
    save_json("budget_result.json", budget_result)
    display("BUDGET AGENT OUTPUT", budget_result)

    # PHASE 6: KHADIJA ASGHAR — ITINERARY AGENT
    print("\n========== PHASE 6: KHADIJA ASGHAR - ITINERARY AGENT ==========")
    safe_log("log_agent_call", request_id, "Itinerary Agent",
             {"action": "itinerary_synthesis", "destination": destination})
    try:
        itinerary_result = itinerary_agent(
            destination=destination,
            check_in=check_in,
            check_out=check_out,
            flight_result=flight_result,
            hotel_result=hotel_result,
            weather_result=weather_result,
            budget_result=budget_result,
            preferences=preferences,
            use_ai=USE_AI
        )
        safe_log("log_tool_response", request_id, "Itinerary Agent",
                 {"status": "success"})
    except Exception as exc:
        itinerary_result = {"error": str(exc)}
        safe_log("log_tool_response", request_id, "Itinerary Agent",
                 {"status": "error", "message": str(exc)})
    save_json("itinerary_result.json", itinerary_result)

    # PHASE 7: OUTPUT GUARDRAILS & FINAL TRAVEL SUMMARY
    summary = {
        "request_id": request_id,
        "origin": origin,
        "destination": destination,
        "check_in": check_in,
        "check_out": check_out,
        "trip_nights": nights,
        "budget_pkr": user_budget,
        "preferences": preferences,
        "flight_result": flight_result,
        "hotel_result": hotel_result,
        "weather_result": weather_result,
        "budget_result": budget_result,
        "itinerary_result": itinerary_result,
        "status": "Full multi-agent travel planning workflow finished"
    }

    output_valid = (
        isinstance(budget_result, dict)
        and "error" not in budget_result
        and isinstance(itinerary_result, dict)
        and "error" not in itinerary_result
    )
    safe_log("log_output_validation", request_id, "Travel Output Guardrail",
             {"valid": output_valid,
              "note": "Validated complete multi-agent travel plan."})
    save_json("travel_summary.json", summary)
    display("PHASE 7: FINAL VALIDATED TRAVEL PLAN", summary)
    return request_id


def adapt_events_for_detect(valid_events):
    """Translate Ingest Agent event fields into Detect Agent's expected schema."""
    adapted = []
    if not isinstance(valid_events, list):
        return adapted

    for index, event in enumerate(valid_events, start=1):
        if not isinstance(event, dict):
            continue
        details = event.get("details", {})
        if not isinstance(details, dict):
            details = {"message": str(details)}

        event_type = str(event.get("event_type", "")).lower()
        if event_type == "user_request":
            detect_type, status = "prompt_input", "accepted"
        elif event_type == "security_gateway":
            detect_type = "tool_access"
            status = "accepted" if details.get("allowed") is True else "rejected"
        else:
            detect_type = "tool_access"
            status = "rejected" if str(details.get("status", "")).lower() == "error" else "accepted"

        adapted.append({
            "event_id": f"{event.get('request_id', 'UNKNOWN')}-{index}",
            "agent": str(event.get("actor", "unknown")),
            "event_type": detect_type,
            "status": status,
            "details": json.dumps(details, ensure_ascii=False, default=str),
            "timestamp": event.get("timestamp")
        })
    return adapted


def run_security_workflow(request_id=None):
    """Execute Phases 8 to 11 of the parallel cybersecurity monitoring pipeline."""
    # PHASE 8: NISMA IRFAN — INGEST AGENT
    print("\n========== PHASE 8: NISMA IRFAN - INGEST AGENT ==========")
    valid_events = ingest_agent.ingest_agent()
    if not isinstance(valid_events, list):
        valid_events = []
    print(f"[INFO] Ingest Agent returned {len(valid_events)} valid events.")

    monitor = getattr(ingest_agent, "security_monitor", None)
    if request_id and callable(monitor):
        try:
            monitor(valid_events, request_id)
        except Exception as exc:
            print(f"[SECURITY MONITOR WARNING] {exc}")

    detect_events = adapt_events_for_detect(valid_events)

    # PHASE 9: RUHMA FATIMA — DETECT AGENT
    print("\n========== PHASE 9: RUHMA FATIMA - DETECT AGENT ==========")
    detection_result = run_detect_agent(events=detect_events)
    save_json("detection_findings.json", detection_result)
    display("DETECT AGENT OUTPUT", detection_result)

    # PHASE 10: KHADIJA ASGHAR — CLASSIFY AGENT
    print("\n========== PHASE 10: KHADIJA ASGHAR - CLASSIFY AGENT ==========")
    classification_result = classify_agent(
        detection_result,
        request_id=request_id,
        use_ai=USE_AI
    )
    flagged = classification_result.get("incidents_needing_human_review", 0)
    if flagged:
        print(f"[REVIEW] {flagged} incident(s) flagged for human review.")
    if classification_result.get("requires_immediate_escalation"):
        print("[ESCALATION] Critical incident detected; escalate immediately.")
    save_json("classified_incidents.json", classification_result)
    display("CLASSIFY AGENT OUTPUT", classification_result)

    # PHASE 11: MUQADAS FATIMA (BSCS51F24R033) — REPORT AGENT
    print("\n========== PHASE 11: MUQADAS FATIMA - REPORT AGENT ==========")
    incident_report = report_agent(
        classification_result=classification_result,
        valid_events=valid_events,
        request_id=request_id
    )
    save_json("security_incident_report.json", incident_report)
    display("MUQADAS FATIMA - SECURITY INCIDENT REPORT", incident_report)

    return detection_result, classification_result, incident_report


def main():
    """Main entry point orchestrating Gateway, Travel Workflow, and Security Pipeline."""
    print("\n" + "=" * 60)
    print("       SECURE MULTI-AGENT AI TRAVEL PLANNER")
    print("  Integrated by: Muqadas Fatima (BSCS51F24R033)")
    print("=" * 60)

    if USE_AI and os.getenv("GROQ_API_KEY", "").strip():
        print("[AI] Groq enabled for Budget Agent and Classify Agent.")
    else:
        print("[AI] Groq not active - Budget/Classify run rule-based only.")

    print("\n========== SECURITY GATEWAY / LOGIN ==========")
    login_success, email, login_request_id = ingest_agent.login()

    travel_request_id = None
    if login_success:
        print("\n[ACCESS GRANTED]")
        travel_request_id = run_travel_workflow(email)
    else:
        print("\n[ACCESS DENIED] Travel planning will not run.")

    try:
        run_security_workflow(travel_request_id or login_request_id)
    except Exception as exc:
        print(f"\n[SECURITY WORKFLOW ERROR] {type(exc).__name__}: {exc}")

    print("\n========== SYSTEM FINISHED ==========")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOPPED] Program interrupted by user.")
    except Exception as exc:
        print(f"\n[SYSTEM ERROR] {type(exc).__name__}: {exc}")