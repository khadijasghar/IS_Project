"""
Secure Multi-Agent AI Travel Planner - Web Frontend (Flask)
University of Sargodha - Department of Computer Science

Clean, executive multi-page web interface with full city names,
step-by-step web navigation, and zero modifications to backend logic.
Run: python web_app.py
"""

import io
import json
import os
import secrets
import sys
import threading
import uuid
import webbrowser
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template_string,
    request,
    session,
    url_for,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import ingest_agent
import main as backend
from budget_agent import budget_agent
from classify_agent import classify_agent
from detect_agent import run_detect_agent
from flight_agent import CITY_TO_IATA, search_flights
from hotel_agent import search_hotels
from itinerary_agent import itinerary_agent
from report_agent import report_agent
from weather_agent import weather_agent_node

app = Flask(__name__)
app.secret_key = secrets.token_hex(24)

# Build clean city helpers from flight_agent.CITY_TO_IATA
IATA_TO_CITY = {}
for city_name, iata in CITY_TO_IATA.items():
    if iata not in IATA_TO_CITY and city_name != "medina":
        IATA_TO_CITY[iata] = city_name.title()

FULL_CITIES = [
    "Islamabad", "Lahore", "Karachi", "Peshawar", "Multan",
    "Sialkot", "Faisalabad", "Quetta", "Dubai", "Abu Dhabi",
    "Doha", "Riyadh", "Jeddah", "Istanbul", "London",
    "Kuala Lumpur", "Bangkok", "Singapore", "Cairo", "Baku",
]

COMMON_PREFERENCES = [
    "Free WiFi", "Breakfast", "AC", "Parking",
    "Family-friendly", "Room Service", "Swimming Pool", "Gym",
]

NAV_PAGES = [
    ("plan", "1. Trip Details", "/plan"),
    ("progress", "2. Progress", "/progress"),
    ("overview", "3. Overview", "/overview"),
    ("flights", "4. Flights", "/flights"),
    ("hotels", "5. Hotels", "/hotels"),
    ("budget", "6. Weather & Budget", "/budget"),
    ("itinerary", "7. Day-by-Day Plan", "/itinerary"),
    ("security", "8. Security Report", "/security"),
    ("logs", "9. Logs & JSON", "/logs"),
]

PHASE_TITLES = [
    ("1", "Phase 1: Input Validation & Audit Logging"),
    ("2", "Phase 2: Flight Agent (Muqadas Fatima)"),
    ("3", "Phase 3: Hotel Agent (Ruhma Fatima)"),
    ("4", "Phase 4: Weather Agent (Nisma Irfan)"),
    ("5", "Phase 5: Budget Agent (Khadija Asghar)"),
    ("6", "Phase 6: Itinerary Agent (Khadija Asghar)"),
    ("7", "Phase 7: Output Guardrails & Summary"),
    ("8", "Phase 8: Ingest Agent (Nisma Irfan)"),
    ("9", "Phase 9: Detect Agent (Ruhma Fatima)"),
    ("10", "Phase 10: Classify Agent (Khadija Asghar)"),
    ("11", "Phase 11: Report Agent (Muqadas Fatima)"),
]

# Thread-safe shared pipeline state
_STATE_LOCK = threading.Lock()
PIPELINE_STATE = {
    "running": False,
    "percent": 0,
    "message": "Ready — Enter your trip details to begin.",
    "error": None,
    "phases": {num: "Pending" for num, _ in PHASE_TITLES},
    "logs": [],
}


def format_city(value):
    """Display full city name along with IATA code when known (e.g. 'Islamabad (ISB)')."""
    if not value or value in ("Not available", "—"):
        return "Not available"
    raw = str(value).strip()
    upper = raw.upper()
    lower = raw.lower()
    if upper in IATA_TO_CITY:
        return f"{IATA_TO_CITY[upper]} ({upper})"
    if lower in CITY_TO_IATA:
        return f"{raw.title()} ({CITY_TO_IATA[lower]})"
    return raw.title() if raw.islower() else raw


class _ListWriter(io.TextIOBase):
    def __init__(self):
        super().__init__()
        self._buf = ""

    def write(self, text):
        if not text:
            return 0
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            with _STATE_LOCK:
                PIPELINE_STATE["logs"].append(line)
                if len(PIPELINE_STATE["logs"]) > 500:
                    PIPELINE_STATE["logs"] = PIPELINE_STATE["logs"][-500:]
        return len(text)

    def flush(self):
        if self._buf:
            with _STATE_LOCK:
                PIPELINE_STATE["logs"].append(self._buf)
            self._buf = ""


def _load_json(filename):
    path = backend.DATA_DIR / filename
    if path.exists() and path.stat().st_size > 0:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _set_progress(pct, msg, phase_num=None, phase_state=None):
    with _STATE_LOCK:
        PIPELINE_STATE["percent"] = pct
        PIPELINE_STATE["message"] = msg
        if phase_num and phase_state:
            PIPELINE_STATE["phases"][str(phase_num)] = phase_state


def _run_pipeline_bg(mode, params, user_email, login_req_id):
    old_stdout = sys.stdout
    writer = _ListWriter()
    sys.stdout = writer
    travel_request_id = None
    use_ai = params.get("use_ai", True)

    try:
        if mode in ("full", "travel"):
            total = 11 if mode == "full" else 7
            _set_progress(8, f"Phase 1/{total}: Validating travel request...", "1", "Running")
            request_id = str(uuid.uuid4())
            travel_request_id = request_id
            origin = params["origin"]
            destination = params["destination"]
            check_in = params["check_in"]
            check_out = params["check_out"]
            user_budget = params["budget"]
            preferences = params["preferences"]
            other_costs = params["other_costs"]

            nights = (
                datetime.strptime(check_out, "%Y-%m-%d").date()
                - datetime.strptime(check_in, "%Y-%m-%d").date()
            ).days

            request_data = {
                "request_id": request_id,
                "user": user_email,
                "origin": origin,
                "destination": destination,
                "check_in": check_in,
                "check_out": check_out,
                "trip_nights": nights,
                "budget": user_budget,
                "currency": "PKR",
                "preferences": preferences,
            }
            ingest_agent.log_user_request(request_id, user_email, request_data)
            _set_progress(12, "Phase 1 completed.", "1", "Done")

            # Phase 2: Flights
            _set_progress(int(2 * 100 / total), f"Phase 2/{total}: Searching flights ({format_city(origin)} -> {format_city(destination)})...", "2", "Running")
            backend.safe_log("log_agent_call", request_id, "Flight Agent (Muqadas Fatima)",
                             {"action": "flight_search", "origin": origin, "destination": destination})
            try:
                flight_result = search_flights(
                    destination=destination, check_in=check_in, check_out=check_out, origin=origin
                )
                f_status = "error" if flight_result.get("error") else "success"
                backend.safe_log("log_tool_response", request_id, "Flight Agent (Muqadas Fatima)",
                                 {"status": f_status, "flights_found": flight_result.get("total_flights_found", 0)})
            except Exception as exc:
                flight_result = {"flights": [], "error": str(exc), "price_verified": False}
                backend.safe_log("log_tool_response", request_id, "Flight Agent (Muqadas Fatima)",
                                 {"status": "error", "message": str(exc)})
            backend.save_json("flight_result.json", flight_result)
            _set_progress(int(2 * 100 / total), "Flight search finished.", "2", "Warning" if flight_result.get("error") else "Done")

            # Phase 3: Hotels
            _set_progress(int(3 * 100 / total), f"Phase 3/{total}: Searching hotels in {format_city(destination)}...", "3", "Running")
            backend.safe_log("log_agent_call", request_id, "Hotel Agent", {"action": "hotel_search", "destination": destination})
            try:
                hotel_result = search_hotels(
                    destination=destination, check_in=check_in, check_out=check_out, preferences=preferences
                )
                backend.safe_log("log_tool_response", request_id, "Hotel Agent", {"status": "success"})
            except Exception as exc:
                hotel_result = {"hotel": [], "error": str(exc)}
                backend.safe_log("log_tool_response", request_id, "Hotel Agent", {"status": "error", "message": str(exc)})
            backend.save_json("hotel_result.json", hotel_result)
            _set_progress(int(3 * 100 / total), "Hotel search finished.", "3", "Error" if hotel_result.get("error") else "Done")

            # Phase 4: Weather
            _set_progress(int(4 * 100 / total), f"Phase 4/{total}: Checking weather forecast...", "4", "Running")
            backend.safe_log("log_agent_call", request_id, "Weather Agent", {"action": "weather_analysis", "destination": destination})
            try:
                weather_result = weather_agent_node({
                    "request": {"destination": destination, "days": nights, "start_date": check_in, "end_date": check_out},
                    "agent_notes": [],
                })
                backend.safe_log("log_tool_response", request_id, "Weather Agent", {"status": "success"})
            except Exception as exc:
                weather_result = {"agent_notes": [], "error": str(exc)}
                backend.safe_log("log_tool_response", request_id, "Weather Agent", {"status": "error", "message": str(exc)})
            backend.save_json("weather_result.json", weather_result)
            _set_progress(int(4 * 100 / total), "Weather forecast finished.", "4", "Error" if weather_result.get("error") else "Done")

            # Phase 5: Budget
            _set_progress(int(5 * 100 / total), f"Phase 5/{total}: Calculating budget...", "5", "Running")
            backend.safe_log("log_agent_call", request_id, "Budget Agent", {"action": "budget_analysis", "currency": "PKR"})
            try:
                budget_result = budget_agent(
                    user_budget=user_budget,
                    flight_result=flight_result,
                    hotel_result=hotel_result,
                    trip_nights=nights,
                    other_planned_costs=other_costs,
                    preferred_currency="PKR",
                    use_ai=use_ai,
                )
                backend.safe_log("log_tool_response", request_id, "Budget Agent",
                                 {"status": "success", "ai_advice": backend.ai_status_line(budget_result, "ai_advice")})
            except Exception as exc:
                budget_result = {"error": str(exc)}
                backend.safe_log("log_tool_response", request_id, "Budget Agent", {"status": "error", "message": str(exc)})
            backend.save_json("budget_result.json", budget_result)
            _set_progress(int(5 * 100 / total), "Budget calculation finished.", "5", "Error" if "error" in budget_result else "Done")

            # Phase 6: Itinerary
            _set_progress(int(6 * 100 / total), f"Phase 6/{total}: Building day-by-day itinerary...", "6", "Running")
            backend.safe_log("log_agent_call", request_id, "Itinerary Agent", {"action": "itinerary_synthesis", "destination": destination})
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
                    use_ai=use_ai,
                )
                backend.safe_log("log_tool_response", request_id, "Itinerary Agent", {"status": "success"})
            except Exception as exc:
                itinerary_result = {"error": str(exc)}
                backend.safe_log("log_tool_response", request_id, "Itinerary Agent", {"status": "error", "message": str(exc)})
            backend.save_json("itinerary_result.json", itinerary_result)
            _set_progress(int(6 * 100 / total), "Itinerary generated.", "6", "Error" if "error" in itinerary_result else "Done")

            # Phase 7: Summary
            _set_progress(int(7 * 100 / total), f"Phase 7/{total}: Validating travel summary...", "7", "Running")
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
                "status": "Full multi-agent travel planning workflow finished",
            }
            output_valid = (
                isinstance(budget_result, dict)
                and "error" not in budget_result
                and isinstance(itinerary_result, dict)
                and "error" not in itinerary_result
            )
            backend.safe_log("log_output_validation", request_id, "Travel Output Guardrail",
                             {"valid": output_valid, "note": "Validated complete multi-agent travel plan."})
            backend.save_json("travel_summary.json", summary)
            _set_progress(int(7 * 100 / total), "Travel summary saved.", "7", "Done" if output_valid else "Warning")

        if mode in ("full", "security"):
            effective_req_id = travel_request_id or login_req_id

            _set_progress(78, "Phase 8: Ingesting and verifying audit logs...", "8", "Running")
            valid_events = ingest_agent.ingest_agent()
            if not isinstance(valid_events, list):
                valid_events = []
            if effective_req_id:
                try:
                    ingest_agent.security_monitor(valid_events, effective_req_id)
                except Exception as exc:
                    print(f"[SECURITY MONITOR WARNING] {exc}")
            _set_progress(82, "Audit logs ingested.", "8", "Done")

            _set_progress(86, "Phase 9: Running Detect Agent...", "9", "Running")
            detect_events = backend.adapt_events_for_detect(valid_events)
            detection_result = run_detect_agent(events=detect_events)
            backend.save_json("detection_findings.json", detection_result)
            _set_progress(89, "Detection analysis completed.", "9", "Done")

            _set_progress(92, "Phase 10: Running Classify Agent...", "10", "Running")
            classification_result = classify_agent(
                detection_result, request_id=effective_req_id, use_ai=use_ai
            )
            backend.save_json("classified_incidents.json", classification_result)
            _set_progress(95, "Incident classification completed.", "10", "Done")

            _set_progress(97, "Phase 11: Compiling Security Incident Report...", "11", "Running")
            incident_report = report_agent(
                classification_result=classification_result,
                valid_events=valid_events,
                request_id=effective_req_id,
            )
            backend.save_json("security_incident_report.json", incident_report)
            _set_progress(100, "Security report ready.", "11", "Done")

        _set_progress(100, "All selected phases completed successfully.")
    except Exception as exc:
        with _STATE_LOCK:
            PIPELINE_STATE["error"] = f"{type(exc).__name__}: {exc}"
            PIPELINE_STATE["message"] = f"Pipeline error: {exc}"
            PIPELINE_STATE["logs"].append(f"[PIPELINE ERROR] {type(exc).__name__}: {exc}")
    finally:
        writer.flush()
        sys.stdout = old_stdout
        with _STATE_LOCK:
            PIPELINE_STATE["running"] = False


# ---------------------------------------------------------------------------
# SHARED EXECUTIVE HTML LAYOUT
# ---------------------------------------------------------------------------
BASE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ title }} — Secure AI Travel Planner</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --nav-bg: #0f172a;
    --nav-hover: #1e293b;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --primary: #1e40af;
    --primary-hover: #1d4ed8;
    --primary-soft: #eff6ff;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --red: #b91c1c;
    --red-soft: #fee2e2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  a { text-decoration: none; color: inherit; }

  /* Top Navigation Header */
  .topbar {
    background: var(--nav-bg);
    color: #f8fafc;
    padding: 0 28px;
    height: 62px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 50;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.16);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-weight: 700;
    font-size: 16px;
    letter-spacing: -0.01em;
  }
  .brand-sub {
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    border-left: 1px solid #334155;
    padding-left: 12px;
  }
  .topbar-right {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
  }
  .user-pill {
    background: #1e293b;
    color: #cbd5e1;
    padding: 6px 12px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 12px;
  }

  /* Page Step Navigation Bar */
  .subnav {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
    display: flex;
    gap: 4px;
    overflow-x: auto;
  }
  .subnav a {
    padding: 13px 15px;
    font-size: 13px;
    font-weight: 600;
    color: var(--muted);
    border-bottom: 2px solid transparent;
    white-space: nowrap;
    transition: all 0.15s ease;
  }
  .subnav a:hover {
    color: var(--text);
    background: #f8fafc;
  }
  .subnav a.active {
    color: var(--primary);
    border-bottom-color: var(--primary);
    background: var(--primary-soft);
  }

  /* Main Container */
  .container {
    max-width: 1180px;
    margin: 26px auto;
    padding: 0 24px 40px;
  }

  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 22px 24px;
    margin-bottom: 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .card-muted {
    background: #f8fafc;
  }
  h1 { margin: 0 0 6px; font-size: 22px; font-weight: 700; }
  h2 { margin: 0 0 12px; font-size: 16px; font-weight: 700; }
  .subtitle { color: var(--muted); font-size: 14px; margin: 0 0 18px; }
  .eyebrow {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--primary);
    margin-bottom: 4px;
  }

  /* Grid helpers */
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 16px;
  }
  .grid-4 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px;
  }

  /* Form controls */
  label.field-label {
    display: block;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 6px;
    color: var(--text);
  }
  input[type="text"], input[type="password"], input[type="date"], input[type="number"], select {
    width: 100%;
    padding: 10px 12px;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    font-size: 14px;
    font-family: inherit;
    background: #ffffff;
    color: var(--text);
  }
  input:focus, select:focus {
    outline: none;
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(30, 64, 175, 0.12);
  }
  .form-group { margin-bottom: 16px; }
  .check-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 8px;
    margin-bottom: 12px;
  }
  .check-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 10px;
    border: 1px solid var(--border);
    border-radius: 7px;
    background: #f8fafc;
    font-size: 13px;
    cursor: pointer;
  }

  /* Buttons */
  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    padding: 10px 18px;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid transparent;
    font-family: inherit;
    transition: background 0.15s ease;
  }
  .btn-primary { background: var(--primary); color: #ffffff; }
  .btn-primary:hover { background: var(--primary-hover); }
  .btn-secondary { background: #e2e8f0; color: var(--text); }
  .btn-secondary:hover { background: #cbd5e1; }
  .btn-outline { background: #ffffff; color: var(--text); border-color: #cbd5e1; }
  .btn-outline:hover { background: #f8fafc; }
  .btn-dark { background: #1e293b; color: #f8fafc; border-color: #334155; }
  .btn-dark:hover { background: #334155; }
  .btn-sm { padding: 6px 11px; font-size: 12px; }

  /* Badges */
  .badge {
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
  }
  .badge-teal { background: var(--teal-soft); color: var(--teal); }
  .badge-blue { background: var(--primary-soft); color: var(--primary); }
  .badge-amber { background: var(--amber-soft); color: var(--amber); }
  .badge-red { background: var(--red-soft); color: var(--red); }
  .badge-slate { background: #e2e8f0; color: var(--muted); }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th {
    text-align: left;
    padding: 11px 12px;
    background: #f8fafc;
    color: var(--muted);
    font-weight: 700;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  td {
    padding: 11px 12px;
    border-bottom: 1px solid #f1f5f9;
    vertical-align: top;
  }
  tr:hover td { background: #f8fafc; }

  /* Page Footer Navigation */
  .page-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 22px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
  }

  /* Progress & Console */
  .progress-track {
    width: 100%;
    height: 10px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
    margin: 12px 0;
  }
  .progress-fill {
    height: 100%;
    background: var(--primary);
    transition: width 0.3s ease;
  }
  pre.console {
    background: #0f172a;
    color: #e2e8f0;
    padding: 16px;
    border-radius: 8px;
    font-family: Consolas, monospace;
    font-size: 12px;
    max-height: 420px;
    overflow: auto;
    white-space: pre-wrap;
    margin: 0;
  }
  .alert {
    padding: 12px 16px;
    border-radius: 8px;
    font-size: 13px;
    margin-bottom: 14px;
    border: 1px solid transparent;
  }
  .alert-info { background: var(--primary-soft); color: var(--primary); border-color: #bfdbfe; }
  .alert-error { background: var(--red-soft); color: var(--red); border-color: #fecaca; }
  .alert-success { background: var(--teal-soft); color: var(--teal); border-color: #99f6e4; }
  .alert-warn { background: var(--amber-soft); color: var(--amber); border-color: #fde68a; }
</style>
</head>
<body>
  {% if show_chrome %}
  <header class="topbar">
    <div class="brand">
      <span>Secure AI Travel Planner</span>
      <span class="brand-sub">University of Sargodha</span>
    </div>
    <div class="topbar-right">
      <span class="user-pill">{{ current_user }}</span>
      <a href="/open-data" class="btn btn-dark btn-sm">Open data/</a>
      <a href="/logout" class="btn btn-dark btn-sm">Sign Out</a>
    </div>
  </header>
  <nav class="subnav">
    {% for key, label, href in nav_pages %}
      <a href="{{ href }}" class="{{ 'active' if active_page == key else '' }}">{{ label }}</a>
    {% endfor %}
  </nav>
  {% endif %}

  <main class="container">
    {{ body|safe }}
  </main>
</body>
</html>
"""


def _render_page(title, active_page, body_html, show_chrome=True):
    return render_template_string(
        BASE_TEMPLATE,
        title=title,
        active_page=active_page,
        body=body_html,
        show_chrome=show_chrome,
        nav_pages=NAV_PAGES,
        current_user=session.get("user", "Guest (Read-Only)"),
    )


def _require_user():
    return bool(session.get("user"))


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    if _require_user():
        return redirect(url_for("plan_page"))
    return redirect(url_for("login_page"))


@app.route("/login", methods=["GET", "POST"])
def login_page():
    logs_ok = ingest_agent.verify_logs()
    groq_ok = bool(os.getenv("GROQ_API_KEY", "").strip())
    feedback = request.args.get("msg", "")
    feedback_kind = request.args.get("kind", "info")

    if request.method == "POST":
        action = request.form.get("action", "login")
        if action == "guest":
            session["user"] = "Guest (Read-Only)"
            session["read_only"] = True
            return redirect(url_for("overview_page"))

        if not ingest_agent.verify_logs():
            feedback = "SECURITY ALERT: Logs have been modified! Login denied."
            feedback_kind = "error"
        else:
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "").strip()

            if not ingest_agent.valid_email(email):
                feedback = "Invalid Gmail format! Please enter a valid @gmail.com address."
                feedback_kind = "error"
            else:
                req_id = session.setdefault("login_request_id", str(uuid.uuid4()))
                ingest_agent.log_user_request(req_id, email, {"action": "login_request"})

                locks = ingest_agent.load_locks()
                user_lock = locks.get(email, {})
                lock_until = user_lock.get("locked_until")
                locked_now = False

                if lock_until:
                    lock_time = datetime.fromisoformat(lock_until)
                    if datetime.now(timezone.utc) < lock_time:
                        ingest_agent.log_event(req_id, "security_gateway", email,
                                               {"allowed": False, "reason": "Account is locked"})
                        feedback = "ACCOUNT LOCKED! Too many failed attempts. Try again after 5 minutes."
                        feedback_kind = "error"
                        locked_now = True
                    else:
                        locks.pop(email, None)
                        ingest_agent.save_locks(locks)

                if not locked_now:
                    if email in ingest_agent.USERS and ingest_agent.USERS[email] == password:
                        locks.pop(email, None)
                        ingest_agent.save_locks(locks)
                        ingest_agent.log_event(req_id, "security_gateway", email,
                                               {"allowed": True, "reason": "Login successful"})
                        session["user"] = email
                        session["read_only"] = False
                        return redirect(url_for("plan_page"))

                    failed_attempts = locks.get(email, {}).get("failed_attempts", 0) + 1
                    ingest_agent.log_event(req_id, "security_gateway", email,
                                           {"allowed": False, "reason": "Invalid credentials",
                                            "failed_attempts": failed_attempts})
                    if failed_attempts >= ingest_agent.MAX_ATTEMPTS:
                        lock_dt = datetime.now(timezone.utc) + timedelta(minutes=ingest_agent.LOCK_TIME)
                        locks[email] = {"failed_attempts": failed_attempts, "locked_until": lock_dt.isoformat()}
                        ingest_agent.save_locks(locks)
                        ingest_agent.log_event(req_id, "security_gateway", email,
                                               {"allowed": False, "reason": "Account blocked"})
                        feedback = "ACCOUNT BLOCKED! Too many failed attempts (locked for 5 minutes)."
                        feedback_kind = "error"
                    else:
                        locks[email] = {"failed_attempts": failed_attempts}
                        ingest_agent.save_locks(locks)
                        remaining = ingest_agent.MAX_ATTEMPTS - failed_attempts
                        feedback = f"Wrong Gmail or Password! Remaining attempts: {remaining}"
                        feedback_kind = "warn"

    body = render_template_string("""
    <div style="max-width: 480px; margin: 48px auto;">
      <div class="card" style="padding: 32px;">
        <div class="eyebrow">University of Sargodha &bull; BSCS Project</div>
        <h1>Secure AI Travel Planner</h1>
        <p class="subtitle">Sign in through the Security Gateway to plan trips and inspect security reports.</p>

        <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:18px;">
          <span class="badge {{ 'badge-teal' if logs_ok else 'badge-red' }}">
            {{ 'Audit Logs: Verified' if logs_ok else 'Audit Logs: TAMPERED' }}
          </span>
          <span class="badge {{ 'badge-blue' if groq_ok else 'badge-amber' }}">
            {{ 'Groq AI: Ready' if groq_ok else 'Groq AI: Key Missing' }}
          </span>
        </div>

        {% if feedback %}
          <div class="alert alert-{{ feedback_kind }}">{{ feedback }}</div>
        {% endif %}

        <form method="post">
          <div class="form-group">
            <label class="field-label">Gmail Address</label>
            <input type="text" name="email" placeholder="example@gmail.com" autofocus>
          </div>
          <div class="form-group">
            <label class="field-label">Password</label>
            <div style="display:flex; gap:8px;">
              <input id="pwInput" type="password" name="password" placeholder="Enter password">
              <button type="button" class="btn btn-secondary" onclick="var x=document.getElementById('pwInput'); x.type=(x.type==='password'?'text':'password'); this.innerText=(x.type==='password'?'Show':'Hide');">Show</button>
            </div>
          </div>
          <button type="submit" name="action" value="login" class="btn btn-primary" style="width:100%; margin-bottom:10px;">
            Sign In to Travel Planner &rarr;
          </button>
          <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px;">
            <a href="/verify-logs" class="btn btn-outline">Check Log Integrity</a>
            <button type="submit" name="action" value="guest" class="btn btn-outline">View Saved Results</button>
          </div>
        </form>
      </div>
    </div>
    """, logs_ok=logs_ok, groq_ok=groq_ok, feedback=feedback, feedback_kind=feedback_kind)
    return _render_page("Sign In", "login", body, show_chrome=False)


@app.route("/verify-logs")
def verify_logs_route():
    ok = ingest_agent.verify_logs()
    msg = "SHA-256 log chain verified — no tampering detected." if ok else "SECURITY ALERT: Logs have been modified!"
    return redirect(url_for("login_page", msg=msg, kind="success" if ok else "error"))


@app.route("/logout")
def logout_route():
    session.clear()
    return redirect(url_for("login_page"))


@app.route("/open-data")
def open_data_route():
    backend.DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.startfile(str(backend.DATA_DIR))
    except Exception:
        pass
    return redirect(request.referrer or url_for("overview_page"))


@app.route("/plan", methods=["GET", "POST"])
def plan_page():
    if not _require_user():
        return redirect(url_for("login_page"))

    error_msg = ""
    if request.method == "POST":
        if session.get("read_only"):
            error_msg = "Guest mode is read-only. Please sign in with your Gmail account to create a new trip."
        else:
            with _STATE_LOCK:
                already_running = PIPELINE_STATE["running"]
            if already_running:
                return redirect(url_for("progress_page"))

            mode = request.form.get("mode", "full")
            origin = request.form.get("origin", "Islamabad").strip() or "Islamabad"
            destination = request.form.get("destination", "").strip()
            check_in = request.form.get("check_in", "").strip()
            check_out = request.form.get("check_out", "").strip()
            budget_raw = request.form.get("budget", "0").replace(",", "").strip()
            use_ai = request.form.get("use_ai") == "on"

            try:
                user_budget = float(budget_raw)
            except ValueError:
                user_budget = -1

            errors = backend.validate_request(destination, check_in, check_out, user_budget)
            if errors:
                error_msg = " ".join(errors)
            else:
                prefs = request.form.getlist("preferences")
                extra = request.form.get("custom_preferences", "")
                for item in extra.split(","):
                    c = item.strip()
                    if c and c not in prefs:
                        prefs.append(c)

                other_costs = []
                for item in request.form.get("other_costs", "").split(","):
                    if "=" in item:
                        lbl, amt = item.split("=", 1)
                        amt_t = amt.strip()
                        if amt_t and not any(amt_t.upper().startswith(p) for p in ("PKR", "RS", "USD", "US$", "EUR", "GBP", "$")):
                            amt_t = f"PKR {amt_t}"
                        other_costs.append({"description": lbl.strip(), "amount": amt_t})

                params = {
                    "origin": origin,
                    "destination": destination,
                    "check_in": check_in,
                    "check_out": check_out,
                    "budget": user_budget,
                    "preferences": prefs,
                    "other_costs": other_costs,
                    "use_ai": use_ai,
                }
                active = [str(i) for i in range(1, 12 if mode == "full" else 8)]
                with _STATE_LOCK:
                    PIPELINE_STATE["running"] = True
                    PIPELINE_STATE["percent"] = 4
                    PIPELINE_STATE["message"] = "Starting multi-agent pipeline..."
                    PIPELINE_STATE["error"] = None
                    PIPELINE_STATE["logs"] = []
                    PIPELINE_STATE["phases"] = {
                        num: ("Queued" if num in active else "Skipped")
                        for num, _ in PHASE_TITLES
                    }

                t = threading.Thread(
                    target=_run_pipeline_bg,
                    args=(mode, params, session["user"], session.get("login_request_id")),
                    daemon=True,
                )
                t.start()
                return redirect(url_for("progress_page"))

    default_in = (date.today() + timedelta(days=7)).isoformat()
    default_out = (date.today() + timedelta(days=12)).isoformat()
    ai_default = backend.USE_AI and bool(os.getenv("GROQ_API_KEY", "").strip())

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 1 of 9 &bull; Trip Configuration</div>
      <h1>Plan Your Trip</h1>
      <p class="subtitle">Select full city names, travel dates, budget in PKR, and hotel preferences.</p>

      {% if error_msg %}
        <div class="alert alert-error">{{ error_msg }}</div>
      {% endif %}

      {% if read_only %}
        <div class="alert alert-warn">You are viewing in Guest (Read-Only) mode. Sign in with Gmail to launch a new trip.</div>
      {% endif %}

      <form method="post">
        <div class="grid-2">
          <div class="form-group">
            <label class="field-label">From (Departure City)</label>
            <input type="text" name="origin" list="cityOptions" value="Islamabad" placeholder="e.g. Islamabad">
          </div>
          <div class="form-group">
            <label class="field-label">To (Destination City)</label>
            <input type="text" name="destination" list="cityOptions" value="Karachi" placeholder="e.g. Karachi">
          </div>
        </div>
        <datalist id="cityOptions">
          {% for c in cities %}<option value="{{ c }}">{% endfor %}
        </datalist>

        <div class="grid-2">
          <div class="form-group">
            <label class="field-label">Check-in Date</label>
            <input id="checkIn" type="date" name="check_in" value="{{ default_in }}">
          </div>
          <div class="form-group">
            <label class="field-label">Check-out Date</label>
            <input id="checkOut" type="date" name="check_out" value="{{ default_out }}">
          </div>
        </div>

        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:-6px 0 18px;">
          <span style="font-size:12px; color:var(--muted); font-weight:600;">Quick duration:</span>
          {% for d in [3, 5, 7, 10] %}
            <button type="button" class="btn btn-secondary btn-sm" onclick="setTripDays({{ d }})">{{ d }} Days</button>
          {% endfor %}
        </div>

        <div class="grid-2">
          <div class="form-group">
            <label class="field-label">Total Budget (PKR)</label>
            <input type="number" name="budget" value="150000" min="1" step="any">
          </div>
          <div class="form-group">
            <label class="field-label">Other Planned Costs (optional)</label>
            <input type="text" name="other_costs" value="Meals=5000, Transport=3000" placeholder="e.g. Meals=5000, Transport=3000">
          </div>
        </div>

        <div class="form-group">
          <label class="field-label">Hotel Preferences</label>
          <div class="check-grid">
            {% for p in common_prefs %}
              <label class="check-item">
                <input type="checkbox" name="preferences" value="{{ p }}" {{ 'checked' if p == 'Free WiFi' else '' }}>
                <span>{{ p }}</span>
              </label>
            {% endfor %}
          </div>
          <input type="text" name="custom_preferences" placeholder="Extra preferences (comma-separated, optional)">
        </div>

        <div class="form-group">
          <label class="check-item" style="width:fit-content;">
            <input type="checkbox" name="use_ai" {{ 'checked' if ai_default else '' }}>
            <span><strong>Enable Groq AI Advisory</strong> (Budget &amp; Itinerary explanations)</span>
          </label>
        </div>

        <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:18px;">
          <button type="submit" name="mode" value="full" class="btn btn-primary" {{ 'disabled' if read_only else '' }}>
            Start Planning + Security Audit (All 11 Phases) &rarr;
          </button>
          <button type="submit" name="mode" value="travel" class="btn btn-secondary" {{ 'disabled' if read_only else '' }}>
            Plan Trip Only (Phases 1 - 7)
          </button>
          <a href="/overview" class="btn btn-outline" style="margin-left:auto;">View Saved Overview &rarr;</a>
        </div>
      </form>
    </div>

    <script>
      function setTripDays(days) {
        var inEl = document.getElementById('checkIn');
        var outEl = document.getElementById('checkOut');
        var d = inEl.value ? new Date(inEl.value + 'T00:00:00') : new Date();
        d.setDate(d.getDate() + days);
        outEl.value = d.toISOString().slice(0, 10);
      }
    </script>
    """, cities=FULL_CITIES, common_prefs=COMMON_PREFERENCES, default_in=default_in,
        default_out=default_out, ai_default=ai_default, error_msg=error_msg,
        read_only=session.get("read_only", False))
    return _render_page("Trip Details", "plan", body)


@app.route("/progress")
def progress_page():
    if not _require_user():
        return redirect(url_for("login_page"))

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 2 of 9 &bull; Live Execution</div>
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <h1 id="statusTitle" style="margin:0;">{{ state.message }}</h1>
        <span id="pctLabel" class="badge badge-blue">{{ state.percent }}%</span>
      </div>
      <div class="progress-track">
        <div id="progressFill" class="progress-fill" style="width: {{ state.percent }}%;"></div>
      </div>

      <h2 style="margin-top:18px;">Pipeline Phases</h2>
      <div class="grid-2" id="phaseGrid">
        {% for num, title in phase_titles %}
          {% set st = state.phases.get(num, 'Pending') %}
          <div style="display:flex; justify-content:space-between; align-items:center; padding:10px 14px; border:1px solid var(--border); border-radius:8px; background:#f8fafc;">
            <span style="font-size:13px; font-weight:600;">{{ title }}</span>
            <span id="phase-{{ num }}" class="badge {{ 'badge-teal' if st=='Done' else ('badge-blue' if st=='Running' else ('badge-amber' if st=='Warning' else ('badge-red' if st=='Error' else 'badge-slate'))) }}">{{ st }}</span>
          </div>
        {% endfor %}
      </div>

      <h2 style="margin-top:20px;">Live Activity Output</h2>
      <pre id="liveConsole" class="console">{{ state.logs|join('\n') }}</pre>

      <div class="page-nav">
        <a href="/plan" class="btn btn-outline">&larr; Back to Trip Details</a>
        <a href="/overview" class="btn btn-primary">View Overview Results &rarr;</a>
      </div>
    </div>

    <script>
      function badgeClass(st) {
        if (st === 'Done') return 'badge badge-teal';
        if (st === 'Running') return 'badge badge-blue';
        if (st === 'Warning') return 'badge badge-amber';
        if (st === 'Error') return 'badge badge-red';
        return 'badge badge-slate';
      }
      function pollStatus() {
        fetch('/api/status').then(r => r.json()).then(data => {
          document.getElementById('statusTitle').innerText = data.message;
          document.getElementById('pctLabel').innerText = data.percent + '%';
          document.getElementById('progressFill').style.width = data.percent + '%';
          for (const [k, v] of Object.entries(data.phases)) {
            const el = document.getElementById('phase-' + k);
            if (el) { el.innerText = v; el.className = badgeClass(v); }
          }
          const con = document.getElementById('liveConsole');
          con.textContent = (data.logs || []).join('\\n');
          con.scrollTop = con.scrollHeight;
          if (data.running) { setTimeout(pollStatus, 800); }
        }).catch(() => {});
      }
      {% if state.running %}setTimeout(pollStatus, 800);{% endif %}
    </script>
    """, state=PIPELINE_STATE, phase_titles=PHASE_TITLES)
    return _render_page("Progress", "progress", body)


@app.route("/api/status")
def api_status():
    with _STATE_LOCK:
        return jsonify(PIPELINE_STATE)


@app.route("/overview")
def overview_page():
    if not _require_user():
        return redirect(url_for("login_page"))

    summary = _load_json("travel_summary.json") or {}
    flight = _load_json("flight_result.json") or {}
    budget = _load_json("budget_result.json") or {}
    weather = _load_json("weather_result.json") or {}
    itin = _load_json("itinerary_result.json") or {}
    report = _load_json("security_incident_report.json") or {}

    origin_full = format_city(summary.get("origin") or flight.get("origin_iata"))
    dest_full = format_city(summary.get("destination") or itin.get("destination"))
    nights = summary.get("trip_nights") or itin.get("trip_duration_days") or "—"
    dates = f"{summary.get('check_in', itin.get('check_in', ''))} to {summary.get('check_out', itin.get('check_out', ''))}".strip()

    flights_found = flight.get("total_flights_found", len(flight.get("flights", []) if isinstance(flight.get("flights"), list) else []))
    fare = flight.get("fare_estimate")
    curr = flight.get("currency")
    fare_txt = f"Indicative fare: {fare} {curr}" if fare not in (None, "Not available", "") else "Fare unverified"

    b_status = budget.get("budget_status", "Not run")
    inc_count = report.get("total_incidents_reported", 0)
    sec_status = report.get("overall_security_status", "Not audited yet")

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 3 of 9 &bull; Executive Overview</div>
      <h1>Trip &amp; Security Summary</h1>
      <p class="subtitle">Key results from all multi-agent modules at a glance.</p>

      <div class="grid-4" style="margin-bottom:20px;">
        <div class="card card-muted" style="margin:0;">
          <div class="eyebrow">Route &amp; Duration</div>
          <div style="font-size:18px; font-weight:700; margin:6px 0;">{{ origin_full }} &rarr; {{ dest_full }}</div>
          <div style="font-size:13px; color:var(--muted);">{{ nights }} nights ({{ dates }})</div>
        </div>
        <div class="card card-muted" style="margin:0;">
          <div class="eyebrow">Flights</div>
          <div style="font-size:18px; font-weight:700; margin:6px 0;">{{ flights_found }} Flight(s)</div>
          <div style="font-size:13px; color:var(--muted);">{{ flight_status }} &bull; {{ fare_txt }}</div>
        </div>
        <div class="card card-muted" style="margin:0;">
          <div class="eyebrow">Budget Status</div>
          <div style="font-size:18px; font-weight:700; margin:6px 0;">
            <span class="badge {{ 'badge-teal' if b_status=='WITHIN_BUDGET' else ('badge-red' if b_status=='OVER_BUDGET' else 'badge-amber') }}">{{ b_status }}</span>
          </div>
          <div style="font-size:13px; color:var(--muted);">Budget: {{ budget.get('user_budget', '—') }} {{ budget.get('currency', '') }}</div>
        </div>
        <div class="card card-muted" style="margin:0;">
          <div class="eyebrow">Security Posture</div>
          <div style="font-size:18px; font-weight:700; margin:6px 0;">
            <span class="badge {{ 'badge-teal' if inc_count == 0 else 'badge-amber' }}">{{ inc_count }} Incident(s)</span>
          </div>
          <div style="font-size:13px; color:var(--muted);">{{ sec_status }}</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card card-muted" style="margin:0;">
          <h2>Weather &amp; Budget Advisory</h2>
          <p style="font-size:14px;">{{ (weather.get('agent_notes') or ['Weather forecast unavailable.'])[0] }}</p>
          {% if budget.get('ai_advice') %}
            <p style="font-size:13px; color:var(--muted); margin-bottom:0;">
              <strong>Budget Advice ({{ budget['ai_advice'].get('source', 'rule_based') }}):</strong>
              {{ budget['ai_advice'].get('summary', '') }}
            </p>
          {% endif %}
        </div>
        <div class="card card-muted" style="margin:0;">
          <h2>Itinerary Overview &amp; Governance</h2>
          <p style="font-size:14px;">{{ itin.get('trip_overview', 'Run the planner to generate a trip overview.') }}</p>
          {% if report.get('governance_notice') %}
            <p style="font-size:12px; color:var(--muted); margin-bottom:0;">{{ report.get('governance_notice') }}</p>
          {% endif %}
        </div>
      </div>

      <div class="page-nav">
        <a href="/plan" class="btn btn-outline">&larr; Trip Details</a>
        <a href="/flights" class="btn btn-primary">Next: Flights &rarr;</a>
      </div>
    </div>
    """, origin_full=origin_full, dest_full=dest_full, nights=nights, dates=dates,
        flights_found=flights_found, flight_status=flight.get("status", "—"),
        fare_txt=fare_txt, b_status=b_status, budget=budget, weather=weather,
        itin=itin, inc_count=inc_count, sec_status=sec_status, report=report)
    return _render_page("Overview", "overview", body)


@app.route("/flights")
def flights_page():
    if not _require_user():
        return redirect(url_for("login_page"))
    data = _load_json("flight_result.json") or {}
    origin_full = format_city(data.get("origin_iata"))
    dest_full = format_city(data.get("destination_iata"))
    flights = data.get("flights") if isinstance(data.get("flights"), list) else []
    fare = data.get("fare_estimate")
    curr = data.get("currency")
    fare_txt = f"{fare} {curr} (Indicative, unverified)" if fare not in (None, "Not available", "") else "Not available"

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 4 of 9 &bull; Flight Agent (Muqadas Fatima)</div>
      <h1>{{ origin_full }} &rarr; {{ dest_full }}</h1>
      <p class="subtitle">Status: <strong>{{ data.get('status', 'Not run') }}</strong> &bull; Indicative Fare: <strong>{{ fare_txt }}</strong></p>

      {% if data.get('error') not in (None, 'Not available', '') %}
        <div class="alert alert-error">{{ data.get('error') }}</div>
      {% endif %}

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Airline</th>
              <th>Flight #</th>
              <th>Route</th>
              <th>Scheduled Departure</th>
              <th>Scheduled Arrival</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {% for f in flights %}
              <tr>
                <td><strong>{{ f.get('airline', '—') }}</strong></td>
                <td>{{ f.get('flight_number', '—') }}</td>
                <td>{{ f.get('route', '—') }}</td>
                <td>{{ (f.get('departure') or {}).get('scheduled_time', '—') }}</td>
                <td>{{ (f.get('arrival') or {}).get('scheduled_time', '—') }}</td>
                <td><span class="badge badge-blue">{{ f.get('flight_status', '—') }}</span></td>
              </tr>
            {% else %}
              <tr><td colspan="6" style="color:var(--muted);">No flight records available yet.</td></tr>
            {% endfor %}
          </tbody>
        </table>
      </div>

      {% if data.get('limitations') %}
        <div class="card card-muted" style="margin-top:16px; margin-bottom:0;">
          <strong style="font-size:13px;">Notes &amp; Limitations</strong>
          <ul style="margin:8px 0 0; padding-left:18px; font-size:13px; color:var(--muted);">
            {% for l in data['limitations'] %}<li>{{ l }}</li>{% endfor %}
          </ul>
        </div>
      {% endif %}

      <div class="page-nav">
        <a href="/overview" class="btn btn-outline">&larr; Overview</a>
        <a href="/hotels" class="btn btn-primary">Next: Hotels &rarr;</a>
      </div>
    </div>
    """, data=data, origin_full=origin_full, dest_full=dest_full, flights=flights, fare_txt=fare_txt)
    return _render_page("Flights", "flights", body)


@app.route("/hotels")
def hotels_page():
    if not _require_user():
        return redirect(url_for("login_page"))
    data = _load_json("hotel_result.json") or {}
    hotels = data.get("hotel") if isinstance(data.get("hotel"), list) else []
    loc_full = format_city(data.get("location"))

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 5 of 9 &bull; Hotel Agent (Ruhma Fatima)</div>
      <h1>Hotels in {{ loc_full }}</h1>
      <p class="subtitle">Found <strong>{{ hotels|length }}</strong> property candidate(s) for {{ data.get('nights', '—') }} night(s). Click "Details" to read full snippet.</p>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Property Name</th>
              <th>Source</th>
              <th>Matched Amenities</th>
              <th>Indicative Price</th>
              <th>Verified</th>
              <th>Details</th>
            </tr>
          </thead>
          <tbody>
            {% for h in hotels %}
              <tr>
                <td><strong>{{ h.get('hotel_name', 'Unnamed') }}</strong></td>
                <td><a href="{{ h.get('source', '#') }}" target="_blank" style="color:var(--primary); text-decoration:underline;">{{ h.get('source_domain', 'Link') }}</a></td>
                <td>{{ (h.get('matched_amenities') or [])|join(', ') or '—' }}</td>
                <td>{{ h.get('indicative_price', 'Not available') }}</td>
                <td><span class="badge {{ 'badge-teal' if h.get('price_verified') in (True, 'Yes') else 'badge-slate' }}">{{ 'Yes' if h.get('price_verified') in (True, 'Yes') else 'No' }}</span></td>
                <td><button type="button" class="btn btn-secondary btn-sm" onclick="toggleRow('hd-{{ loop.index }}')">View</button></td>
              </tr>
              <tr id="hd-{{ loop.index }}" style="display:none; background:#f8fafc;">
                <td colspan="6" style="font-size:13px; color:var(--muted);">
                  <strong>Snippet:</strong> {{ h.get('description', '') }}
                </td>
              </tr>
            {% else %}
              <tr><td colspan="6" style="color:var(--muted);">No hotel results loaded yet.</td></tr>
            {% endfor %}
          </tbody>
        </table>
      </div>

      <div class="page-nav">
        <a href="/flights" class="btn btn-outline">&larr; Flights</a>
        <a href="/budget" class="btn btn-primary">Next: Weather &amp; Budget &rarr;</a>
      </div>
    </div>
    <script>
      function toggleRow(id) {
        var el = document.getElementById(id);
        el.style.display = (el.style.display === 'none') ? 'table-row' : 'none';
      }
    </script>
    """, data=data, hotels=hotels, loc_full=loc_full)
    return _render_page("Hotels", "hotels", body)


@app.route("/budget")
def budget_page():
    if not _require_user():
        return redirect(url_for("login_page"))
    weather = _load_json("weather_result.json") or {}
    budget = _load_json("budget_result.json") or {}
    advice = budget.get("ai_advice") if isinstance(budget.get("ai_advice"), dict) else None

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 6 of 9 &bull; Weather &amp; Budget</div>
      <h1>Weather Forecast &amp; Cost Breakdown</h1>

      <div class="card card-muted" style="margin-top:14px;">
        <h2>Weather Forecast (Nisma Irfan)</h2>
        {% for note in (weather.get('agent_notes') or ['No weather forecast available yet.']) %}
          <p style="margin:0; font-size:14px;">{{ note }}</p>
        {% endfor %}
      </div>

      <div class="card card-muted">
        <h2>Budget Breakdown (Khadija Asghar)</h2>
        {% if budget %}
          <table>
            <tbody>
              <tr><th>Budget Status</th><td><span class="badge {{ 'badge-teal' if budget.get('budget_status')=='WITHIN_BUDGET' else ('badge-red' if budget.get('budget_status')=='OVER_BUDGET' else 'badge-amber') }}">{{ budget.get('budget_status', 'Not available') }}</span></td></tr>
              <tr><th>Your Total Budget</th><td>{{ budget.get('user_budget') }} {{ budget.get('currency') }}</td></tr>
              <tr><th>Trip Nights</th><td>{{ budget.get('trip_nights') }}</td></tr>
              <tr><th>Flight Cost</th><td>{{ budget.get('flight_cost', 'Not available') }}</td></tr>
              <tr><th>Hotel Cost</th><td>{{ budget.get('hotel_cost', 'Not available') }}</td></tr>
              <tr><th>Other Planned Costs</th><td>{{ budget.get('other_planned_cost_total') }} {{ budget.get('currency') }}</td></tr>
              <tr><th>Estimated Known Total</th><td>{{ budget.get('estimated_known_total') }}</td></tr>
              <tr><th>Remaining Budget</th><td>{{ budget.get('remaining_budget_after_known_costs') }}</td></tr>
            </tbody>
          </table>
          {% if budget.get('missing_costs') %}
            <div style="margin-top:12px;">
              <strong style="font-size:13px; color:var(--amber);">Missing / Unconfirmed Costs:</strong>
              <ul style="margin:6px 0 0; padding-left:18px; font-size:13px;">
                {% for m in budget['missing_costs'] %}<li>{{ m }}</li>{% endfor %}
              </ul>
            </div>
          {% endif %}
        {% else %}
          <p style="color:var(--muted);">No budget calculation available yet.</p>
        {% endif %}
      </div>

      {% if advice %}
        <div class="card card-muted" style="margin-bottom:0;">
          <h2>AI Advisory ({{ advice.get('source', 'rule_based') }})</h2>
          <p style="font-size:14px;">{{ advice.get('summary', '') }}</p>
          {% if advice.get('suggestions') %}
            <strong style="font-size:13px;">Suggestions:</strong>
            <ul style="margin:6px 0 0; padding-left:18px; font-size:13px;">
              {% for s in advice['suggestions'] %}<li>{{ s }}</li>{% endfor %}
            </ul>
          {% endif %}
        </div>
      {% endif %}

      <div class="page-nav">
        <a href="/hotels" class="btn btn-outline">&larr; Hotels</a>
        <a href="/itinerary" class="btn btn-primary">Next: Day-by-Day Plan &rarr;</a>
      </div>
    </div>
    """, weather=weather, budget=budget, advice=advice)
    return _render_page("Weather & Budget", "budget", body)


@app.route("/itinerary")
def itinerary_page():
    if not _require_user():
        return redirect(url_for("login_page"))
    itin = _load_json("itinerary_result.json") or {}
    dest_full = format_city(itin.get("destination"))

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 7 of 9 &bull; Itinerary Agent (Khadija Asghar)</div>
      <h1>{{ dest_full }} &mdash; {{ itin.get('trip_duration_days', '—') }} Day Plan</h1>
      <p class="subtitle">{{ itin.get('trip_overview', 'Run the planner to generate your day-by-day schedule.') }}</p>

      {% for d in (itin.get('daily_schedule') or []) %}
        <div class="card card-muted">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:10px;">
            <h2 style="margin:0;">Day {{ d.get('day') }}: {{ d.get('theme', '') }}</h2>
            <span class="badge badge-blue">{{ d.get('date', '') }}</span>
          </div>
          <div style="display:grid; gap:8px; font-size:14px;">
            <div><span class="badge badge-blue">Morning</span> {{ d.get('morning', '—') }}</div>
            <div><span class="badge badge-amber">Afternoon</span> {{ d.get('afternoon', '—') }}</div>
            <div><span class="badge badge-teal">Evening</span> {{ d.get('evening', '—') }}</div>
          </div>
          <div style="margin-top:10px; font-size:12px; color:var(--muted);">
            <strong>Weather:</strong> {{ d.get('weather_consideration', '—') }} &bull;
            <strong>Accommodation:</strong> {{ d.get('accommodation', '—') }}
          </div>
        </div>
      {% endfor %}

      {% if itin.get('packing_tips') or itin.get('budget_notes') %}
        <div class="grid-2">
          {% if itin.get('packing_tips') %}
            <div class="card card-muted" style="margin:0;">
              <h2>Packing Tips</h2>
              <ul style="margin:0; padding-left:18px; font-size:13px;">
                {% for t in itin['packing_tips'] %}<li>{{ t }}</li>{% endfor %}
              </ul>
            </div>
          {% endif %}
          {% if itin.get('budget_notes') %}
            <div class="card card-muted" style="margin:0;">
              <h2>Budget Notes</h2>
              <ul style="margin:0; padding-left:18px; font-size:13px;">
                {% for n in itin['budget_notes'] %}<li>{{ n }}</li>{% endfor %}
              </ul>
            </div>
          {% endif %}
        </div>
      {% endif %}

      <div class="page-nav">
        <a href="/budget" class="btn btn-outline">&larr; Weather &amp; Budget</a>
        <a href="/security" class="btn btn-primary">Next: Security Report &rarr;</a>
      </div>
    </div>
    """, itin=itin, dest_full=dest_full)
    return _render_page("Day-by-Day Plan", "itinerary", body)


@app.route("/security", methods=["GET", "POST"])
def security_page():
    if not _require_user():
        return redirect(url_for("login_page"))

    notice = ""
    if request.method == "POST":
        action = request.form.get("action")
        if action == "run_security":
            with _STATE_LOCK:
                if not PIPELINE_STATE["running"]:
                    PIPELINE_STATE["running"] = True
                    PIPELINE_STATE["percent"] = 10
                    PIPELINE_STATE["message"] = "Starting Security Audit (Phases 8-11)..."
                    PIPELINE_STATE["error"] = None
                    PIPELINE_STATE["logs"] = []
                    PIPELINE_STATE["phases"] = {
                        num: ("Queued" if num in ("8", "9", "10", "11") else "Skipped")
                        for num, _ in PHASE_TITLES
                    }
                    t = threading.Thread(
                        target=_run_pipeline_bg,
                        args=("security", {"use_ai": True}, session["user"], session.get("login_request_id")),
                        daemon=True,
                    )
                    t.start()
            return redirect(url_for("progress_page"))
        elif action == "archive_logs":
            log_file = ingest_agent.LOG_FILE
            if log_file.exists() and log_file.stat().st_size > 0:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                archive_path = log_file.parent / f"security_logs_archive_{stamp}.jsonl"
                log_file.replace(archive_path)
                notice = f"Old logs archived to {archive_path.name}. Starting a fresh clean audit chain."
            else:
                notice = "Audit log file is already clean."

    report = _load_json("security_incident_report.json") or {}
    incidents = report.get("incident_reports") if isinstance(report.get("incident_reports"), list) else []

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 8 of 9 &bull; SOC Security Monitoring</div>
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <h1 style="margin:0;">Security Incident Report</h1>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <form method="post" style="display:inline;">
            <button type="submit" name="action" value="run_security" class="btn btn-primary btn-sm">Run Security Audit Now</button>
          </form>
          <form method="post" style="display:inline;">
            <button type="submit" name="action" value="archive_logs" class="btn btn-outline btn-sm">Archive Old Logs</button>
          </form>
          <a href="/export-report" class="btn btn-secondary btn-sm">Download Report JSON</a>
        </div>
      </div>

      {% if notice %}
        <div class="alert alert-success" style="margin-top:14px;">{{ notice }}</div>
      {% endif %}

      <p class="subtitle" style="margin-top:8px;">
        Status: <strong>{{ report.get('overall_security_status', 'Not audited yet') }}</strong> &bull;
        Events Analyzed: <strong>{{ report.get('total_events_analyzed', 0) }}</strong> &bull;
        Incidents: <strong>{{ report.get('total_incidents_reported', 0) }}</strong>
      </p>

      {% if incidents %}
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Incident ID</th>
                <th>Severity</th>
                <th>Category</th>
                <th>Pattern</th>
                <th>Recommended Response</th>
              </tr>
            </thead>
            <tbody>
              {% for inc in incidents %}
                <tr>
                  <td><strong>{{ inc.get('incident_id') }}</strong></td>
                  <td><span class="badge {{ 'badge-red' if inc.get('severity') in ('Critical','High') else 'badge-amber' }}">{{ inc.get('severity') }}</span></td>
                  <td>{{ inc.get('category') }}</td>
                  <td>{{ inc.get('detection_pattern') }}</td>
                  <td>{{ inc.get('recommended_response') }}</td>
                </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
      {% else %}
        <div class="alert alert-success">No security incidents detected — system posture is normal.</div>
      {% endif %}

      <div class="page-nav">
        <a href="/itinerary" class="btn btn-outline">&larr; Day-by-Day Plan</a>
        <a href="/logs" class="btn btn-primary">Next: Logs &amp; JSON &rarr;</a>
      </div>
    </div>
    """, report=report, incidents=incidents, notice=notice)
    return _render_page("Security Report", "security", body)


@app.route("/export-report")
def export_report_route():
    report = _load_json("security_incident_report.json") or {"status": "no_report"}
    return Response(
        json.dumps(report, indent=4, ensure_ascii=False, default=str),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=security_incident_report.json"},
    )


@app.route("/logs")
def logs_page():
    if not _require_user():
        return redirect(url_for("login_page"))

    json_files = [
        "travel_summary.json", "flight_result.json", "hotel_result.json",
        "weather_result.json", "budget_result.json", "itinerary_result.json",
        "detection_findings.json", "classified_incidents.json", "security_incident_report.json",
    ]
    selected = request.args.get("file", "travel_summary.json")
    if selected not in json_files:
        selected = "travel_summary.json"
    data = _load_json(selected)
    json_str = json.dumps(data, indent=4, ensure_ascii=False, default=str) if data is not None else f"{selected} has not been generated yet."

    with _STATE_LOCK:
        logs_text = "\n".join(PIPELINE_STATE["logs"]) or "No console logs captured in this session yet."

    body = render_template_string("""
    <div class="card">
      <div class="eyebrow">Page 9 of 9 &bull; Developer &amp; Audit Inspector</div>
      <h1>Live Logs &amp; Saved JSON Files</h1>

      <form method="get" style="display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:16px;">
        <label class="field-label" style="margin:0;">Inspect File:</label>
        <select name="file" style="width:auto; min-width:260px;" onchange="this.form.submit()">
          {% for f in json_files %}
            <option value="{{ f }}" {{ 'selected' if f == selected else '' }}>{{ f }}</option>
          {% endfor %}
        </select>
        <button type="submit" class="btn btn-secondary btn-sm">Load</button>
      </form>

      <div class="grid-2">
        <div>
          <h2>Session Console Output</h2>
          <pre class="console">{{ logs_text }}</pre>
        </div>
        <div>
          <h2>{{ selected }}</h2>
          <pre class="console">{{ json_str }}</pre>
        </div>
      </div>

      <div class="page-nav">
        <a href="/security" class="btn btn-outline">&larr; Security Report</a>
        <a href="/plan" class="btn btn-primary">Plan Another Trip &rarr;</a>
      </div>
    </div>
    """, json_files=json_files, selected=selected, json_str=json_str, logs_text=logs_text)
    return _render_page("Logs & JSON", "logs", body)


def main():
    port = int(os.getenv("WEB_PORT", "5000"))
    url = f"http://127.0.0.1:{port}"
    print(f"[WEB UI] Starting Secure AI Travel Planner at {url}")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()



