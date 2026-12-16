# IS_Project# Secure Multi-Agent AI Travel Planner

A Python-based travel planning system that combines specialized AI-assisted agents with a security monitoring pipeline. The application collects trip details, searches for travel information, estimates and validates known costs, creates a day-by-day itinerary, and monitors application events for suspicious activity.

> **Important:** Flight fares, hotel prices, and availability gathered from public web snippets are indicative only. They are not booking confirmations. The budget engine keeps unverified or missing costs explicit rather than treating them as confirmed or zero.

## Project at a Glance

- **Travel planning:** Flight, hotel, weather, budget, and itinerary agents.
- **Security gateway:** Input validation, login checks, account lock tracking, and audit logging.
- **Security monitoring:** Ingest → Detect → Classify → Report.
- **AI safety:** Sanitization, prompt hardening, strict output validation, and rule-based fallbacks.
- **Web interface:** Flask pages for trip input, progress, results, and security reports.
- **Persistence:** JSON result files and JSONL audit logs.

## Architecture

```text
                         USER
                           |
                           v
                  Flask Web Application
                       web_app.py
                           |
                           v
                 Input Validation / Gateway
                     ingest_agent.py
                           |
             +-------------+--------------+
             |             |              |
             v             v              v
        Flight Agent   Hotel Agent    Weather Agent
        flight_agent   hotel_agent    weather_agent
             |             |              |
             +-------------+--------------+
                           |
                           v
                     Budget Agent
                    budget_agent.py
                           |
                           v
                    Itinerary Agent
                   itinerary_agent.py
                           |
                           v
                 Output Guardrails / Summary
                        main.py
                           |
                           v
                    data/*.json


        Security Monitoring Pipeline
        -----------------------------
        Audit Logs --> Ingest --> Detect --> Classify --> Report
                       |          |          |          |
                       v          v          v          v
                    Validated  Findings  Incidents  Final Report
                     Events                           + SHA-256
```

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| Web application | Flask |
| AI assistance | Groq API through LangChain |
| External travel data | AviationStack, Tavily, OpenWeather |
| Validation | Pydantic and project-specific validation rules |
| Security / integrity | SHA-256 hash chaining, sanitization, rule-based detection |
| Data storage | JSON and JSONL files |
| Configuration | Environment variables with `python-dotenv` |

## Repository Structure

```text
Secure-AI-Travel-Planner/
├── ai_guard.py
├── main.py
├── web_app.py
├── ingest_agent.py
├── flight_agent.py
├── hotel_agent.py
├── weather_agent.py
├── budget_agent.py
├── itinerary_agent.py
├── detect_agent.py
├── classify_agent.py
├── report_agent.py
├── data/
│   ├── budget_result.json
│   ├── classified_incidents.json
│   ├── detection_findings.json
│   ├── flight_result.json
│   ├── hotel_result.json
│   ├── itinerary_result.json
│   ├── security_incident_report.json
│   ├── security_logs.jsonl
│   ├── travel_summary.json
│   └── weather_result.json
└── logs/
    ├── account_locks.json
    ├── security_logs.jsonl
    └── validated_events.json
```

The `data/` and `logs/` files are runtime outputs and may be refreshed when the application runs.

## Agent Responsibilities

| Module | Responsibility |
|---|---|
| `web_app.py` | Flask interface, user sessions, trip form, progress updates, and result pages |
| `main.py` | Coordinates the travel and security workflows and saves consolidated outputs |
| `ingest_agent.py` | Validates and ingests events, verifies log integrity, and records authentication activity |
| `flight_agent.py` | Resolves locations to IATA codes and retrieves flight schedule/status information |
| `hotel_agent.py` | Searches for hotel candidates and extracts relevant property details |
| `weather_agent.py` | Retrieves weather information and prepares travel/packing guidance |
| `budget_agent.py` | Calculates known costs and reports missing or unverified amounts |
| `itinerary_agent.py` | Creates a structured day-by-day travel plan |
| `detect_agent.py` | Applies rules to identify suspicious event patterns |
| `classify_agent.py` | Categorizes findings and assigns severity |
| `report_agent.py` | Correlates incidents, masks identifying information, and creates an integrity-hashed report |
| `ai_guard.py` | Sanitizes untrusted content and validates AI-generated output |

## How It Works

### 1. Travel planning workflow

1. The user enters origin, destination, travel dates, budget, preferences, and any additional planned costs.
2. The request is validated and assigned a unique request ID.
3. The Flight Agent searches for flight schedule/status information and may retrieve an indicative fare estimate.
4. The Hotel Agent searches for accommodation candidates and extracts amenities and any price mentions.
5. The Weather Agent retrieves current weather information for the destination.
6. The Budget Agent calculates the known costs, remaining budget, and missing cost information.
7. The Itinerary Agent prepares a day-by-day plan using the trip dates and available travel context.
8. The orchestrator validates and saves the combined travel summary.

### 2. Security monitoring workflow

1. Application events are written to audit logs.
2. The Ingest Agent verifies the SHA-256 hash chain and validates event structure.
3. The Detect Agent checks validated events for suspicious patterns.
4. The Classify Agent assigns incident categories and severity.
5. The Report Agent correlates evidence, masks email addresses, and generates a final report with an integrity hash.

### 3. AI safety approach

AI-generated content is treated as advisory, not as the authority for security or financial decisions.

- External text is sanitized before it is passed to an LLM.
- Untrusted content is separated from system instructions.
- AI responses are checked for the expected structure and unsafe content.
- Rule-based calculations and security severity decisions remain authoritative.
- Safe fallback behavior is used when an AI service is unavailable or its output fails validation.

## Setup

### Requirements

- Python 3.10 or later is recommended.
- Internet connection for external API-backed features.
- API keys for the external services you intend to use.

### 1. Clone the repository

```bash
git clone https://github.com/khadijasghar/IS_Project.git
cd IS_Project/Secure-AI-Travel-Planner
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install flask python-dotenv requests pydantic langchain-core langchain-groq
```

### 4. Configure environment variables

Create a local file named `.env` in this project folder. Add your own API keys:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key

AI_AGENTS_ENABLED=true
WEB_PORT=5000
```

Only configure the services you plan to use. Some features may return limited results or fallback output when an API key is missing.

**Never commit `.env` or publish API keys.** Keep `.env` in `.gitignore`. If a key has accidentally been pushed to a public repository, revoke/rotate it with the provider.

## Run the Application

From the `Secure-AI-Travel-Planner` directory:

```powershell
python web_app.py
```

Then open:

```text
http://127.0.0.1:5000
```

The Flask interface provides pages for trip details, pipeline progress, overview, flights, hotels, weather and budget, itinerary, security report, and logs/results.

To run the backend workflow directly, inspect the command-line entry point in `main.py` and use the invocation supported by the current version of that file.

## Output Files

### Travel results (`data/`)

| File | Contents |
|---|---|
| `flight_result.json` | Flight search response and available schedule/fare details |
| `hotel_result.json` | Hotel candidates and extracted details |
| `weather_result.json` | Weather information and related notes |
| `budget_result.json` | Budget status, known costs, missing costs, and advisory |
| `itinerary_result.json` | Day-by-day travel plan |
| `travel_summary.json` | Consolidated travel result |
| `detection_findings.json` | Suspicious-pattern detection findings |
| `classified_incidents.json` | Categorized incidents and severity |
| `security_incident_report.json` | Correlated security report |

### Security records (`logs/`)

| File | Contents |
|---|---|
| `security_logs.jsonl` | Raw audit events |
| `validated_events.json` | Validated/normalized security events |
| `account_locks.json` | Account lock and failed-login state |

## Important Design Notes and Limitations

- A search result is not a booking. Flight fares and hotel prices/availability must be confirmed with the relevant provider.
- The budget result can be `INCOMPLETE` when essential prices are unavailable or unverified. This is intentional; missing costs are not silently counted as zero.
- Weather data represents the provider's available forecast/current conditions and may not cover every date of a longer trip.
- AI advice depends on the configured LLM service. Core rule-based checks and fallbacks are designed to continue when AI is unavailable.
- Security detection is based on implemented rules and available logs; it should be treated as a project demonstration, not a replacement for a production security monitoring platform.
- Before deployment, replace demonstration authentication settings, configure secure secret management, use a production WSGI server, and review session/security configuration.

## Project Working Report

The accompanying [`PROJECT_WORKING_REPORT.md`](PROJECT_WORKING_REPORT.md) documents the system's detailed phases, agent-by-agent workflow, security controls, generated outputs, and expected demo behavior.

## Academic Project

Developed as a Secure Multi-Agent AI Travel Planner project for the Department of Computer Science, University of Sargodha.

The codebase separates travel responsibilities into focused agents and combines them with a security pipeline to demonstrate validation, traceability, AI guardrails, and structured reporting.
