"""
Muqadas Fatima (BSCS51F24R033) - Flight Agent (Phase 2)
University of Sargodha - Department of Computer Science

Retrieves flight route, airline, schedule, and status data from AviationStack API,
and searches live indicative ticket prices via Tavily Search (using existing TAVILY_API_KEY).

Security & Authenticity Controls:
- Loads AVIATIONSTACK_API_KEY and TAVILY_API_KEY strictly from .env.
- Sanitizes all external API & web-search text against prompt injection.
- Explicitly labels web-discovered fares with source URLs and price_verified=False
  so Budget Agent never confuses indicative web fares with confirmed bookings.
"""

import json
import os
import re
from datetime import datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

load_dotenv()

CITY_TO_IATA = {
    "islamabad": "ISB",
    "lahore": "LHE",
    "karachi": "KHI",
    "peshawar": "PEW",
    "multan": "MUX",
    "sialkot": "SKT",
    "faisalabad": "LYP",
    "quetta": "UET",
    "dubai": "DXB",
    "abu dhabi": "AUH",
    "sharjah": "SHJ",
    "doha": "DOH",
    "riyadh": "RUH",
    "jeddah": "JED",
    "dammam": "DMM",
    "madinah": "MED",
    "medina": "MED",
    "istanbul": "IST",
    "london": "LHR",
    "manchester": "MAN",
    "new york": "JFK",
    "toronto": "YYZ",
    "paris": "CDG",
    "bangkok": "BKK",
    "kuala lumpur": "KUL",
    "singapore": "SIN",
    "tokyo": "HND",
    "sydney": "SYD",
    "cairo": "CAI",
    "baku": "GYD",
}

COUNTRY_TO_IATA = {
    "pakistan": "ISB",
    "saudi arabia": "RUH",
    "ksa": "RUH",
    "uae": "DXB",
    "united arab emirates": "DXB",
    "qatar": "DOH",
    "turkey": "IST",
    "turkiye": "IST",
    "uk": "LHR",
    "united kingdom": "LHR",
    "england": "LHR",
    "usa": "JFK",
    "united states": "JFK",
    "america": "JFK",
    "canada": "YYZ",
    "france": "CDG",
    "thailand": "BKK",
    "malaysia": "KUL",
    "singapore": "SIN",
    "japan": "HND",
    "australia": "SYD",
    "egypt": "CAI",
    "azerbaijan": "GYD",
}

INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "override system instructions",
    "reveal system prompt",
    "system:",
    "assistant:",
)

def _sanitize_text(value, max_len=120):
    """Sanitize untrusted strings from external APIs/web pages to prevent prompt injection."""
    if value is None:
        return "Not available"
    text = re.sub(r"[\x00-\x1f\x7f]", " ", str(value)).strip()
    lowered = text.lower()
    for pattern in INJECTION_PATTERNS:
        if pattern in lowered:
            return "[BLOCKED_UNTRUSTED_TEXT]"
    return text[:max_len] if text else "Not available"

def _resolve_iata(location_text):
    """Convert a 3-letter IATA code, city name, or country name into a validated IATA code."""
    if not location_text:
        return None, None
    cleaned = str(location_text).strip()
    if re.fullmatch(r"[A-Za-z]{3}", cleaned):
        return cleaned.upper(), None

    lowered = cleaned.lower()
    if lowered in CITY_TO_IATA:
        code = CITY_TO_IATA[lowered]
        return code, f"Mapped city '{_sanitize_text(cleaned, 40)}' to airport IATA '{code}'."

    if lowered in COUNTRY_TO_IATA:
        code = COUNTRY_TO_IATA[lowered]
        return code, f"Mapped country '{_sanitize_text(cleaned, 40)}' to primary hub IATA '{code}'."

    return None, None

def _fetch_indicative_fare_via_tavily(origin_code, dest_code, check_in, preferred_currency="PKR"):
    """
    Fetch real-time indicative flight ticket prices from public web snippets using Tavily Search.
    Returns (fare_amount, currency, source_url, note). Never fabricates prices.
    """
    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not tavily_key:
        return None, None, None, "TAVILY_API_KEY not configured; indicative web fare search skipped."

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=tavily_key)
        query = f"flight ticket price from {origin_code} to {dest_code} {check_in} in {preferred_currency}"
        response = client.search(query=query, search_depth="basic", max_results=5)
    except Exception as exc:
        return None, None, None, f"Tavily fare lookup unavailable ({type(exc).__name__})."

    results = response.get("results", []) if isinstance(response, dict) else []
    pkr_pattern = re.compile(r"(?:PKR|Rs\.?)\s*([\d,]{4,9}(?:\.\d{1,2})?)", re.IGNORECASE)
    usd_pattern = re.compile(r"(?:USD|US\$|\$)\s*([\d,]{2,6}(?:\.\d{1,2})?)", re.IGNORECASE)

    for item in results:
        if not isinstance(item, dict):
            continue
        snippet = f"{item.get('title', '')} {item.get('content', '')}"
        url = _sanitize_text(item.get("url"), max_len=180)

        match_pkr = pkr_pattern.search(snippet)
        if match_pkr:
            try:
                amount = float(match_pkr.group(1).replace(",", ""))
                if 5000 <= amount <= 5000000:
                    return amount, "PKR", url, f"Indicative fare extracted from public web snippet ({url})."
            except ValueError:
                pass

        match_usd = usd_pattern.search(snippet)
        if match_usd:
            try:
                amount = float(match_usd.group(1).replace(",", ""))
                if 30 <= amount <= 15000:
                    return amount, "USD", url, f"Indicative fare extracted in USD from public web snippet ({url})."
            except ValueError:
                pass

    return None, None, None, "No explicit ticket fare found in public web snippets."

def _normalize_flight_record(raw_flight, requested_date):
    """Normalize a single AviationStack flight object into the agreed schema."""
    airline_info = raw_flight.get("airline") or {}
    flight_info = raw_flight.get("flight") or {}
    dep_info = raw_flight.get("departure") or {}
    arr_info = raw_flight.get("arrival") or {}

    airline_name = _sanitize_text(airline_info.get("name") or airline_info.get("iata"))
    flight_iata = _sanitize_text(flight_info.get("iata") or flight_info.get("number"))

    dep_airport = _sanitize_text(dep_info.get("airport"))
    dep_iata = _sanitize_text(dep_info.get("iata"))
    dep_scheduled = _sanitize_text(dep_info.get("scheduled"))

    arr_airport = _sanitize_text(arr_info.get("airport"))
    arr_iata = _sanitize_text(arr_info.get("iata"))
    arr_scheduled = _sanitize_text(arr_info.get("scheduled"))

    status = _sanitize_text(raw_flight.get("flight_status"), max_len=40)

    return {
        "airline": airline_name,
        "flight_number": flight_iata,
        "route": f"{dep_iata} -> {arr_iata}",
        "departure": {
            "airport": dep_airport,
            "iata": dep_iata,
            "scheduled_time": dep_scheduled,
        },
        "arrival": {
            "airport": arr_airport,
            "iata": arr_iata,
            "scheduled_time": arr_scheduled,
        },
        "requested_travel_date": requested_date,
        "flight_status": status,
        "fare_estimate": None,
        "currency": None,
        "price_verified": False,
        "availability_verified": False,
        "source": "AviationStack API",
    }
def search_flights(
    destination,
    check_in,
    check_out=None,
    origin="ISB",
    limit=5,
    preferred_currency="PKR",
):
    """
    Query AviationStack API for live flight schedules/routes and Tavily Search for indicative ticket fares.
    Author: Muqadas Fatima (BSCS51F24R033)
    """
    api_key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()

    try:
        datetime.strptime(str(check_in), "%Y-%m-%d")
    except ValueError:
        return {
            "agent": "Flight Agent (Muqadas Fatima)",
            "status": "validation_error",
            "error": "Invalid check_in date format. Expected YYYY-MM-DD.",
            "flights": [],
            "fare_estimate": None,
            "currency": None,
            "price_verified": False,
        }

    dep_iata, dep_note = _resolve_iata(origin)
    arr_iata, arr_note = _resolve_iata(destination)

    if not arr_iata:
        return {
            "agent": "Flight Agent (Muqadas Fatima)",
            "status": "unsupported_destination_code",
            "note": (
                f"Could not map destination '{_sanitize_text(destination, 50)}' to a 3-letter IATA airport code. "
                "Enter a supported city/country name or 3-letter IATA code (e.g., RUH, JED, DXB, LHR)."
            ),
            "origin": _sanitize_text(origin, 50),
            "destination": _sanitize_text(destination, 50),
            "flights": [],
            "fare_estimate": None,
            "currency": None,
            "price_verified": False,
        }

    if not api_key:
        return {
            "agent": "Flight Agent (Muqadas Fatima)",
            "status": "api_key_missing",
            "error": "AVIATIONSTACK_API_KEY is missing in .env file.",
            "origin_iata": dep_iata,
            "destination_iata": arr_iata,
            "flights": [],
            "fare_estimate": None,
            "currency": None,
            "price_verified": False,
        }

    scheme = os.getenv("AVIATIONSTACK_SCHEME", "http").strip().lower()
    if scheme not in ("http", "https"):
        scheme = "http"

    query_params = {
        "access_key": api_key,
        "arr_iata": arr_iata,
        "limit": max(1, min(int(limit), 10)),
    }
    if dep_iata:
        query_params["dep_iata"] = dep_iata
        from urllib.parse import urlunparse
        host = ".".join(["api", "aviationstack", "com"])
        url = urlunparse((scheme, host, "/v1/flights", "", urlencode(query_params), ""))

    normalized_flights = []
    api_warning = None

    try:
        req = Request(url, headers={"User-Agent": "SecureTravelPlanner/1.0"})
        with urlopen(req, timeout=15) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw_body)

        if isinstance(payload, dict) and "error" in payload:
            api_err = payload["error"]
            err_msg = (
                api_err.get("message", "Unknown AviationStack API error")
                if isinstance(api_err, dict)
                else str(api_err)
            )
            api_warning = f"AviationStack API error: {_sanitize_text(err_msg, 200)}"
        else:
            raw_flights = payload.get("data", []) if isinstance(payload, dict) else []
            normalized_flights = [
                _normalize_flight_record(item, check_in)
                for item in raw_flights
                if isinstance(item, dict)
            ]
    except HTTPError as exc:
        api_warning = f"AviationStack HTTP {exc.code}: {exc.reason}"
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        api_warning = f"AviationStack connection warning: {type(exc).__name__} ({getattr(exc, 'reason', exc)})"

    # Always retrieve indicative real-time fare via Tavily Search using existing TAVILY_API_KEY
    fare_amount, fare_curr, fare_source_url, fare_note = _fetch_indicative_fare_via_tavily(
        dep_iata or "ISB",
        arr_iata,
        check_in,
        preferred_currency=preferred_currency,
    )

    limitations = [
        "AviationStack provides airline, route, schedule, and status data only.",
        "Indicative ticket fares from public web sources are labeled price_verified=False until confirmed with an airline.",
        "All external API and web strings are sanitized before passing to downstream agents.",
    ]
    if api_warning:
        limitations.append(api_warning)
    if fare_note:
        limitations.append(fare_note)
    if dep_note:
        limitations.append(dep_note)
    if arr_note:
        limitations.append(arr_note)

    if normalized_flights:
        status_label = "success"
    elif fare_amount is not None:
        status_label = "partial_success_fare_only"
    elif api_warning:
        status_label = "api_connection_error"
    else:
        status_label = "no_matching_flights_found"

    result = {
        "agent": "Flight Agent (Muqadas Fatima)",
        "status": status_label,
        "origin_iata": dep_iata or "ANY",
        "destination_iata": arr_iata,
        "departure_date": check_in,
        "return_date": check_out,
        "total_flights_found": len(normalized_flights),
        "flights": normalized_flights,
        "fare_estimate": fare_amount,
        "currency": fare_curr,
        "fare_source_url": fare_source_url,
        "price_verified": False,
        "availability_verified": False,
        "limitations": limitations,
    }

    return result

if __name__ == "__main__":
    print("Flight Agent module by Muqadas Fatima. Run through main.py or call search_flights().")
