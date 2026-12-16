"""
Ruhma - Hotel Agent
Searches for individual hotels and guest houses with Tavily.

Compatibility:
- Keeps the existing search_hotels(...) function signature.
- Keeps the top-level JSON keys used by main.py and Budget Agent.
- Search snippets are leads, not independent verification.
- Prices, availability, and amenities are never marked verified
  unless a reliable date/room-specific booking source confirms them.
"""

import json
import os
import re
import urllib.request
import urllib.error
from urllib.parse import urlparse
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

TAVILY_URL = "https://api.tavily.com/search"

# Requested amenities are matched using specific phrases. Avoid broad terms
# such as "mirror" or "furniture" for aesthetic mirror/furnished room.
AMENITY_ALIASES = {
    "wifi": ["free wifi", "wifi", "wi-fi", "wireless internet"],
    "free wifi": ["free wifi", "complimentary wifi", "free wi-fi", "wifi is free"],
    "parking": ["parking", "car park", "free parking", "private parking"],
    "swimming pool": ["swimming pool", "outdoor pool", "indoor pool"],
    "ac": ["air conditioning", "air-conditioned", "aircon"],
    "air conditioning": ["air conditioning", "air-conditioned", "aircon"],
    "breakfast": ["breakfast", "complimentary breakfast"],
    "free breakfast": ["free breakfast", "complimentary breakfast", "breakfast included"],
    "gym": ["gym", "fitness centre", "fitness center", "fitness facility"],
    "balcony": ["private balcony", "balcony", "balcony room"],
    "room service": ["24-hour room service", "24 hour room service", "room service", "in-room dining"],
    "towel": ["bath towels", "fresh towels", "towels", "towel"],
    "aesthetic mirror": ["aesthetic mirror", "full-length mirror", "full length mirror", "vanity mirror", "makeup mirror", "dressing mirror"],
    "furnished room": ["fully furnished room", "furnished room", "furnished accommodation", "fully furnished apartment", "furnished apartment"],
    "family-friendly": ["family-friendly", "family friendly", "family rooms", "suitable for families"],
    "clean rooms": ["clean rooms", "spotlessly clean rooms", "clean and comfortable rooms"],
    "good location": ["central location", "convenient location", "prime location", "good location"],
}

# Domains that are primarily company/contact directories rather than hotel pages.
BLOCKED_DOMAINS = {
    "rocketreach.co", "zoominfo.com", "apollo.io", "signalhire.com",
    "linkedin.com", "facebook.com", "instagram.com", "pinterest.com",
}

GENERIC_TITLE_TERMS = [
    "hotel information", "hotel profile", "hotel directory", "hotel guide",
    "hotel map", "hotel deals", "hotel listings", "hotel booking",
    "hotel bookings", "hotel prices", "hotel offers", "compare hotels",
    "where to stay", "places to stay", "accommodations in", "accommodation guide",
    "best hotels", "top hotels", "10 best", "all hotels", "hotel search",
    "guest houses in", "guesthouses in", "lodges in ",
]

GENERIC_URL_TERMS = [
    "/search/", "/hotel-map", "/hotel-list", "/collections/",
    "/destinations/", "/category/", "/region/", "/deals/",
    "/accommodations/",
]

GENERIC_CONTENT_TERMS = [
    "see all properties in", "browse hotels", "compare hotels",
    "list of hotels", "multiple hotels", "various hotels",
    "a selection of hotels", "other hotels include", "top hotels in",
    "best hotels in", "hotels and accommodations in",
]

PROPERTY_TERMS = [
    "hotel", "resort", "inn", "lodge", "guest house", "guesthouse",
    "suites", "motel", "hostel", "residency", "residence",
]

ROOM_AMENITIES = {
    "balcony", "furnished room", "aesthetic mirror", "ac", "air conditioning",
    "wifi", "free wifi", "towel", "room service",
}


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def contains_phrase(text, phrase):
    text = normalize_text(text)
    phrase = normalize_text(phrase)
    if not text or not phrase:
        return False
    pattern = r"(?<!\w)" + re.escape(phrase).replace(r"\ ", r"\s+") + r"(?!\w)"
    return re.search(pattern, text) is not None


def get_domain(url):
    try:
        return urlparse(str(url)).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def calculate_nights(check_in, check_out):
    start = datetime.strptime(check_in, "%Y-%m-%d").date()
    end = datetime.strptime(check_out, "%Y-%m-%d").date()
    if end <= start:
        raise ValueError("Check-out date must be after check-in date.")
    return (end - start).days


def is_blocked_domain(domain):
    return any(domain == blocked or domain.endswith("." + blocked) for blocked in BLOCKED_DOMAINS)


def extract_hotel_name(title, content=""):
    """Prefer a meaningful result title; fall back to a heading in its snippet."""
    name = str(title or "").strip()
    if name.lower().startswith(("http://", "https://", "www.")):
        name = ""

    # Remove common SEO suffixes without removing the property's actual name.
    if name:
        name = re.split(
            r"\s+(?:\||:|-)\s+(?:official website|official site|booking|"
            r"reviews|contact|rooms|room rates|202[0-9].*|lowest booking rates).*$",
            name,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip()

    if not name or name.lower() in {"hotel", "hotels", "hotel information"}:
        snippet = str(content or "")
        headings = re.findall(r"(?:^|\n)\s*#{1,3}\s+([^\n]{3,100})", snippet)
        for heading in headings:
            candidate = heading.strip(" #\t")
            if any(contains_phrase(candidate, term) for term in PROPERTY_TERMS):
                name = candidate
                break

    # A title that is only a URL or a generic directory heading is not a name.
    if not name or any(term in normalize_text(name) for term in GENERIC_TITLE_TERMS):
        return ""
    return name.strip(" -|:")


def is_individual_hotel(title, content="", url=""):
    title_text = normalize_text(title)
    content_text = normalize_text(content)
    url_text = normalize_text(url)
    domain = get_domain(url)

    if not title_text or not url or not domain or is_blocked_domain(domain):
        return False
    if any(term in title_text for term in GENERIC_TITLE_TERMS):
        return False
    if any(term in url_text for term in GENERIC_URL_TERMS):
        return False
    if "map" in title_text and "hotel" in title_text:
        return False
    if "search" in title_text and "hotel" in title_text:
        return False
    if any(term in content_text for term in GENERIC_CONTENT_TERMS):
        return False

    # A single-property result must have a usable property name. Some booking
    # engines return a URL as the title, so allow a name found in snippet heading.
    name = extract_hotel_name(title, content)
    if not name:
        return False
    if not any(contains_phrase(name, term) for term in PROPERTY_TERMS):
        # A branded property name can omit the word hotel in the title, but the
        # snippet should identify it as a hotel/guest house/resort.
        if not any(contains_phrase(content_text, term) for term in PROPERTY_TERMS):
            return False
    return True


def alias_exists(text, alias):
    pattern = r"(?<!\w)" + re.escape(normalize_text(alias)).replace(r"\ ", r"\s+") + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE)


def is_negated(text, match_start):
    # Check a short local window so a distant "no" elsewhere in the paragraph
    # does not incorrectly negate an amenity.
    before = text[max(0, match_start - 45):match_start]
    return bool(re.search(
        r"\b(?:no|not|without|never|unavailable|does not include|doesn't include|not provided)\b[^.!?]{0,35}$",
        before,
        flags=re.IGNORECASE,
    ))


def find_amenities(text, preferences=None):
    text_lower = normalize_text(text)
    matched, evidence = [], {}
    for preference in preferences or []:
        requested = normalize_text(preference)
        aliases = AMENITY_ALIASES.get(requested, [requested])
        for alias in aliases:
            match = alias_exists(text_lower, alias)
            if match and not is_negated(text_lower, match.start()):
                matched.append(preference)
                evidence[preference] = alias
                break
    return matched, evidence


def split_amenities(matched, evidence):
    room, property_level = [], []
    for preference in matched:
        key = normalize_text(preference)
        if key in ROOM_AMENITIES:
            room.append(preference)
        else:
            property_level.append(preference)
    return room, property_level


def extract_price(text):
    """Extract an indicative amount only; never treat it as a verified rate."""
    if not text:
        return None, None, None
    patterns = [
        (r"(?i)\b(PKR|Rs\.?|USD|US\$|EUR|GBP)\s*([\d,]+(?:\.\d{1,2})?)\s*(?:per\s*night|/\s*night|a\s*night|nightly)?", "prefix"),
        (r"(?i)([\d,]+(?:\.\d{1,2})?)\s*(PKR|Rs\.?|USD|US\$|EUR|GBP)\b\s*(?:per\s*night|/\s*night|a\s*night|nightly)?", "suffix"),
    ]
    for pattern, position in patterns:
        match = re.search(pattern, str(text))
        if not match:
            continue
        if position == "prefix":
            currency_text, amount_text = match.group(1), match.group(2)
        else:
            amount_text, currency_text = match.group(1), match.group(2)
        currency = currency_text.upper().replace(".", "")
        currency = {"RS": "PKR", "US$": "USD"}.get(currency, currency)
        try:
            amount = float(amount_text.replace(",", ""))
        except ValueError:
            continue
        matched_text = match.group(0).lower()
        nightly = any(term in matched_text for term in ["per night", "/night", "a night", "nightly"])
        return amount, currency, "nightly" if nightly else "unspecified_period"
    return None, None, None


def build_search_queries(destination, check_in, check_out, preferences):
    preference_text = ", ".join(preferences or [])
    date_text = f"check-in {check_in} check-out {check_out}"
    queries = [
        f"individual named hotels and guest houses in {destination} official property pages {date_text}",
        f"individual hotel property in {destination} rooms facilities contact website {date_text}",
        f"named hotels and resorts in {destination} room facilities {date_text}",
    ]
    if preference_text:
        queries[2] = (
            f"individual hotels in {destination} with {preference_text} "
            f"room facilities {date_text}"
        )
    return queries


def filter_hotels(results, destination, preferences=None):
    hotels, seen_urls = [], set()
    for item in results:
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        content = item.get("content", "")
        url = str(item.get("url", "")).strip()
        normalized_url = url.lower().rstrip("/")
        if not normalized_url or normalized_url in seen_urls:
            continue
        if not is_individual_hotel(title, content, url):
            continue

        hotel_name = extract_hotel_name(title, content)
        if not hotel_name:
            continue

        matched, evidence = find_amenities(content, preferences)
        room_amenities, property_amenities = split_amenities(matched, evidence)
        amount, currency, price_period = extract_price(content)

        hotel = {
            "hotel_name": hotel_name,
            "location": destination,
            "description": str(content)[:1200],
            # Compatibility field: all snippet matches, not independently verified.
            "matched_amenities": matched,
            "amenity_evidence": evidence,
            "room_amenities_found_in_description": room_amenities,
            "property_amenities_found_in_description": property_amenities,
            "amenities_verified": False,
            "estimated_nightly_rate": None,
            "price_verified": False,
            "availability_verified": False,
            "source": url,
            "source_domain": get_domain(url),
            "indicative_price": amount,
            "indicative_price_currency": currency,
            "indicative_price_period": price_period,
        }
        hotels.append(hotel)
        seen_urls.add(normalized_url)

    return hotels


def search_hotels(destination, check_in, check_out, preferences=None):
    if not destination or not str(destination).strip():
        raise ValueError("Destination is required.")
    nights = calculate_nights(check_in, check_out)
    preferences = [str(item).strip() for item in (preferences or []) if str(item).strip()]
    queries = build_search_queries(destination, check_in, check_out, preferences)

    all_results, search_errors = [], []
    for index, query in enumerate(queries, start=1):
        print(f"\n[HOTEL AGENT] Search {index}/{len(queries)}...")
        try:
            api_key = os.getenv("TAVILY_API_KEY")
            if not api_key:
                raise RuntimeError("TAVILY_API_KEY is missing. Set it as an environment variable.")
            payload = {
                "api_key": api_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": 10,
                "include_answer": False,
            }
            request = urllib.request.Request(
                TAVILY_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
            results = result.get("results", [])
            print(f"[HOTEL AGENT] Retrieved {len(results)} results from search {index}.")
            all_results.extend(results)
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            error = f"Tavily HTTP error {exc.code}: {details}"
            search_errors.append(error)
            print(f"[HOTEL AGENT] Search {index} failed: {error}")
        except urllib.error.URLError as exc:
            error = f"Tavily connection error: {exc}"
            search_errors.append(error)
            print(f"[HOTEL AGENT] Search {index} failed: {error}")
        except (RuntimeError, json.JSONDecodeError, TimeoutError, ValueError) as exc:
            error = str(exc)
            search_errors.append(error)
            print(f"[HOTEL AGENT] Search {index} failed: {error}")
        except Exception as exc:
            error = f"Unexpected search error: {type(exc).__name__}: {exc}"
            search_errors.append(error)
            print(f"[HOTEL AGENT] Search {index} failed: {error}")

    hotels = filter_hotels(all_results, destination, preferences)
    print(f"\n[HOTEL AGENT] Total web results: {len(all_results)}")
    print(f"[HOTEL AGENT] Found {len(hotels)} individual property candidates.")

    # Keep existing top-level keys expected by main.py and Budget Agent.
    return {
        "hotel": hotels,
        "location": destination,
        "check_in": check_in,
        "check_out": check_out,
        "nights": nights,
        "estimated_nightly_rate": None,
        "price_verified": False,
        "availability_verified": False,
        "search_result_count": len(all_results),
        "hotel_count": len(hotels),
        "search_errors": search_errors,
    }


if __name__ == "__main__":
    destination = input("Destination city: ").strip()
    check_in = input("Check-in date (YYYY-MM-DD): ").strip()
    check_out = input("Check-out date (YYYY-MM-DD): ").strip()
    preference_text = input("Hotel preferences (comma-separated): ").strip()
    preferences = [item.strip() for item in preference_text.split(",") if item.strip()]
    try:
        output = search_hotels(destination, check_in, check_out, preferences)
        print(json.dumps(output, indent=4, ensure_ascii=False))
    except Exception as exc:
        print(f"\n[HOTEL AGENT ERROR] {type(exc).__name__}: {exc}")