
import os
import requests

from typing import Any, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

load_dotenv()



class TravelState(TypedDict, total=False):
    request: dict[str, Any]
    agent_notes: list[str]



def _get_llm() -> ChatGroq | None:

    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key:
        return None

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=api_key
    )



def get_weather(destination: str) -> dict:

    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()

    if not api_key:
        raise ValueError("OPENWEATHER_API_KEY is missing.")

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": destination,
        "appid": api_key,
        "units": "metric"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    # Convert JSON response into Python dictionary
    weather_data = response.json()


    print("\n===== EXTRACTED WEATHER DATA =====")

    print("City:", weather_data["name"])
    print("Temperature:", weather_data["main"]["temp"], "°C")
    print("Feels Like:", weather_data["main"]["feels_like"], "°C")
    print("Humidity:", weather_data["main"]["humidity"], "%")
    print("Condition:", weather_data["weather"][0]["description"])
    print("Wind Speed:", weather_data["wind"]["speed"], "m/s")

    print("\n========================================")

    return weather_data



def weather_agent_node(state: TravelState) -> dict[str, Any]:

    req = state.get("request") if isinstance(state.get("request"), dict) else {}

    destination = str(req.get("destination") or "Islamabad").strip()

    days = req.get("days", 3)

    try:

        # STEP 1: Get actual weather from OpenWeather
        weather_data = get_weather(destination)

        # STEP 2: Extract weather information

        temperature = weather_data["main"]["temp"]

        feels_like = weather_data["main"]["feels_like"]

        humidity = weather_data["main"]["humidity"]

        condition = weather_data["weather"][0]["description"]

        wind_speed = weather_data["wind"]["speed"]

        # STEP 3: Prepare weather information for Groq

        weather_info = f"""
        Destination: {destination}

        Temperature: {temperature} °C

        Feels Like: {feels_like} °C

        Weather Condition: {condition}

        Humidity: {humidity}%

        Wind Speed: {wind_speed} m/s
        """

        # STEP 4: Get Groq LLM

        llm = _get_llm()

        if llm is not None:

            resp = llm.invoke([

                SystemMessage(
                    content=(
                        "You are a concise travel weather assistant. "
                        "Use ONLY the provided actual weather data. "
                        "Do not invent weather forecasts. "
                        "Explain the current weather and provide "
                        "suitable packing advice in 1-2 sentences."
                    )
                ),

                HumanMessage(
                    content=f"""
                    Actual weather information:

                    {weather_info}

                    Trip duration: {days} days.

                    Provide weather advice for the traveler.
                    """
                )

            ])

            weather_text = str(resp.content).strip()

        else:

            # If Groq API key is missing, show actual weather data
            weather_text = weather_info

    except requests.exceptions.HTTPError as e:

        weather_text = f"OpenWeather API HTTP Error: {e}"

    except requests.exceptions.RequestException as e:

        weather_text = f"OpenWeather connection error: {e}"

    except Exception as e:

        weather_text = f"Weather Agent Error: {e}"

    # STEP 5: Store result in agent notes

    note = f"[Weather Agent] {destination}: {weather_text}"

    notes = list(state.get("agent_notes", []))

    notes.append(note)

    return {"agent_notes": notes}



if __name__ == "__main__":

    print("\n===== WEATHER AGENT =====")

    destination = input(
        "Enter your travel destination: "
    ).strip()

    while not destination:

        print("Destination cannot be empty.")

        destination = input(
            "Enter your travel destination: "
        ).strip()

    while True:

        try:

            days = int(
                input("Enter number of travel days: ")
            )

            if days > 0:
                break

            print("Please enter at least 1 day.")

        except ValueError:

            print("Please enter a valid number.")

    state = {

        "request": {
            "destination": destination,
            "days": days
        },

        "agent_notes": []

    }


    result = weather_agent_node(state)


    print("\n===== WEATHER AGENT RESPONSE =====")

    for note in result["agent_notes"]:

        print(note)
