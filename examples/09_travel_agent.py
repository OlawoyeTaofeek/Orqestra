"""A real travel-weather assistant: live forecasts and background for any town in the world.

    python examples/09_travel_agent.py                 # Mombasa
    python examples/09_travel_agent.py "Cape Coast"

The data is live, from free public services that need no key: Open-Meteo (places and forecasts) and Wikipedia
(background). Needs OPENAI_API_KEY for the model (or change the model; the agents work on any provider).

What it shows:
* tools that call real APIs, sharing one HTTP client given to the run as typed ``deps``;
* a second agent (a guide that reads Wikipedia) used as a tool by the first;
* a typed answer (a trip card), then a follow-up question on the same session;
* a cost limit for the whole conversation turn.
"""

import asyncio
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx2
from pydantic import BaseModel, Field

import orqestra as oq

GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
WIKIPEDIA = "https://en.wikipedia.org/api/rest_v1/page/summary/"

WEATHER_CODES = {  # WMO codes used by Open-Meteo
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 80: "light rain showers", 81: "rain showers",
    82: "violent rain showers", 95: "thunderstorm", 96: "thunderstorm with hail", 99: "severe thunderstorm with hail",
}


@dataclass
class Services:
    """What the tools share for one run: here, an HTTP client. Never sent to the model."""

    http: httpx2.AsyncClient


# ============================================================================
# TOOLS: each one calls a real service
# ============================================================================


@oq.tool
async def find_place(ctx: oq.ToolContext[Services], name: str, country_code: str | None = None) -> list[dict[str, Any]]:
    """Find a town or city by name. Returns the best matches with country, region, coordinates and time zone.

    Args:
        name: The place name, e.g. "Mombasa".
        country_code: Two-letter country code to narrow the search, e.g. "KE".
    """
    params: dict[str, Any] = {"name": name, "count": 5, "language": "en"}

    if country_code:
        params["countryCode"] = country_code.upper()

    response = await ctx.deps.http.get(GEOCODING, params=params)
    response.raise_for_status()

    return [
        {
            "name": place["name"],
            "country": place.get("country"),
            "region": place.get("admin1"),
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "timezone": place.get("timezone"),
            "population": place.get("population"),
        }
        for place in response.json().get("results", [])
    ]


@oq.tool(retries=2)
async def forecast(ctx: oq.ToolContext[Services], latitude: float, longitude: float, days: int = 3) -> dict[str, Any]:
    """The daily weather forecast for a place, and its local time now.

    Args:
        latitude: From find_place.
        longitude: From find_place.
        days: How many days, 1 to 7, starting today.
    """
    params: dict[str, Any] = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,uv_index_max",
        "timezone": "auto",
        "forecast_days": max(1, min(days, 7)),
    }
    response = await ctx.deps.http.get(FORECAST, params=params)
    response.raise_for_status()
    data = response.json()
    daily = data["daily"]
    local = datetime.now(UTC) + timedelta(seconds=data.get("utc_offset_seconds", 0))

    return {
        "timezone": data.get("timezone"),
        "local_time_now": local.strftime("%A %d %B %Y, %H:%M"),
        "days": [
            {
                "date": date,
                "weather": WEATHER_CODES.get(daily["weather_code"][i], f"code {daily['weather_code'][i]}"),
                "high_c": daily["temperature_2m_max"][i],
                "low_c": daily["temperature_2m_min"][i],
                "rain_chance_pct": daily["precipitation_probability_max"][i],
                "rain_mm": daily["precipitation_sum"][i],
                "uv_index": daily["uv_index_max"][i],
            }
            for i, date in enumerate(daily["time"])
        ],
    }


@oq.tool
async def wikipedia_summary(ctx: oq.ToolContext[Services], title: str) -> dict[str, Any]:
    """The opening summary of an English Wikipedia article.

    Args:
        title: The article title, e.g. "Mombasa" or "Fort Jesus".
    """
    response = await ctx.deps.http.get(WIKIPEDIA + title.replace(" ", "_"))

    if response.status_code == 404:
        return {"error": f"No Wikipedia article is called {title!r}. Try another title."}

    response.raise_for_status()
    page = response.json()

    return {
        "title": page.get("title"),
        "description": page.get("description"),
        "summary": (page.get("extract") or "")[:1500],
        "url": page.get("content_urls", {}).get("desktop", {}).get("page"),
    }


# ============================================================================
# THE ANSWER'S SHAPE
# ============================================================================


class Day(BaseModel):
    date: str
    weather: str = Field(description="In plain words, e.g. 'light rain showers'.")
    high_c: float
    low_c: float
    rain_chance_pct: int | None = None
    tip: str = Field(description="One short, practical tip for that day.")


class TripCard(BaseModel):
    place: str
    country: str
    local_time: str
    days: list[Day]
    pack: list[str] = Field(description="What to pack, from the forecast.")
    worth_knowing: str = Field(description="Two sentences about the place, from the guide.")


# ============================================================================
# THE AGENTS
# ============================================================================


def main(llm: oq.LLM, city: str = "Mombasa", *, transport: httpx2.AsyncBaseTransport | None = None) -> None:
    guide = oq.Agent(
        name="guide",
        description="Knows places: history, culture, sights. Ask it about a town, naming the country.",
        instructions="You are a well-read local guide. Look the place up on Wikipedia before answering. Two sentences, facts only.",
        tools=[wikipedia_summary],
        deps_type=Services,
    )
    planner = oq.Agent(
        llm,
        name="trip_planner",
        instructions=(
            "You help travellers get ready for a trip. Find the place first, then get its forecast; never invent "
            "weather. Ask the guide for background. Tips must follow from the forecast (rain, heat, UV)."
        ),
        tools=[find_place, forecast, guide.as_tool()],
        deps_type=Services,
        output_type=TripCard,
        max_cost_usd=0.05, 
        model_settings={"max_tokens": 2000},
    )
    chat = oq.Agent( 
        llm,
        name="trip_chat",
        instructions="You help a traveller with follow-up questions. Use the forecast tool again if you need fresh numbers. Be brief.",
        tools=[forecast],
        deps_type=Services,
        session_store=planner.session_store,
        history=oq.History(max_turns=6),
        max_cost_usd=0.02,
    )

    async def go() -> None:
        headers = {"User-Agent": "travel-agent-example/1.0 (automated reader)"}  # Wikipedia asks for one

        async with httpx2.AsyncClient(transport=transport, verify=oq.tools.system_trust(), headers=headers, timeout=20.0) as http:
            services = Services(http)
            first = await planner.arun(f"I travel to {city} for the next 3 days. Prepare me.", session="trip", deps=services)
            card = first.output
            print(f"{card.place}, {card.country} - local time {card.local_time}")

            for day in card.days:
                rain = f", rain {day.rain_chance_pct}%" if day.rain_chance_pct is not None else ""
                print(f"  {day.date}: {day.weather}, {day.low_c:.0f}-{day.high_c:.0f}°C{rain}. {day.tip}")

            print("Pack:", ", ".join(card.pack))
            print("Worth knowing:", card.worth_knowing)
            print("Tools used:", ", ".join(e.call.name for e in first.executions))

            second = await chat.arun("Which of those days is best for a long walk outdoors, and why?", session="trip", deps=services)
            print("Follow-up:", second.text.strip())

            spent = [r.cost_usd for r in (first, second)]
            print("Cost:", "unknown" if None in spent else f"${sum(c for c in spent if c is not None):.5f}")

    asyncio.run(go())


if __name__ == "__main__":
    main(oq.LLM("openai:gpt-4o-mini"), sys.argv[1] if len(sys.argv) > 1 else "Mombasa")
