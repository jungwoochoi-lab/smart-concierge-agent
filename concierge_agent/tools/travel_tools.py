"""Read-only travel and lifestyle research tools with strict Pydantic contracts."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from concierge_agent.models.schemas import (
    FieldErrorDetail,
    FlightOption,
    FlightSearchRequest,
    FlightSearchResult,
    HotelOption,
    HotelSearchRequest,
    HotelSearchResult,
    LocalExperienceItem,
    LocalExperienceRequest,
    LocalExperienceResult,
    ToolErrorResponse,
    WeatherForecastRequest,
    WeatherForecastResult,
)
from concierge_agent.tools.synthetic_data import (
    SUPPORTED_AIRPORTS,
    SUPPORTED_CITIES,
    SYNTHETIC_EXPERIENCES,
    SYNTHETIC_FLIGHTS,
    SYNTHETIC_HOTELS,
    SYNTHETIC_WEATHER_PROFILES,
)


def _validation_error_response(
    tool_name: str,
    exc: ValidationError,
    *,
    recovery_suggestion: str,
    alternative_options: list[str] | None = None,
) -> dict[str, Any]:
    field_errors = [
        FieldErrorDetail(
            field=".".join(str(part) for part in err.get("loc", ())) or "input",
            issue=str(err.get("msg", "Invalid parameter value.")),
        )
        for err in exc.errors()
    ]
    return ToolErrorResponse(
        tool_name=tool_name,
        error_code="VALIDATION_ERROR",
        message=f"Input validation failed for {tool_name}.",
        field_errors=field_errors,
        recovery_suggestion=recovery_suggestion,
        retryable=True,
        alternative_options=alternative_options or [],
    ).model_dump(mode="json")


def search_synthetic_flights(
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    cabin_class: str = "economy",
    max_price_usd: float | None = None,
    nonstop_only: bool = False,
) -> dict[str, Any]:
    """Search synthetic flights between supported IATA airports with strict schema validation.

    Queries the synthetic flight catalog and filters results by route, cabin class,
    optional price ceiling, and nonstop preference. Returns structured recovery guidance
    if validation fails, an airport is unsupported, or no flights match the constraints.

    Args:
        origin_iata: Three-letter uppercase IATA departure airport code (e.g., ``"ICN"``,
            ``"SFO"``, ``"JFK"``).
        destination_iata: Three-letter uppercase IATA arrival airport code (e.g., ``"NRT"``,
            ``"CDG"``, ``"LHR"``). Must differ from ``origin_iata``.
        departure_date: Desired departure date in ISO ``YYYY-MM-DD`` format.
        cabin_class: Requested cabin tier; one of ``"economy"``, ``"premium_economy"``,
            or ``"business"``. Defaults to ``"economy"``.
        max_price_usd: Optional positive maximum ticket price in USD (up to ``20000``).
            If omitted, no upper price filter is applied.
        nonstop_only: Whether to exclude connecting itineraries. Defaults to ``False``.

    Returns:
        A JSON-serializable dictionary conforming to ``FlightSearchResult`` when matches
        are found (``status == "success"`` with ``flights`` list), or a structured
        ``ToolErrorResponse`` (``status == "error"``) containing ``error_code``,
        ``recovery_suggestion``, and ``alternative_options`` so the agent can recover.
    """
    tool_name = "search_synthetic_flights"
    try:
        req = FlightSearchRequest(
            origin_iata=origin_iata,
            destination_iata=destination_iata,
            departure_date=departure_date,  # type: ignore[arg-type]
            cabin_class=cabin_class,  # type: ignore[arg-type]
            max_price_usd=max_price_usd,
            nonstop_only=nonstop_only,
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion=(
                "Provide distinct 3-letter IATA airport codes, an ISO YYYY-MM-DD date, "
                "cabin_class in {economy, premium_economy, business}, and a positive max_price_usd."
            ),
            alternative_options=sorted(SUPPORTED_AIRPORTS.keys()),
        )

    unsupported = [
        code
        for code in (req.origin_iata, req.destination_iata)
        if code not in SUPPORTED_AIRPORTS
    ]
    if unsupported:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="UNSUPPORTED_AIRPORT",
            message=f"Unsupported synthetic airport code(s): {', '.join(unsupported)}.",
            recovery_suggestion=(
                "Retry with one of the supported synthetic IATA codes listed in alternative_options."
            ),
            retryable=True,
            alternative_options=[
                f"{code} ({name})" for code, name in sorted(SUPPORTED_AIRPORTS.items())
            ],
        ).model_dump(mode="json")

    route_flights = [
        f
        for f in SYNTHETIC_FLIGHTS
        if f["origin_iata"] == req.origin_iata and f["destination_iata"] == req.destination_iata
    ]
    if not route_flights:
        available_routes = sorted(
            {f"{f['origin_iata']}->{f['destination_iata']}" for f in SYNTHETIC_FLIGHTS}
        )
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="ROUTE_NOT_AVAILABLE",
            message=(
                f"No synthetic flights operate directly on route "
                f"{req.origin_iata}->{req.destination_iata}."
            ),
            recovery_suggestion=(
                "Choose one of the active synthetic routes listed in alternative_options "
                "or suggest a nearby hub airport."
            ),
            retryable=True,
            alternative_options=available_routes,
        ).model_dump(mode="json")

    matches: list[FlightOption] = []
    for item in route_flights:
        if item["cabin_class"] != req.cabin_class:
            continue
        if req.nonstop_only and item["stops"] > 0:
            continue
        if req.max_price_usd is not None and item["price_usd"] > req.max_price_usd:
            continue
        matches.append(
            FlightOption(
                departure_date=req.departure_date.isoformat(),
                **item,
            )
        )

    if not matches:
        cheapest = min(route_flights, key=lambda f: f["price_usd"])
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="NO_MATCHING_FLIGHTS",
            message=(
                f"No flights matched cabin_class='{req.cabin_class}', "
                f"max_price_usd={req.max_price_usd}, nonstop_only={req.nonstop_only}."
            ),
            recovery_suggestion=(
                f"Relax max_price_usd to at least ${cheapest['price_usd']:.0f} or switch "
                f"cabin_class to '{cheapest['cabin_class']}'."
            ),
            retryable=True,
            alternative_options=[
                f"{f['flight_id']} ({f['cabin_class']}, ${f['price_usd']:.0f}, stops={f['stops']})"
                for f in route_flights
            ],
        ).model_dump(mode="json")

    matches.sort(key=lambda f: (f.seats_remaining == 0, f.price_usd))
    return FlightSearchResult(
        origin_iata=req.origin_iata,
        destination_iata=req.destination_iata,
        departure_date=req.departure_date.isoformat(),
        total_matches=len(matches),
        flights=matches,
    ).model_dump(mode="json")


def search_synthetic_hotels(
    city: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 1,
    max_nightly_rate_usd: float | None = None,
    required_amenities: list[str] | None = None,
) -> dict[str, Any]:
    """Search synthetic hotels in a destination city for given dates and filters.

    Computes total stay cost across nights and checks amenity and rate constraints.
    Returns structured recovery guidance if stay dates are invalid, the city is
    unsupported, or budget/amenity filters exclude all properties.

    Args:
        city: Destination city name (supported synthetic cities: ``"Tokyo"``, ``"Paris"``,
            ``"London"``, ``"Seoul"``).
        check_in_date: Check-in date in ISO ``YYYY-MM-DD`` format.
        check_out_date: Check-out date in ISO ``YYYY-MM-DD`` format; must be strictly
            after ``check_in_date`` (maximum stay 30 nights).
        guests: Total number of guests between ``1`` and ``8``. Defaults to ``1``.
        max_nightly_rate_usd: Optional positive nightly rate cap in USD (up to ``5000``).
        required_amenities: Optional list of amenity names required at the hotel
            (e.g., ``["wifi", "breakfast", "gym"]``).

    Returns:
        A JSON-serializable dictionary conforming to ``HotelSearchResult`` on success
        (``status == "success"``), or a ``ToolErrorResponse`` (``status == "error"``)
        containing actionable ``recovery_suggestion`` and ``alternative_options``.
    """
    tool_name = "search_synthetic_hotels"
    try:
        req = HotelSearchRequest(
            city=city,
            check_in_date=check_in_date,  # type: ignore[arg-type]
            check_out_date=check_out_date,  # type: ignore[arg-type]
            guests=guests,
            max_nightly_rate_usd=max_nightly_rate_usd,
            required_amenities=required_amenities or [],
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion=(
                "Ensure check_out_date is strictly after check_in_date (YYYY-MM-DD), "
                "guests is between 1 and 8, and max_nightly_rate_usd is positive."
            ),
            alternative_options=SUPPORTED_CITIES,
        )

    city_hotels = [h for h in SYNTHETIC_HOTELS if h["city"].lower() == req.city.lower()]
    if not city_hotels:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="UNSUPPORTED_CITY",
            message=f"No synthetic hotel inventory found for city '{req.city}'.",
            recovery_suggestion=(
                "Retry using one of the supported synthetic cities in alternative_options."
            ),
            retryable=True,
            alternative_options=SUPPORTED_CITIES,
        ).model_dump(mode="json")

    nights = (req.check_out_date - req.check_in_date).days
    wanted_amenities = {a.strip().lower() for a in req.required_amenities if a.strip()}
    matches: list[HotelOption] = []
    for item in city_hotels:
        if (
            req.max_nightly_rate_usd is not None
            and item["nightly_rate_usd"] > req.max_nightly_rate_usd
        ):
            continue
        hotel_amenities = {a.lower() for a in item["amenities"]}
        if wanted_amenities and not wanted_amenities.issubset(hotel_amenities):
            continue
        matches.append(
            HotelOption(
                hotel_id=item["hotel_id"],
                name=item["name"],
                city=item["city"],
                neighborhood=item["neighborhood"],
                star_rating=item["star_rating"],
                nightly_rate_usd=item["nightly_rate_usd"],
                total_stay_usd=round(item["nightly_rate_usd"] * nights, 2),
                nights=nights,
                amenities=item["amenities"],
                rooms_available=item["rooms_available"],
                free_cancellation=item["free_cancellation"],
            )
        )

    if not matches:
        cheapest = min(city_hotels, key=lambda h: h["nightly_rate_usd"])
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="NO_MATCHING_HOTELS",
            message=(
                f"No hotels in {req.city} matched max_nightly_rate_usd="
                f"{req.max_nightly_rate_usd} and amenities={sorted(wanted_amenities)}."
            ),
            recovery_suggestion=(
                f"Increase max_nightly_rate_usd to at least ${cheapest['nightly_rate_usd']:.0f} "
                "or relax required_amenities."
            ),
            retryable=True,
            alternative_options=[
                f"{h['hotel_id']} - {h['name']} (${h['nightly_rate_usd']:.0f}/night, "
                f"amenities={','.join(h['amenities'])})"
                for h in city_hotels
            ],
        ).model_dump(mode="json")

    matches.sort(key=lambda h: (h.rooms_available == 0, h.nightly_rate_usd))
    return HotelSearchResult(
        city=city_hotels[0]["city"],
        check_in_date=req.check_in_date.isoformat(),
        check_out_date=req.check_out_date.isoformat(),
        nights=nights,
        total_matches=len(matches),
        hotels=matches,
    ).model_dump(mode="json")


def recommend_local_experiences(
    city: str,
    category: str = "all",
    max_budget_usd: float | None = None,
    dietary_or_style_note: str | None = None,
) -> dict[str, Any]:
    """Recommend curated synthetic dining, cultural, outdoor, or wellness experiences.

    Filters synthetic local activities by city, category, optional per-person budget,
    and prioritizes matches aligned with dietary or style preferences.

    Args:
        city: Destination city name (e.g., ``"Tokyo"``, ``"Paris"``, ``"London"``, ``"Seoul"``).
        category: Lifestyle category filter; one of ``"dining"``, ``"culture"``,
            ``"outdoor"``, ``"wellness"``, or ``"all"``. Defaults to ``"all"``.
        max_budget_usd: Optional positive per-person budget ceiling in USD (up to ``2000``).
        dietary_or_style_note: Optional preference note such as ``"vegetarian"``,
            ``"quiet"``, or ``"rainy-day"`` used to rank matching items first.

    Returns:
        A JSON-serializable dictionary conforming to ``LocalExperienceResult`` on success,
        or a ``ToolErrorResponse`` guiding the agent to adjust city, category, or budget.
    """
    tool_name = "recommend_local_experiences"
    try:
        req = LocalExperienceRequest(
            city=city,
            category=category,  # type: ignore[arg-type]
            max_budget_usd=max_budget_usd,
            dietary_or_style_note=dietary_or_style_note,
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion=(
                "Provide a valid city, category in {dining, culture, outdoor, wellness, all}, "
                "and a positive max_budget_usd."
            ),
            alternative_options=SUPPORTED_CITIES,
        )

    city_items = [e for e in SYNTHETIC_EXPERIENCES if e["city"].lower() == req.city.lower()]
    if not city_items:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="UNSUPPORTED_CITY",
            message=f"No synthetic lifestyle experiences cataloged for '{req.city}'.",
            recovery_suggestion="Retry with one of the supported synthetic cities.",
            retryable=True,
            alternative_options=SUPPORTED_CITIES,
        ).model_dump(mode="json")

    filtered = [
        LocalExperienceItem(**item)
        for item in city_items
        if (req.category == "all" or item["category"] == req.category)
        and (req.max_budget_usd is None or item["estimated_cost_usd"] <= req.max_budget_usd)
    ]

    if not filtered:
        available_cats = sorted({item["category"] for item in city_items})
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="NO_MATCHING_EXPERIENCES",
            message=(
                f"No experiences in {req.city} matched category='{req.category}' "
                f"and max_budget_usd={req.max_budget_usd}."
            ),
            recovery_suggestion=(
                "Use category='all' or raise max_budget_usd to inspect available local options."
            ),
            retryable=True,
            alternative_options=available_cats,
        ).model_dump(mode="json")

    note_tokens = (
        {tok.lower() for tok in req.dietary_or_style_note.split() if len(tok) >= 3}
        if req.dietary_or_style_note
        else set()
    )
    if note_tokens:
        filtered.sort(
            key=lambda item: sum(
                1
                for tok in note_tokens
                if tok in " ".join(item.tags).lower() or tok in item.summary.lower()
            ),
            reverse=True,
        )

    return LocalExperienceResult(
        city=city_items[0]["city"],
        category=req.category,
        total_matches=len(filtered),
        experiences=filtered,
    ).model_dump(mode="json")


def check_destination_weather(city: str, travel_date: str) -> dict[str, Any]:
    """Retrieve a synthetic weather forecast and packing tip for a destination date.

    Provides seasonal temperature bounds, precipitation probability, and indoor/outdoor
    planning guidance to help the itinerary planner balance activities.

    Args:
        city: Destination city name (supported: ``"Tokyo"``, ``"Paris"``, ``"London"``,
            ``"Seoul"``).
        travel_date: Target travel date in ISO ``YYYY-MM-DD`` format.

    Returns:
        A JSON-serializable dictionary conforming to ``WeatherForecastResult`` on success,
        or a ``ToolErrorResponse`` with supported cities if lookup or validation fails.
    """
    tool_name = "check_destination_weather"
    try:
        req = WeatherForecastRequest(
            city=city,
            travel_date=travel_date,  # type: ignore[arg-type]
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion="Provide a destination city and valid ISO date (YYYY-MM-DD).",
            alternative_options=SUPPORTED_CITIES,
        )

    profile = SYNTHETIC_WEATHER_PROFILES.get(req.city.lower())
    if profile is None:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="UNSUPPORTED_CITY",
            message=f"No synthetic weather forecast available for '{req.city}'.",
            recovery_suggestion="Select one of the supported synthetic cities.",
            retryable=True,
            alternative_options=SUPPORTED_CITIES,
        ).model_dump(mode="json")

    return WeatherForecastResult(
        city=req.city.title(),
        travel_date=req.travel_date.isoformat(),
        **profile,
    ).model_dump(mode="json")
