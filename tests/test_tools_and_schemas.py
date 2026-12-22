"""Area 1 tests: Tool docstrings, explicit naming, Pydantic validation, and structured error recovery."""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from concierge_agent.models.schemas import (
    FlightSearchRequest,
    FlightSearchResult,
    HotelSearchResult,
    ToolErrorResponse,
)
from concierge_agent.tools import (
    ALL_CONCIERGE_TOOLS,
    book_synthetic_flight,
    cancel_confirmed_booking,
    check_destination_weather,
    get_user_booking_history,
    recommend_local_experiences,
    reserve_hotel_room,
    save_traveler_preference,
    search_synthetic_flights,
    search_synthetic_hotels,
)


def test_all_tools_have_detailed_google_style_docstrings_and_explicit_names() -> None:
    """Every tool must have explicit snake_case naming and Google-style Args/Returns docstrings."""
    vague_names = {"search", "book", "cancel", "run", "do_action", "helper"}
    assert len(ALL_CONCIERGE_TOOLS) >= 9

    for tool_fn in ALL_CONCIERGE_TOOLS:
        name = tool_fn.__name__
        assert name not in vague_names
        assert "_" in name, f"Tool name '{name}' should be descriptive snake_case"

        doc = inspect.getdoc(tool_fn)
        assert doc, f"Tool '{name}' is missing a docstring"
        assert "Args:" in doc, f"Tool '{name}' docstring must include Google-style 'Args:' section"
        assert "Returns:" in doc, (
            f"Tool '{name}' docstring must include Google-style 'Returns:' section"
        )

        sig = inspect.signature(tool_fn)
        for param_name in sig.parameters:
            assert f"{param_name}:" in doc, (
                f"Parameter '{param_name}' missing from Google-style docstring of '{name}'"
            )


def test_pydantic_strict_schema_rejects_extra_fields() -> None:
    """Input Pydantic schemas must strictly forbid unexpected fields."""
    with pytest.raises(ValidationError):
        FlightSearchRequest(
            origin_iata="ICN",
            destination_iata="NRT",
            departure_date="2026-12-28",  # type: ignore[arg-type]
            unexpected_field="should_fail",  # type: ignore[call-arg]
        )


def test_search_tools_return_validated_pydantic_outputs() -> None:
    """Happy-path tool invocations must conform strictly to output Pydantic schemas."""
    flight_raw = search_synthetic_flights(
        origin_iata="icn",
        destination_iata="nrt",
        departure_date="2026-12-28",
        cabin_class="economy",
    )
    validated_flights = FlightSearchResult.model_validate(flight_raw)
    assert validated_flights.status == "success"
    assert validated_flights.origin_iata == "ICN"
    assert validated_flights.total_matches >= 1

    hotel_raw = search_synthetic_hotels(
        city="Tokyo",
        check_in_date="2026-12-28",
        check_out_date="2026-12-31",
        guests=2,
        required_amenities=["wifi", "breakfast"],
    )
    validated_hotels = HotelSearchResult.model_validate(hotel_raw)
    assert validated_hotels.nights == 3
    assert validated_hotels.total_matches >= 1
    assert validated_hotels.hotels[0].total_stay_usd == pytest.approx(
        validated_hotels.hotels[0].nightly_rate_usd * 3
    )

    exp_raw = recommend_local_experiences(
        city="Tokyo", category="dining", dietary_or_style_note="vegetarian"
    )
    assert exp_raw["status"] == "success"
    assert exp_raw["total_matches"] >= 1

    weather_raw = check_destination_weather(city="Paris", travel_date="2026-12-29")
    assert weather_raw["status"] == "success"
    assert weather_raw["precipitation_chance_pct"] > 0


def test_tools_return_structured_recovery_errors_without_crashing(isolated_memory_store) -> None:
    """Invalid inputs and domain errors must return validated ToolErrorResponse, never raise."""
    # 1. Identical airports -> Pydantic validation error
    same_airport = search_synthetic_flights("ICN", "ICN", "2026-12-28")
    err1 = ToolErrorResponse.model_validate(same_airport)
    assert err1.error_code == "VALIDATION_ERROR"
    assert err1.retryable is True
    assert len(err1.field_errors) >= 1

    # 2. Unsupported airport -> guided alternatives
    bad_iata = search_synthetic_flights("ZZZ", "NRT", "2026-12-28")
    err2 = ToolErrorResponse.model_validate(bad_iata)
    assert err2.error_code == "UNSUPPORTED_AIRPORT"
    assert len(err2.alternative_options) >= 3

    # 3. Reversed hotel dates -> Pydantic validation error
    bad_dates = search_synthetic_hotels("Tokyo", "2026-12-31", "2026-12-28")
    err3 = ToolErrorResponse.model_validate(bad_dates)
    assert err3.error_code == "VALIDATION_ERROR"

    # 4. Sold-out hotel -> recovery guidance with same-city alternatives
    sold_out_hotel = reserve_hotel_room(
        hotel_id="HTL-TYO-999",
        guest_name="Alex Kim",
        check_in_date="2026-12-28",
        check_out_date="2026-12-30",
    )
    err4 = ToolErrorResponse.model_validate(sold_out_hotel)
    assert err4.error_code == "HOTEL_SOLD_OUT"
    assert err4.suggested_next_tool == "search_synthetic_hotels"
    assert len(err4.alternative_options) >= 1

    # 5. Sold-out flight -> recovery guidance with same-route alternatives
    sold_out_flight = book_synthetic_flight(
        flight_id="FL-ICN-NRT-999",
        passenger_name="Alex Kim",
        departure_date="2026-12-28",
    )
    err5 = ToolErrorResponse.model_validate(sold_out_flight)
    assert err5.error_code == "FLIGHT_SOLD_OUT"
    assert len(err5.alternative_options) >= 1

    # 6. Unknown booking cancellation -> guides agent to get_user_booking_history
    missing_booking = cancel_confirmed_booking("BK-HTL-DOESNOTEXIST", reason="Changed plans")
    err6 = ToolErrorResponse.model_validate(missing_booking)
    assert err6.error_code == "BOOKING_NOT_FOUND"
    assert err6.suggested_next_tool == "get_user_booking_history"


def test_booking_lifecycle_and_preference_persistence(isolated_memory_store) -> None:
    """Confirm booking -> query history -> cancel booking -> reject double cancel."""
    booked = reserve_hotel_room(
        hotel_id="HTL-TYO-101",
        guest_name="Mina Park",
        check_in_date="2026-12-28",
        check_out_date="2026-12-30",
        guests=2,
        user_id="user_mina",
    )
    assert booked["status"] == "confirmed"
    booking_id = booked["booking_id"]

    history = get_user_booking_history(user_id="user_mina")
    assert history["total_bookings"] == 1
    assert history["bookings"][0]["booking_id"] == booking_id

    cancelled = cancel_confirmed_booking(booking_id=booking_id, user_id="user_mina")
    assert cancelled["status"] == "cancelled"
    assert cancelled["refund_amount_usd"] == booked["total_cost_usd"]

    # Second cancellation returns structured error, not an exception
    repeat = cancel_confirmed_booking(booking_id=booking_id, user_id="user_mina")
    err = ToolErrorResponse.model_validate(repeat)
    assert err.error_code == "BOOKING_ALREADY_CANCELLED"
    assert err.retryable is False

    # Saving preference with accidental PII redacts before persistence
    pref = save_traveler_preference(
        preference_key="contact_note",
        preference_value="Prefer quiet room, email me at mina@example.com",
        user_id="user_mina",
    )
    assert pref["status"] == "saved"
    assert pref["pii_redacted"] is True
    assert "mina@example.com" not in pref["preference_value"]
    assert "[REDACTED_EMAIL]" in pref["preference_value"]
