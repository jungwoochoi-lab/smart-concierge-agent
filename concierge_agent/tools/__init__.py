"""Synthetic travel & lifestyle tool registry."""

from concierge_agent.tools.booking_tools import (
    HIGH_RISK_TOOL_NAMES,
    book_synthetic_flight,
    cancel_confirmed_booking,
    get_user_booking_history,
    reserve_hotel_room,
    save_traveler_preference,
)
from concierge_agent.tools.travel_tools import (
    check_destination_weather,
    recommend_local_experiences,
    search_synthetic_flights,
    search_synthetic_hotels,
)

ALL_CONCIERGE_TOOLS = [
    search_synthetic_flights,
    search_synthetic_hotels,
    recommend_local_experiences,
    check_destination_weather,
    reserve_hotel_room,
    book_synthetic_flight,
    cancel_confirmed_booking,
    get_user_booking_history,
    save_traveler_preference,
]

__all__ = [
    "ALL_CONCIERGE_TOOLS",
    "HIGH_RISK_TOOL_NAMES",
    "book_synthetic_flight",
    "cancel_confirmed_booking",
    "check_destination_weather",
    "get_user_booking_history",
    "recommend_local_experiences",
    "reserve_hotel_room",
    "save_traveler_preference",
    "search_synthetic_flights",
    "search_synthetic_hotels",
]
