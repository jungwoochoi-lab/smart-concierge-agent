"""State-changing booking, cancellation, history, and traveler preference tools."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from concierge_agent.memory.store import get_memory_store
from concierge_agent.models.schemas import (
    BookFlightRequest,
    BookingConfirmationResult,
    BookingHistoryRequest,
    BookingHistoryResult,
    BookingRecordView,
    CancelBookingRequest,
    CancellationResult,
    FieldErrorDetail,
    ReserveHotelRequest,
    SavePreferenceRequest,
    SavePreferenceResult,
    ToolErrorResponse,
)
from concierge_agent.tools.synthetic_data import SYNTHETIC_FLIGHTS, SYNTHETIC_HOTELS

HIGH_RISK_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "reserve_hotel_room",
        "book_synthetic_flight",
        "cancel_confirmed_booking",
    }
)


def _validation_error_response(
    tool_name: str,
    exc: ValidationError,
    *,
    recovery_suggestion: str,
    suggested_next_tool: str | None = None,
) -> dict[str, Any]:
    field_errors = [
        FieldErrorDetail(
            field=".".join(str(part) for part in err.get("loc", ())) or "input",
            issue=str(err.get("msg", "Invalid value.")),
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
        suggested_next_tool=suggested_next_tool,
    ).model_dump(mode="json")


def reserve_hotel_room(
    hotel_id: str,
    guest_name: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 1,
    special_requests: str = "",
    user_id: str = "default_traveler",
) -> dict[str, Any]:
    """Reserve a synthetic hotel room and persist the confirmed booking in SQLite.

    HIGH-RISK ACTION: Protected by the Human-in-the-Loop confirmation gate before execution.
    Validates hotel availability, date ordering, and guest limits, then writes a persistent
    booking record to SQLite. Returns structured recovery guidance when sold out or invalid.

    Args:
        hotel_id: Exact synthetic hotel identifier from ``search_synthetic_hotels``
            (e.g., ``"HTL-TYO-101"``).
        guest_name: Primary guest full name (non-empty string, 2-80 characters).
        check_in_date: Stay check-in date in ISO ``YYYY-MM-DD`` format.
        check_out_date: Stay check-out date in ISO ``YYYY-MM-DD`` format; must be strictly
            after ``check_in_date``.
        guests: Number of guests staying in the room (1 to 8). Defaults to ``1``.
        special_requests: Optional non-sensitive preferences (e.g., ``"high floor"``).
            Must never include payment cards or government IDs. Defaults to ``""``.
        user_id: Traveler account identifier for persistent booking ownership.
            Defaults to ``"default_traveler"``.

    Returns:
        A JSON-serializable ``BookingConfirmationResult`` (``status == "confirmed"``) with
        a persistent ``booking_id`` and synthetic ``total_cost_usd``, or a structured
        ``ToolErrorResponse`` (``status == "error"``) with ``alternative_options``.
    """
    tool_name = "reserve_hotel_room"
    try:
        req = ReserveHotelRequest(
            hotel_id=hotel_id,
            guest_name=guest_name,
            check_in_date=check_in_date,  # type: ignore[arg-type]
            check_out_date=check_out_date,  # type: ignore[arg-type]
            guests=guests,
            special_requests=special_requests,
            user_id=user_id,
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion=(
                "Verify hotel_id, guest_name, guests (1-8), and check_out_date > check_in_date."
            ),
            suggested_next_tool="search_synthetic_hotels",
        )

    hotel = next(
        (h for h in SYNTHETIC_HOTELS if h["hotel_id"].upper() == req.hotel_id.upper()),
        None,
    )
    if hotel is None:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="HOTEL_NOT_FOUND",
            message=f"Synthetic hotel ID '{req.hotel_id}' does not exist.",
            recovery_suggestion=(
                "Call search_synthetic_hotels first to obtain a valid hotel_id."
            ),
            retryable=True,
            suggested_next_tool="search_synthetic_hotels",
            alternative_options=[
                f"{h['hotel_id']} ({h['city']} - {h['name']})"
                for h in SYNTHETIC_HOTELS
                if h["rooms_available"] > 0
            ],
        ).model_dump(mode="json")

    if hotel["rooms_available"] <= 0:
        same_city = [
            f"{h['hotel_id']} ({h['name']}, ${h['nightly_rate_usd']:.0f}/night)"
            for h in SYNTHETIC_HOTELS
            if h["city"] == hotel["city"] and h["rooms_available"] > 0
        ]
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="HOTEL_SOLD_OUT",
            message=f"Hotel '{hotel['name']}' ({hotel['hotel_id']}) currently has 0 rooms available.",
            recovery_suggestion=(
                "Propose one of the available hotels in alternative_options to the traveler "
                "and confirm before retrying reserve_hotel_room."
            ),
            retryable=True,
            suggested_next_tool="search_synthetic_hotels",
            alternative_options=same_city,
        ).model_dump(mode="json")

    nights = (req.check_out_date - req.check_in_date).days
    total_cost = round(hotel["nightly_rate_usd"] * nights, 2)
    policy = (
        "Free cancellation up to 48 hours before check-in (synthetic policy)."
        if hotel["free_cancellation"]
        else "Non-refundable promotional rate (20% synthetic cancellation fee)."
    )

    store = get_memory_store()
    record = store.create_booking(
        user_id=req.user_id,
        booking_type="hotel",
        item_id=hotel["hotel_id"],
        item_name=hotel["name"],
        traveler_name=req.guest_name,
        start_date=req.check_in_date.isoformat(),
        end_date=req.check_out_date.isoformat(),
        total_cost_usd=total_cost,
        cancellation_policy=policy,
    )

    return BookingConfirmationResult(
        booking_id=record["booking_id"],
        booking_type="hotel",
        item_id=record["item_id"],
        item_name=record["item_name"],
        traveler_name=record["traveler_name"],
        start_date=record["start_date"],
        end_date=record["end_date"],
        total_cost_usd=record["total_cost_usd"],
        cancellation_policy=record["cancellation_policy"],
    ).model_dump(mode="json")


def book_synthetic_flight(
    flight_id: str,
    passenger_name: str,
    departure_date: str,
    seat_preference: str = "any",
    user_id: str = "default_traveler",
) -> dict[str, Any]:
    """Book a synthetic flight ticket and persist the confirmed reservation in SQLite.

    HIGH-RISK ACTION: Protected by the Human-in-the-Loop confirmation gate before execution.
    Verifies flight existence and seat availability, then persists the synthetic ticket.

    Args:
        flight_id: Exact synthetic flight identifier from ``search_synthetic_flights``
            (e.g., ``"FL-ICN-NRT-101"``).
        passenger_name: Primary passenger full name (2-80 characters).
        departure_date: Departure date in ISO ``YYYY-MM-DD`` format.
        seat_preference: Preferred seat placement; one of ``"window"``, ``"aisle"``,
            or ``"any"``. Defaults to ``"any"``.
        user_id: Traveler account identifier for persistent booking history.
            Defaults to ``"default_traveler"``.

    Returns:
        A JSON-serializable ``BookingConfirmationResult`` (``status == "confirmed"``) on
        success, or a structured ``ToolErrorResponse`` (``status == "error"``) containing
        alternative flights when sold out or invalid.
    """
    tool_name = "book_synthetic_flight"
    try:
        req = BookFlightRequest(
            flight_id=flight_id,
            passenger_name=passenger_name,
            departure_date=departure_date,  # type: ignore[arg-type]
            seat_preference=seat_preference,  # type: ignore[arg-type]
            user_id=user_id,
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion=(
                "Provide a valid flight_id, passenger_name, ISO YYYY-MM-DD departure_date, "
                "and seat_preference in {window, aisle, any}."
            ),
            suggested_next_tool="search_synthetic_flights",
        )

    flight = next(
        (f for f in SYNTHETIC_FLIGHTS if f["flight_id"].upper() == req.flight_id.upper()),
        None,
    )
    if flight is None:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="FLIGHT_NOT_FOUND",
            message=f"Synthetic flight ID '{req.flight_id}' was not found.",
            recovery_suggestion="Run search_synthetic_flights to retrieve an active flight_id.",
            retryable=True,
            suggested_next_tool="search_synthetic_flights",
            alternative_options=[
                f"{f['flight_id']} ({f['origin_iata']}->{f['destination_iata']}, ${f['price_usd']:.0f})"
                for f in SYNTHETIC_FLIGHTS
                if f["seats_remaining"] > 0
            ],
        ).model_dump(mode="json")

    if flight["seats_remaining"] <= 0:
        same_route = [
            f"{f['flight_id']} ({f['cabin_class']}, ${f['price_usd']:.0f})"
            for f in SYNTHETIC_FLIGHTS
            if f["origin_iata"] == flight["origin_iata"]
            and f["destination_iata"] == flight["destination_iata"]
            and f["seats_remaining"] > 0
        ]
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="FLIGHT_SOLD_OUT",
            message=f"Flight '{flight['flight_id']}' currently has 0 seats remaining.",
            recovery_suggestion=(
                "Offer the available alternative flights on the same route and request confirmation."
            ),
            retryable=True,
            suggested_next_tool="search_synthetic_flights",
            alternative_options=same_route,
        ).model_dump(mode="json")

    policy = (
        "Full refund if cancelled at least 24 hours before departure (synthetic policy)."
        if flight["refundable"]
        else "Non-refundable fare (25% synthetic cancellation fee)."
    )
    item_name = (
        f"{flight['airline']} {flight['origin_iata']}->{flight['destination_iata']} "
        f"({flight['cabin_class']}, seat={req.seat_preference})"
    )

    store = get_memory_store()
    record = store.create_booking(
        user_id=req.user_id,
        booking_type="flight",
        item_id=flight["flight_id"],
        item_name=item_name,
        traveler_name=req.passenger_name,
        start_date=req.departure_date.isoformat(),
        end_date=None,
        total_cost_usd=flight["price_usd"],
        cancellation_policy=policy,
    )

    return BookingConfirmationResult(
        booking_id=record["booking_id"],
        booking_type="flight",
        item_id=record["item_id"],
        item_name=record["item_name"],
        traveler_name=record["traveler_name"],
        start_date=record["start_date"],
        end_date=record["end_date"],
        total_cost_usd=record["total_cost_usd"],
        cancellation_policy=record["cancellation_policy"],
    ).model_dump(mode="json")


def cancel_confirmed_booking(
    booking_id: str,
    reason: str = "Traveler requested cancellation",
    user_id: str = "default_traveler",
) -> dict[str, Any]:
    """Cancel an existing confirmed synthetic booking and calculate the synthetic refund.

    HIGH-RISK ACTION: Protected by the Human-in-the-Loop confirmation gate before execution.
    Looks up the persisted booking in SQLite, verifies ownership and status, updates its
    status to ``"cancelled"``, and calculates refund vs. cancellation fee.

    Args:
        booking_id: Persistent synthetic booking ID (e.g., ``"BK-HTL-1A2B3C"``).
        reason: Concise explanation for cancelling the booking (3-200 characters).
            Defaults to ``"Traveler requested cancellation"``.
        user_id: Owner traveler identifier used to verify authorization.
            Defaults to ``"default_traveler"``.

    Returns:
        A JSON-serializable ``CancellationResult`` (``status == "cancelled"``) on success,
        or a structured ``ToolErrorResponse`` (``status == "error"``) if the booking ID is
        missing, unauthorized, or already cancelled.
    """
    tool_name = "cancel_confirmed_booking"
    try:
        req = CancelBookingRequest(
            booking_id=booking_id,
            reason=reason,
            user_id=user_id,
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion="Provide a valid booking_id and a brief cancellation reason.",
            suggested_next_tool="get_user_booking_history",
        )

    store = get_memory_store()
    booking = store.get_booking(req.booking_id)
    if booking is None:
        existing_ids = [b["booking_id"] for b in store.list_bookings(req.user_id)]
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="BOOKING_NOT_FOUND",
            message=f"No booking found with ID '{req.booking_id}'.",
            recovery_suggestion=(
                "Call get_user_booking_history to inspect valid booking IDs for this traveler."
            ),
            retryable=True,
            suggested_next_tool="get_user_booking_history",
            alternative_options=existing_ids,
        ).model_dump(mode="json")

    if booking["user_id"] != req.user_id:
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="UNAUTHORIZED_BOOKING_ACCESS",
            message=f"Booking '{req.booking_id}' does not belong to user '{req.user_id}'.",
            recovery_suggestion=(
                "Verify the active user_id via get_user_booking_history before retrying."
            ),
            retryable=False,
            suggested_next_tool="get_user_booking_history",
        ).model_dump(mode="json")

    if booking["booking_status"] == "cancelled":
        return ToolErrorResponse(
            tool_name=tool_name,
            error_code="BOOKING_ALREADY_CANCELLED",
            message=f"Booking '{req.booking_id}' was already cancelled.",
            recovery_suggestion=(
                "Inform the traveler that no further cancellation action is required."
            ),
            retryable=False,
        ).model_dump(mode="json")

    total = float(booking["total_cost_usd"])
    is_free = "free cancellation" in booking["cancellation_policy"].lower() or (
        "full refund" in booking["cancellation_policy"].lower()
    )
    fee = 0.0 if is_free else round(total * 0.2, 2)
    refund = round(total - fee, 2)

    store.cancel_booking(req.booking_id, req.reason)
    return CancellationResult(
        booking_id=req.booking_id,
        refund_amount_usd=refund,
        cancellation_fee_usd=fee,
        message=(
            f"Booking {req.booking_id} cancelled. Synthetic refund of ${refund:.2f} "
            f"(fee: ${fee:.2f})."
        ),
    ).model_dump(mode="json")


def get_user_booking_history(
    user_id: str = "default_traveler",
    include_cancelled: bool = True,
) -> dict[str, Any]:
    """Retrieve persistent synthetic bookings for a traveler from SQLite storage.

    Args:
        user_id: Traveler account identifier whose bookings should be queried.
            Defaults to ``"default_traveler"``.
        include_cancelled: Whether to include previously cancelled reservations in the
            returned list. Defaults to ``True``.

    Returns:
        A JSON-serializable ``BookingHistoryResult`` containing all matching booking
        records, or a ``ToolErrorResponse`` if validation fails.
    """
    tool_name = "get_user_booking_history"
    try:
        req = BookingHistoryRequest(user_id=user_id, include_cancelled=include_cancelled)
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion="Provide a valid non-empty user_id string.",
        )

    store = get_memory_store()
    rows = store.list_bookings(req.user_id, include_cancelled=req.include_cancelled)
    views = [
        BookingRecordView(
            booking_id=r["booking_id"],
            booking_type=r["booking_type"],
            item_id=r["item_id"],
            item_name=r["item_name"],
            traveler_name=r["traveler_name"],
            start_date=r["start_date"],
            end_date=r["end_date"],
            total_cost_usd=r["total_cost_usd"],
            booking_status=r["booking_status"],
            created_at=r["created_at"],
        )
        for r in rows
    ]
    return BookingHistoryResult(
        user_id=req.user_id,
        total_bookings=len(views),
        bookings=views,
    ).model_dump(mode="json")


def save_traveler_preference(
    preference_key: str,
    preference_value: str,
    user_id: str = "default_traveler",
) -> dict[str, Any]:
    """Persist a durable traveler preference in SQLite with automatic PII redaction.

    Saves lifestyle preferences (such as dietary restrictions, seat preference, or hotel
    style) across sessions while stripping any accidentally included PII before storage.

    Args:
        preference_key: Identifier for the preference category using alphanumeric, dot,
            hyphen, or underscore characters (e.g., ``"dietary"``, ``"seat_preference"``).
        preference_value: Preference value to store (1-200 characters). Any email, phone,
            card number, or passport number is automatically masked before persistence.
        user_id: Traveler account identifier. Defaults to ``"default_traveler"``.

    Returns:
        A JSON-serializable ``SavePreferenceResult`` indicating whether PII redaction
        occurred, or a ``ToolErrorResponse`` if schema validation fails.
    """
    tool_name = "save_traveler_preference"
    try:
        req = SavePreferenceRequest(
            user_id=user_id,
            preference_key=preference_key,
            preference_value=preference_value,
        )
    except ValidationError as exc:
        return _validation_error_response(
            tool_name,
            exc,
            recovery_suggestion=(
                "Use an alphanumeric/underscore preference_key (2-50 chars) and a non-empty "
                "preference_value (1-200 chars)."
            ),
        )

    store = get_memory_store()
    stored_val, was_redacted = store.upsert_preference(
        req.user_id, req.preference_key, req.preference_value
    )
    return SavePreferenceResult(
        user_id=req.user_id,
        preference_key=req.preference_key,
        preference_value=stored_val,
        pii_redacted=was_redacted,
    ).model_dump(mode="json")
