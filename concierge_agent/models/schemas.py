"""Strict Pydantic v2 input/output schemas and structured recovery error objects."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictSchema(BaseModel):
    """Base schema enforcing strict field validation and rejecting unknown fields."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ---------------------------------------------------------------------------
# Structured Guided Error & HITL Confirmation Contracts
# ---------------------------------------------------------------------------


class FieldErrorDetail(StrictSchema):
    """Describes an individual parameter validation failure."""

    field: str = Field(..., description="Parameter name that failed validation.")
    issue: str = Field(..., description="Human- and LLM-readable validation reason.")


class ToolErrorResponse(StrictSchema):
    """Structured error payload allowing an LLM to self-correct without crashing."""

    status: Literal["error"] = "error"
    tool_name: str = Field(..., description="Name of the tool that produced this error.")
    error_code: str = Field(
        ...,
        description="Machine-readable error category (e.g., VALIDATION_ERROR, NOT_FOUND).",
    )
    message: str = Field(..., description="Clear explanation of what went wrong.")
    field_errors: list[FieldErrorDetail] = Field(
        default_factory=list,
        description="Optional list of per-field schema validation issues.",
    )
    recovery_suggestion: str = Field(
        ...,
        description="Actionable guidance telling the agent how to recover on the next step.",
    )
    retryable: bool = Field(
        default=True,
        description="Whether retrying with corrected arguments is expected to succeed.",
    )
    suggested_next_tool: str | None = Field(
        default=None,
        description="Optional alternative tool name recommended for recovery.",
    )
    alternative_options: list[str] = Field(
        default_factory=list,
        description="Valid alternatives or available values the agent can choose from.",
    )


class HITLPendingResponse(StrictSchema):
    """Structured response returned when a high-risk tool requires explicit user approval."""

    status: Literal["pending_confirmation"] = "pending_confirmation"
    tool_name: str = Field(..., description="High-risk tool awaiting human confirmation.")
    action_summary: str = Field(..., description="Exact action summary for the user to approve.")
    risk_level: Literal["high"] = "high"
    confirmation_token: str = Field(
        ..., description="Deterministic approval token bound to this action."
    )
    estimated_cost_usd: float | None = Field(
        default=None, description="Estimated synthetic cost in USD if applicable."
    )
    prompt_for_user: str = Field(
        ..., description="Clear confirmation question to present to the user."
    )


# ---------------------------------------------------------------------------
# Travel Search Tool Schemas
# ---------------------------------------------------------------------------


class FlightSearchRequest(StrictSchema):
    """Input contract for `search_synthetic_flights`."""

    origin_iata: str = Field(
        ...,
        min_length=3,
        max_length=3,
        description="3-letter IATA airport code for departure (e.g., ICN, SFO, JFK).",
    )
    destination_iata: str = Field(
        ...,
        min_length=3,
        max_length=3,
        description="3-letter IATA airport code for arrival (e.g., NRT, CDG, LHR).",
    )
    departure_date: date = Field(..., description="Departure date in ISO YYYY-MM-DD format.")
    cabin_class: Literal["economy", "premium_economy", "business"] = Field(
        default="economy",
        description="Requested flight cabin class.",
    )
    max_price_usd: float | None = Field(
        default=None,
        gt=0,
        le=20000,
        description="Optional maximum synthetic price cap in USD.",
    )
    nonstop_only: bool = Field(
        default=False,
        description="If true, return only nonstop flights.",
    )

    @field_validator("origin_iata", "destination_iata")
    @classmethod
    def normalize_iata(cls, value: str) -> str:
        code = value.upper()
        if not code.isalpha():
            raise ValueError("IATA airport code must contain exactly 3 ASCII letters.")
        return code

    @model_validator(mode="after")
    def ensure_distinct_airports(self) -> FlightSearchRequest:
        if self.origin_iata == self.destination_iata:
            raise ValueError("origin_iata and destination_iata must be different airports.")
        return self


class FlightOption(StrictSchema):
    """Single synthetic flight offer."""

    flight_id: str
    airline: str
    origin_iata: str
    destination_iata: str
    departure_date: str
    departure_time_local: str
    arrival_time_local: str
    duration_hours: float
    stops: int
    cabin_class: str
    price_usd: float
    seats_remaining: int
    refundable: bool


class FlightSearchResult(StrictSchema):
    """Output contract for `search_synthetic_flights`."""

    status: Literal["success"] = "success"
    origin_iata: str
    destination_iata: str
    departure_date: str
    total_matches: int
    flights: list[FlightOption]
    is_synthetic_data: bool = True


class HotelSearchRequest(StrictSchema):
    """Input contract for `search_synthetic_hotels`."""

    city: str = Field(..., min_length=2, max_length=60, description="Destination city name.")
    check_in_date: date = Field(..., description="Hotel check-in date (YYYY-MM-DD).")
    check_out_date: date = Field(..., description="Hotel check-out date (YYYY-MM-DD).")
    guests: int = Field(default=1, ge=1, le=8, description="Number of guests (1-8).")
    max_nightly_rate_usd: float | None = Field(
        default=None,
        gt=0,
        le=5000,
        description="Optional maximum nightly rate in USD.",
    )
    required_amenities: list[str] = Field(
        default_factory=list,
        description="Optional amenity filters such as wifi, breakfast, gym, spa.",
    )

    @model_validator(mode="after")
    def ensure_valid_stay_dates(self) -> HotelSearchRequest:
        if self.check_out_date <= self.check_in_date:
            raise ValueError("check_out_date must be strictly after check_in_date.")
        if (self.check_out_date - self.check_in_date).days > 30:
            raise ValueError("Synthetic hotel stays are limited to at most 30 nights.")
        return self


class HotelOption(StrictSchema):
    """Single synthetic hotel offer."""

    hotel_id: str
    name: str
    city: str
    neighborhood: str
    star_rating: float
    nightly_rate_usd: float
    total_stay_usd: float
    nights: int
    amenities: list[str]
    rooms_available: int
    free_cancellation: bool


class HotelSearchResult(StrictSchema):
    """Output contract for `search_synthetic_hotels`."""

    status: Literal["success"] = "success"
    city: str
    check_in_date: str
    check_out_date: str
    nights: int
    total_matches: int
    hotels: list[HotelOption]
    is_synthetic_data: bool = True


class LocalExperienceRequest(StrictSchema):
    """Input contract for `recommend_local_experiences`."""

    city: str = Field(..., min_length=2, max_length=60, description="Destination city name.")
    category: Literal["dining", "culture", "outdoor", "wellness", "all"] = Field(
        default="all",
        description="Lifestyle category filter.",
    )
    max_budget_usd: float | None = Field(
        default=None,
        gt=0,
        le=2000,
        description="Optional per-person maximum synthetic price in USD.",
    )
    dietary_or_style_note: str | None = Field(
        default=None,
        max_length=120,
        description="Optional dietary or style preference (e.g., vegetarian, quiet, family).",
    )


class LocalExperienceItem(StrictSchema):
    """Single synthetic local experience or restaurant recommendation."""

    experience_id: str
    name: str
    city: str
    category: str
    neighborhood: str
    estimated_cost_usd: float
    duration_hours: float
    indoor: bool
    tags: list[str]
    summary: str


class LocalExperienceResult(StrictSchema):
    """Output contract for `recommend_local_experiences`."""

    status: Literal["success"] = "success"
    city: str
    category: str
    total_matches: int
    experiences: list[LocalExperienceItem]
    is_synthetic_data: bool = True


class WeatherForecastRequest(StrictSchema):
    """Input contract for `check_destination_weather`."""

    city: str = Field(..., min_length=2, max_length=60, description="Destination city name.")
    travel_date: date = Field(..., description="Target date in YYYY-MM-DD format.")


class WeatherForecastResult(StrictSchema):
    """Output contract for `check_destination_weather`."""

    status: Literal["success"] = "success"
    city: str
    travel_date: str
    condition: str
    high_celsius: int
    low_celsius: int
    precipitation_chance_pct: int
    packing_tip: str
    is_synthetic_data: bool = True


# ---------------------------------------------------------------------------
# Booking & Preference Tool Schemas
# ---------------------------------------------------------------------------


class ReserveHotelRequest(StrictSchema):
    """Input contract for high-risk tool `reserve_hotel_room`."""

    hotel_id: str = Field(..., min_length=4, max_length=32, description="Synthetic hotel ID.")
    guest_name: str = Field(..., min_length=2, max_length=80, description="Primary guest full name.")
    check_in_date: date = Field(..., description="Check-in date (YYYY-MM-DD).")
    check_out_date: date = Field(..., description="Check-out date (YYYY-MM-DD).")
    guests: int = Field(default=1, ge=1, le=8, description="Number of guests (1-8).")
    special_requests: str = Field(
        default="",
        max_length=200,
        description="Optional non-sensitive stay preferences (no payment or ID info).",
    )
    user_id: str = Field(default="default_traveler", min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_dates(self) -> ReserveHotelRequest:
        if self.check_out_date <= self.check_in_date:
            raise ValueError("check_out_date must be after check_in_date.")
        return self


class BookFlightRequest(StrictSchema):
    """Input contract for high-risk tool `book_synthetic_flight`."""

    flight_id: str = Field(..., min_length=4, max_length=32, description="Synthetic flight ID.")
    passenger_name: str = Field(
        ..., min_length=2, max_length=80, description="Primary passenger full name."
    )
    departure_date: date = Field(..., description="Departure date (YYYY-MM-DD).")
    seat_preference: Literal["window", "aisle", "any"] = Field(
        default="any", description="Preferred seat type."
    )
    user_id: str = Field(default="default_traveler", min_length=1, max_length=64)


class BookingConfirmationResult(StrictSchema):
    """Output contract for confirmed synthetic flight or hotel reservations."""

    status: Literal["confirmed"] = "confirmed"
    booking_id: str
    booking_type: Literal["hotel", "flight"]
    item_id: str
    item_name: str
    traveler_name: str
    start_date: str
    end_date: str | None = None
    total_cost_usd: float
    cancellation_policy: str
    is_synthetic_data: bool = True


class CancelBookingRequest(StrictSchema):
    """Input contract for high-risk tool `cancel_confirmed_booking`."""

    booking_id: str = Field(
        ...,
        min_length=4,
        max_length=40,
        description="Existing synthetic booking ID (e.g., BK-HTL-1001).",
    )
    reason: str = Field(
        default="Traveler requested cancellation",
        min_length=3,
        max_length=200,
        description="Short reason for cancellation.",
    )
    user_id: str = Field(default="default_traveler", min_length=1, max_length=64)


class CancellationResult(StrictSchema):
    """Output contract for `cancel_confirmed_booking`."""

    status: Literal["cancelled"] = "cancelled"
    booking_id: str
    refund_amount_usd: float
    cancellation_fee_usd: float
    message: str
    is_synthetic_data: bool = True


class BookingHistoryRequest(StrictSchema):
    """Input contract for `get_user_booking_history`."""

    user_id: str = Field(default="default_traveler", min_length=1, max_length=64)
    include_cancelled: bool = Field(
        default=True, description="Whether cancelled bookings should be included."
    )


class BookingRecordView(StrictSchema):
    """Serialized view of a stored booking record."""

    booking_id: str
    booking_type: str
    item_id: str
    item_name: str
    traveler_name: str
    start_date: str
    end_date: str | None = None
    total_cost_usd: float
    booking_status: str
    created_at: str


class BookingHistoryResult(StrictSchema):
    """Output contract for `get_user_booking_history`."""

    status: Literal["success"] = "success"
    user_id: str
    total_bookings: int
    bookings: list[BookingRecordView]


class SavePreferenceRequest(StrictSchema):
    """Input contract for `save_traveler_preference`."""

    user_id: str = Field(default="default_traveler", min_length=1, max_length=64)
    preference_key: str = Field(
        ...,
        min_length=2,
        max_length=50,
        pattern=r"^[a-zA-Z0-9_.-]+$",
        description="Preference category key (e.g., seat_preference, dietary, hotel_style).",
    )
    preference_value: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Preference value to persist (PII is automatically redacted).",
    )


class SavePreferenceResult(StrictSchema):
    """Output contract for `save_traveler_preference`."""

    status: Literal["saved"] = "saved"
    user_id: str
    preference_key: str
    preference_value: str
    pii_redacted: bool


# ---------------------------------------------------------------------------
# Governance, Guardrail, Self-Eval & Memory Models
# ---------------------------------------------------------------------------


class GuardrailDecision(StrictSchema):
    """Result of an input or output policy guardrail check."""

    allowed: bool
    policy_violations: list[str] = Field(default_factory=list)
    redacted_text: str | None = None
    block_reason: str | None = None


class SelfEvalResult(StrictSchema):
    """Structured output of lightweight self-evaluation on agent responses."""

    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    checks: dict[str, bool] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    remediation_note: str | None = None


class ConversationTurn(StrictSchema):
    """Single message turn tracked for history compaction."""

    role: Literal["user", "assistant", "system", "tool"]
    content: str
    turn_index: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CompactedHistory(StrictSchema):
    """Result of applying sliding-window + summarization history compaction."""

    was_compacted: bool
    original_turn_count: int
    compacted_turn_count: int
    estimated_tokens_before: int
    estimated_tokens_after: int
    summary: str
    retained_turns: list[ConversationTurn]
