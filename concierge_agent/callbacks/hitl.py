"""Human-in-the-Loop (HITL) confirmation gate for high-risk booking and cancellation tools."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import date
from typing import Any

from concierge_agent.memory.store import get_memory_store
from concierge_agent.models.schemas import HITLPendingResponse
from concierge_agent.observability.logger import get_logger
from concierge_agent.observability.pii_redactor import redact_payload
from concierge_agent.tools.booking_tools import HIGH_RISK_TOOL_NAMES
from concierge_agent.tools.synthetic_data import SYNTHETIC_FLIGHTS, SYNTHETIC_HOTELS

logger = get_logger("callbacks.hitl")

ApprovalPromptCallback = Callable[[HITLPendingResponse], bool]


def compute_confirmation_token(tool_name: str, tool_args: dict[str, Any]) -> str:
    """Compute a deterministic confirmation token bound to a high-risk tool and its arguments."""
    canonical = json.dumps(
        {"tool_name": tool_name, "tool_args": tool_args},
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:10].upper()
    return f"CONFIRM-{digest}"


def estimate_high_risk_action_impact(
    tool_name: str, tool_args: dict[str, Any]
) -> tuple[str, float | None]:
    """Build a human-readable summary and estimated synthetic USD cost for confirmation."""
    if tool_name == "reserve_hotel_room":
        hotel_id = str(tool_args.get("hotel_id", "")).upper()
        hotel = next((h for h in SYNTHETIC_HOTELS if h["hotel_id"] == hotel_id), None)
        guest = str(tool_args.get("guest_name", "Traveler"))
        check_in = str(tool_args.get("check_in_date", ""))
        check_out = str(tool_args.get("check_out_date", ""))
        cost: float | None = None
        hotel_label = hotel["name"] if hotel else hotel_id
        if hotel and check_in and check_out:
            try:
                nights = (date.fromisoformat(check_out) - date.fromisoformat(check_in)).days
                if nights > 0:
                    cost = round(float(hotel["nightly_rate_usd"]) * nights, 2)
            except ValueError:
                cost = None
        cost_str = f" (est. ${cost:.2f} USD synthetic)" if cost is not None else ""
        return (
            f"Reserve hotel {hotel_label} [{hotel_id}] for {guest} "
            f"from {check_in} to {check_out}{cost_str}",
            cost,
        )

    if tool_name == "book_synthetic_flight":
        flight_id = str(tool_args.get("flight_id", "")).upper()
        flight = next((f for f in SYNTHETIC_FLIGHTS if f["flight_id"] == flight_id), None)
        passenger = str(tool_args.get("passenger_name", "Passenger"))
        dep_date = str(tool_args.get("departure_date", ""))
        cost = float(flight["price_usd"]) if flight else None
        route = (
            f"{flight['origin_iata']}->{flight['destination_iata']} ({flight['airline']})"
            if flight
            else flight_id
        )
        cost_str = f" (${cost:.2f} USD synthetic)" if cost is not None else ""
        return (
            f"Book flight {route} [{flight_id}] for {passenger} on {dep_date}{cost_str}",
            cost,
        )

    if tool_name == "cancel_confirmed_booking":
        booking_id = str(tool_args.get("booking_id", ""))
        reason = str(tool_args.get("reason", "Traveler requested cancellation"))
        booking = get_memory_store().get_booking(booking_id)
        cost = float(booking["total_cost_usd"]) if booking else None
        return (
            f"Cancel confirmed booking {booking_id} (reason: {reason})",
            cost,
        )

    return (f"Execute high-risk action {tool_name}", None)


class HumanInTheLoopGate:
    """Enforces explicit user confirmation before any high-risk booking/cancellation runs.

    Supports three confirmation channels:
    1. ADK native ``tool_context.tool_confirmation`` (via ``tool_context.request_confirmation``).
    2. Session-state one-time approval tokens (``state["hitl_approved_tokens"]``).
    3. Optional interactive approval callback for CLI sessions.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        high_risk_tools: frozenset[str] = HIGH_RISK_TOOL_NAMES,
        interactive_approval_callback: ApprovalPromptCallback | None = None,
    ) -> None:
        self.enabled = enabled
        self.high_risk_tools = high_risk_tools
        self.interactive_approval_callback = interactive_approval_callback

    def is_high_risk(self, tool_name: str) -> bool:
        """Return True if the tool requires explicit human confirmation."""
        return tool_name in self.high_risk_tools

    def evaluate(
        self,
        *,
        tool_name: str,
        tool_args: dict[str, Any],
        tool_context: Any,
        session_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return ``None`` to allow execution or a ``HITLPendingResponse`` dict to pause/block."""
        if not self.enabled or not self.is_high_risk(tool_name):
            return None

        token = compute_confirmation_token(tool_name, tool_args)
        action_summary, estimated_cost = estimate_high_risk_action_impact(tool_name, tool_args)

        # Channel 1: ADK native ToolConfirmation (resumable confirmation flow)
        adk_confirmation = getattr(tool_context, "tool_confirmation", None)
        if adk_confirmation is not None and getattr(adk_confirmation, "confirmed", False) is True:
            logger.info(
                event="hitl_confirmation_granted",
                message=f"ADK ToolConfirmation granted for high-risk tool '{tool_name}'.",
                session_id=session_id,
                tool_name=tool_name,
                data={"channel": "adk_tool_confirmation", "confirmation_token": token},
            )
            return None

        # Channel 2: Session-scoped one-time confirmation token
        state = getattr(tool_context, "state", None)
        if state is not None:
            approved_tokens = list(state.get("hitl_approved_tokens", []))
            if token in approved_tokens:
                approved_tokens.remove(token)
                state["hitl_approved_tokens"] = approved_tokens
                logger.info(
                    event="hitl_confirmation_granted",
                    message=f"One-time confirmation token accepted for '{tool_name}'.",
                    session_id=session_id,
                    tool_name=tool_name,
                    data={"channel": "session_token", "confirmation_token": token},
                )
                return None

        pending = HITLPendingResponse(
            tool_name=tool_name,
            action_summary=action_summary,
            confirmation_token=token,
            estimated_cost_usd=estimated_cost,
            prompt_for_user=(
                f"Confirmation required before executing high-risk action: {action_summary}. "
                f"Reply with approval token '{token}' or confirm explicitly to proceed."
            ),
        )

        # Channel 3: Optional synchronous interactive CLI prompt
        if self.interactive_approval_callback is not None:
            approved = bool(self.interactive_approval_callback(pending))
            if approved:
                logger.info(
                    event="hitl_confirmation_granted",
                    message=f"Interactive user confirmation granted for '{tool_name}'.",
                    session_id=session_id,
                    tool_name=tool_name,
                    data={"channel": "interactive_cli", "confirmation_token": token},
                )
                return None

        # Request ADK native confirmation pause when supported by ToolContext
        request_confirmation_fn = getattr(tool_context, "request_confirmation", None)
        if callable(request_confirmation_fn):
            try:
                request_confirmation_fn(
                    hint=pending.prompt_for_user,
                    payload={
                        "tool_name": tool_name,
                        "confirmation_token": token,
                        "action_summary": action_summary,
                        "estimated_cost_usd": estimated_cost,
                    },
                )
            except Exception as exc:
                logger.warning(
                    event="hitl_adk_request_confirmation_fallback",
                    message="Falling back to structured pending_confirmation payload.",
                    session_id=session_id,
                    tool_name=tool_name,
                    data={"reason": type(exc).__name__},
                )

        if state is not None:
            state["hitl_pending_action"] = pending.model_dump(mode="json")

        logger.warning(
            event="hitl_confirmation_required",
            message=f"Blocked high-risk tool '{tool_name}' pending explicit user confirmation.",
            session_id=session_id,
            tool_name=tool_name,
            data={
                "confirmation_token": token,
                "action_summary": action_summary,
                "estimated_cost_usd": estimated_cost,
                "tool_args": redact_payload(tool_args),
            },
        )
        return pending.model_dump(mode="json")
