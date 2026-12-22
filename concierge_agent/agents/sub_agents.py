"""Specialized ADK sub-agents combining Parallel research, Sequential planning, and Model Routing."""

from __future__ import annotations

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent

from concierge_agent.config import ModelRouter, TaskComplexity
from concierge_agent.prompts import (
    BOOKING_AGENT_INSTRUCTION,
    FLIGHT_RESEARCH_INSTRUCTION,
    HOTEL_RESEARCH_INSTRUCTION,
    ITINERARY_PLANNER_INSTRUCTION,
    ITINERARY_SUMMARIZER_INSTRUCTION,
    LIFESTYLE_RESEARCH_INSTRUCTION,
)
from concierge_agent.tools.booking_tools import (
    book_synthetic_flight,
    cancel_confirmed_booking,
    get_user_booking_history,
    reserve_hotel_room,
)
from concierge_agent.tools.travel_tools import (
    check_destination_weather,
    recommend_local_experiences,
    search_synthetic_flights,
    search_synthetic_hotels,
)


def build_flight_research_agent(router: ModelRouter) -> LlmAgent:
    """Fast Gemini Flash agent dedicated to flight discovery."""
    return LlmAgent(
        name="flight_research_agent",
        model=router.select_model(TaskComplexity.FAST_SEARCH),
        description="Searches synthetic flight routes, schedules, and fares quickly using Gemini Flash.",
        instruction=FLIGHT_RESEARCH_INSTRUCTION,
        tools=[search_synthetic_flights],
        output_key="flight_research_findings",
    )


def build_hotel_research_agent(router: ModelRouter) -> LlmAgent:
    """Fast Gemini Flash agent dedicated to hotel discovery."""
    return LlmAgent(
        name="hotel_research_agent",
        model=router.select_model(TaskComplexity.FAST_SEARCH),
        description="Searches synthetic hotels, nightly rates, and amenities quickly using Gemini Flash.",
        instruction=HOTEL_RESEARCH_INSTRUCTION,
        tools=[search_synthetic_hotels],
        output_key="hotel_research_findings",
    )


def build_lifestyle_research_agent(router: ModelRouter) -> LlmAgent:
    """Fast Gemini Flash agent dedicated to local dining, activities, and weather."""
    return LlmAgent(
        name="lifestyle_research_agent",
        model=router.select_model(TaskComplexity.FAST_SEARCH),
        description="Finds synthetic dining, local experiences, and weather forecasts using Gemini Flash.",
        instruction=LIFESTYLE_RESEARCH_INSTRUCTION,
        tools=[recommend_local_experiences, check_destination_weather],
        output_key="lifestyle_research_findings",
    )


def build_trip_planning_pipeline(router: ModelRouter) -> SequentialAgent:
    """Build the Parallel-Research -> Pro-Itinerary-Planner -> Flash-Summarizer pipeline."""
    parallel_research = ParallelAgent(
        name="parallel_travel_research",
        description=(
            "Concurrently gathers synthetic flights, hotels, dining/experiences, and weather "
            "using fast Gemini Flash specialist agents."
        ),
        sub_agents=[
            build_flight_research_agent(router),
            build_hotel_research_agent(router),
            build_lifestyle_research_agent(router),
        ],
    )

    itinerary_planner = LlmAgent(
        name="itinerary_planner_agent",
        model=router.select_model(TaskComplexity.COMPLEX_PLANNING),
        description=(
            "Synthesizes multi-constraint, budget-balanced itineraries using Gemini Pro reasoning."
        ),
        instruction=ITINERARY_PLANNER_INSTRUCTION,
        output_key="detailed_itinerary",
    )

    itinerary_summarizer = LlmAgent(
        name="itinerary_summarizer_agent",
        model=router.select_model(TaskComplexity.FAST_SUMMARY),
        description="Produces a crisp executive summary and next-step booking prompt using Gemini Flash.",
        instruction=ITINERARY_SUMMARIZER_INSTRUCTION,
        output_key="executive_trip_summary",
    )

    return SequentialAgent(
        name="trip_planning_pipeline",
        description=(
            "End-to-end travel planning workflow: parallel Flash research followed by "
            "Gemini Pro itinerary reasoning and fast Flash executive summarization."
        ),
        sub_agents=[parallel_research, itinerary_planner, itinerary_summarizer],
    )


def build_booking_concierge_agent(router: ModelRouter) -> LlmAgent:
    """Build the high-stakes booking specialist using Gemini Pro with HITL-protected tools."""
    return LlmAgent(
        name="booking_concierge_agent",
        model=router.select_model(TaskComplexity.HIGH_STAKES_REASONING),
        description=(
            "Handles synthetic booking history lookups and HITL-protected flight/hotel "
            "bookings and cancellations with Gemini Pro policy verification."
        ),
        instruction=BOOKING_AGENT_INSTRUCTION,
        tools=[
            get_user_booking_history,
            reserve_hotel_room,
            book_synthetic_flight,
            cancel_confirmed_booking,
        ],
    )
