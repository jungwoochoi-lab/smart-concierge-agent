# Smart Travel & Lifestyle Concierge Agent (Google ADK · Python 3.12)

A 100% synthetic, production-patterned multi-agent travel and lifestyle concierge built on **Google Agent Development Kit (ADK)** in Python 3.12. The repository root is directly runnable, testable completely offline via `pytest` and a golden regression evaluation suite, and ships with Terraform IaC and GitHub Actions CI.

---

## 1. Problem Definition

Single-agent LLM prototypes break down quickly on real concierge workflows:
- **Tool fragility**: Weak schemas or unhandled exceptions crash loops instead of helping the model self-correct invalid dates, airport codes, or sold-out inventory.
- **Context bloat & amnesia**: Long multi-turn travel sessions overflow token budgets, while stateless runs lose user preferences and bookings across restarts.
- **Cost vs. quality imbalance**: Running a heavy reasoning model on every lookup wastes latency and cost, while a lightweight model struggles with multi-constraint itinerary synthesis.
- **Unsafe autonomy**: Letting an agent book or cancel trips without explicit confirmation—or logging raw PII like emails, phones, and credit cards—creates major governance risks.
- **Opaque execution**: `print()` debugging cannot trace why a sub-agent chose a tool or correlate requests across agents and tools.

## 2. Solution Approach

This project solves all five challenges cleanly with a modular Google ADK architecture:
1. **Typed Tool Contracts & Guided Error Recovery**: Every tool uses strict Pydantic v2 `BaseModel` schemas (`extra="forbid"`), detailed Google-style docstrings, and returns structured `ToolErrorResponse` payloads (`error_code`, `recovery_suggestion`, `alternative_options`) instead of crashing.
2. **Durable Memory, Compaction & Non-Blocking Async Tasks**: Combines a clear system constitution (`prompts.py`), ADK `EventsCompactionConfig` + `SlidingWindowHistoryCompactor`, SQLite persistence (`DatabaseSessionService` + `SQLiteConciergeMemoryStore`), and a background `asyncio.Queue` worker (`AsyncMemoryManager`) that compacts history and extracts preferences without blocking UI latency.
3. **Strategic Multi-Agent Orchestration & Governance**: Uses a **Coordinator (`gemini-3.8-flash`)** delegating to a **Sequential/Parallel Trip Planning Pipeline** (parallel `gemini-3.8-flash` flight/hotel/lifestyle researchers → **`gemini-4-argon`** multi-constraint itinerary planner → `gemini-3.8-flash` summarizer) and a **`gemini-4-argon` Booking Specialist**, governed globally by an ADK `BasePlugin` (`ConciergeGovernancePlugin`) providing input/output guardrails, anti-hallucination self-evaluation, and a **Human-in-the-Loop (HITL)** confirmation gate on every booking and cancellation.
4. **Full-Stack Observability & Automatic PII Redaction**: Replaces `print()` entirely with PII-redacted single-line JSON logs, explicitly logs both `tool_intended_action` (before) and `tool_actual_outcome` (after), and connects `user_request → agent → tool` spans via OpenTelemetry distributed tracing.
5. **CI/CD, IaC & Regression Evaluation**: Zero hardcoded credentials (Google Secret Manager abstraction with local `.env` fallback), Terraform GCP provisioning (`terraform/`), GitHub Actions CI (`.github/workflows/ci.yml`), offline `pytest` suite (`tests/`), and a 12-case golden dataset regression suite (`eval/`).

---

## 3. Architecture Diagram

```mermaid
flowchart TD
    User["User Request (CLI / ADK Runner)"] --> RootSpan["OpenTelemetry Root Span<br/>concierge.user_request"]
    RootSpan --> PluginIn["ConciergeGovernancePlugin<br/>Input Guardrail + History Compaction + Async Pref Extraction"]
    PluginIn --> Coordinator["concierge_coordinator<br/>(LlmAgent · gemini-3.8-flash)"]

    Coordinator --> PrefTool["save_traveler_preference"]
    Coordinator --> Pipeline["trip_planning_pipeline<br/>(SequentialAgent)"]
    Coordinator --> BookingAgent["booking_concierge_agent<br/>(LlmAgent · gemini-4-argon)"]

    subgraph PipelineStages["Sequential Trip Planning Pipeline"]
        Parallel["parallel_travel_research<br/>(ParallelAgent)"]
        Parallel --> FlightAg["flight_research_agent<br/>(gemini-3.8-flash)"]
        Parallel --> HotelAg["hotel_research_agent<br/>(gemini-3.8-flash)"]
        Parallel --> LifestyleAg["lifestyle_research_agent<br/>(gemini-3.8-flash)"]
        FlightAg --> Planner["itinerary_planner_agent<br/>(gemini-4-argon)"]
        HotelAg --> Planner
        LifestyleAg --> Planner
        Planner --> Summarizer["itinerary_summarizer_agent<br/>(gemini-3.8-flash)"]
    end

    Pipeline --> Parallel

    BookingAgent --> HITL["HumanInTheLoopGate<br/>(before_tool_callback · request_confirmation)"]
    HITL -- "Unconfirmed" --> Pending["Return pending_confirmation<br/>+ Confirmation Token"]
    HITL -- "Confirmed" --> HighRiskTools["reserve_hotel_room / book_synthetic_flight<br/>/ cancel_confirmed_booking"]

    FlightAg --> TravelTools["search_synthetic_flights"]
    HotelAg --> HotelTools["search_synthetic_hotels"]
    LifestyleAg --> LifeTools["recommend_local_experiences<br/>check_destination_weather"]

    HighRiskTools --> SQLite["SQLite Persistent Store<br/>(ADK DatabaseSessionService + Concierge DB)"]
    PrefTool --> SQLite
    Summarizer --> PluginOut["Output Guardrail + Self-Eval<br/>+ PII Redaction + JSON Logs + OTel Spans"]
    PluginOut --> AsyncMem["AsyncMemoryManager<br/>(Background asyncio Worker)"]
    AsyncMem --> SQLite
```

---

## 4. Implementation Evidence Across All 5 Evaluation Areas (19 Criteria)

| Evaluation Area | Requirement | Primary Implementation Location |
|---|---|---|
| **1. Tool & Interface Design** | Detailed Google-style docstrings (purpose, all args, returns) | `concierge_agent/tools/travel_tools.py`, `concierge_agent/tools/booking_tools.py` |
| | Concrete, explicit tool naming (`search_synthetic_flights`, `reserve_hotel_room`, `cancel_confirmed_booking`, etc.) | `concierge_agent/tools/__init__.py` |
| | Strict Pydantic v2 input/output JSON schema validation (`extra="forbid"`) | `concierge_agent/models/schemas.py` |
| | Structured guided recovery errors (`ToolErrorResponse`) instead of crashing | `concierge_agent/models/schemas.py`, `concierge_agent/tools/*.py` |
| **2. Context & Memory** | Explicit System Instruction ("constitution") with persona, domain, safety, HITL | `concierge_agent/prompts.py` |
| | History Compaction (sliding window + token/turn budget + ADK `EventsCompactionConfig`) | `concierge_agent/memory/compaction.py`, `concierge_agent/agents/coordinator.py` |
| | SQLite persistent session state (`DatabaseSessionService` + local searchable SQLite store) | `concierge_agent/memory/store.py` |
| | Non-blocking Async Memory Operations (`asyncio.Queue` + background worker) | `concierge_agent/memory/async_tasks.py` |
| **3. Orchestration & Logic** | ADK Multi-Agent Pattern (Coordinator + `SequentialAgent` + `ParallelAgent` + Booking Agent) | `concierge_agent/agents/sub_agents.py`, `concierge_agent/agents/coordinator.py` |
| | Strategic Model Routing (`gemini-3.8-flash` for triage/search/summary vs `gemini-4-argon` for planning/booking) | `concierge_agent/config.py` (`ModelRouter`, `TaskComplexity`) |
| | ADK Plugin/Callbacks for input/output guardrails + anti-hallucination self-eval | `concierge_agent/callbacks/guardrails.py`, `concierge_agent/callbacks/plugin.py` |
| | Human-in-the-Loop (HITL) confirmation gate for high-risk bookings & cancellations | `concierge_agent/callbacks/hitl.py`, `concierge_agent/callbacks/plugin.py` |
| **4. Observability & Tracing** | Structured JSON logging (zero `print()` in package) with `trace_id`, `agent_name`, `tool_name` | `concierge_agent/observability/logger.py` |
| | Explicit logging of BOTH intended action (before) and actual outcome (after) | `concierge_agent/observability/logger.py`, `concierge_agent/callbacks/plugin.py` |
| | OpenTelemetry distributed tracing (`user_request` → `agent.*` → `tool.*` span tree) | `concierge_agent/observability/tracing.py`, `concierge_agent/callbacks/plugin.py` |
| | Automatic PII Redaction (email, phone, credit card, gov ID, passport, secrets) for logs & memory | `concierge_agent/observability/pii_redactor.py` |
| **5. Infrastructure & CI/CD** | Golden dataset regression eval suite (`eval/`) + offline `pytest` unit tests (`tests/`) | `eval/golden_dataset.json`, `eval/run_eval.py`, `tests/` |
| | Terraform GCP IaC (`terraform/`) + GitHub Actions CI (`.github/workflows/ci.yml`) | `terraform/*.tf`, `terraform/terraform.tfvars.example`, `.github/workflows/ci.yml` |
| | Zero hardcoded secrets: Google Secret Manager resolver (with local `.env` fallback) + `.env.example` | `concierge_agent/config.py`, `.env.example` |

---

## 5. Local Setup, Execution & Verification (uv · Python 3.12)

### Prerequisites
- [`uv`](https://docs.astral.sh/uv/) (recommended package & environment manager)
- Python **3.12** (`uv python install 3.12` handles this automatically)

### 1. Create Virtual Environment & Install Dependencies
```bash
uv sync --dev
```

*(Optional fallback without `uv`: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`)*

### 2. Configure Environment Variables (Optional for Live LLM Runs)
Copy `.env.example` to `.env` and set either Vertex AI settings or `GOOGLE_API_KEY`. Offline demo, unit tests, and the golden evaluation suite work with **zero API keys**.
```bash
cp .env.example .env
```

### 3. Run Locally
```bash
# Offline end-to-end synthetic demo (tools, SQLite persistence, async memory, OTel tracing)
uv run python main.py --demo-offline

# Live ADK multi-agent invocation (requires valid Gemini API key or Vertex AI ADC)
uv run python main.py --prompt "Plan a 3-night Tokyo trip from ICN on 2026-12-28 with vegetarian dining."

# Or launch with ADK CLI / Web UI directly from the repository root
uv run adk run concierge_agent
uv run adk web
```

### 4. Run Unit Tests & Golden Regression Evaluation
```bash
# Offline unit & integration test suite
uv run pytest -v

# Golden dataset regression evaluation suite (strict CI gate)
uv run python eval/run_eval.py --strict
```

### 5. Terraform Infrastructure Validation
```bash
cd terraform
cp terraform.tfvars.example terraform.tfvars   # Fill in your own GCP project ID locally (gitignored)
terraform fmt -check -recursive
terraform init -backend=false
terraform validate
```

---

## Project Structure

```text
.
├── .env.example
├── .github/workflows/ci.yml
├── .gitignore
├── AGENTS.md
├── README.md
├── main.py
├── pyproject.toml
├── requirements.txt
├── concierge_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── config.py
│   ├── prompts.py
│   ├── agents/
│   │   ├── coordinator.py
│   │   └── sub_agents.py
│   ├── callbacks/
│   │   ├── guardrails.py
│   │   ├── hitl.py
│   │   └── plugin.py
│   ├── memory/
│   │   ├── async_tasks.py
│   │   ├── compaction.py
│   │   └── store.py
│   ├── models/
│   │   └── schemas.py
│   ├── observability/
│   │   ├── logger.py
│   │   ├── pii_redactor.py
│   │   └── tracing.py
│   └── tools/
│       ├── booking_tools.py
│       ├── synthetic_data.py
│       └── travel_tools.py
├── eval/
│   ├── golden_dataset.json
│   └── run_eval.py
├── terraform/
│   ├── main.tf
│   ├── outputs.tf
│   ├── terraform.tfvars.example
│   └── variables.tf
└── tests/
    ├── conftest.py
    ├── test_config_and_eval.py
    ├── test_context_and_memory.py
    ├── test_observability_and_pii.py
    ├── test_orchestration_and_hitl.py
    └── test_tools_and_schemas.py
```
