"""Public HTTP contract of the serving API. The web client's types are generated from its OpenAPI schema."""

from __future__ import annotations

from pydantic import Field

from rebooklab.contracts.agent import AgentTurn, OptionView
from rebooklab.contracts.base import Contract, Minute
from rebooklab.contracts.dialogue import DialogueState
from rebooklab.contracts.world import Airport, Booking, Checkpoint, Leg, Quote, ShockKind

REQUEST_ID = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class ScenarioInfo(Contract):
    name: str
    title: str
    summary: str
    opening_suggestion: str  # a sentence a visitor may send first


class ModelInfo(Contract):
    model_id: str
    kind: str  # rules, linear, neural or pretrained
    profile: str | None = None  # smoke or full; None for rules
    checksum: str | None = None
    parameters: int | None = None
    size_bytes: int | None = None
    calibrated: bool = False
    promoted: bool = False


class SessionCreate(Contract):
    scenario: str = Field(pattern=r"^[a-z0-9-]{1,64}$")
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    model: str = Field(default="default", pattern=r"^[A-Za-z0-9._-]{1,96}$")


class TurnRequest(Contract):
    request_id: str = REQUEST_ID  # a repeat returns the stored turn instead of running it again
    utterance: str = Field(min_length=1, max_length=500)


class ConfirmRequest(Contract):
    quote_id: str = Field(max_length=32)
    session_revision: int = Field(ge=0)
    idempotency_key: str = REQUEST_ID


class ShockRequest(Contract):
    request_id: str = REQUEST_ID
    kind: ShockKind
    checkpoint: Checkpoint = Checkpoint.BEFORE_COMMIT
    leg_id: str | None = Field(default=None, max_length=32)
    seats: int = Field(default=1, ge=1, le=9)
    delta_minor: int = Field(default=0, ge=-50_000, le=50_000)


class SessionView(Contract):
    session_id: str
    scenario: str
    model: ModelInfo
    now: Minute
    booking: Booking
    original_leg: Leg | None
    airports: tuple[Airport, ...]
    state: DialogueState  # state.revision is the session revision required by /confirm
    options: tuple[OptionView, ...]
    quote: Quote | None
    quote_label: str | None
    turns: tuple[AgentTurn, ...]
    finished: bool
    expires_in_seconds: int


class SessionEvent(Contract):
    cursor: int  # strictly increasing within a session
    type: str  # session_created, turn, confirm, shock_scheduled or session_reset
    turn_index: int | None = None
    summary: dict[str, str | int | bool | None] = {}


class EventPage(Contract):
    events: tuple[SessionEvent, ...]
    next_cursor: int


class ApiError(Contract):
    """Body of every non-2xx response."""

    code: str  # stable snake_case
    message: str
    retryable: bool = False


class Readiness(Contract):
    ready: bool
    checks: dict[str, bool]  # models, simulator, database, migrations
