"""What the agent did in a turn, as a redacted, inspectable trace. Contains no gold labels and no future shocks."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from rebooklab.contracts.base import Contract, Minute, Pence
from rebooklab.contracts.dialogue import DialogueState, Prediction, Slot, SlotDiff
from rebooklab.contracts.planning import Itinerary, Rejection, RejectionCode
from rebooklab.contracts.world import ErrorCode, Quote, Replacement, ToolName

MAX_PASSENGER_TURNS = 12
MAX_TOOL_CALLS = 24


class ActionType(StrEnum):
    CLARIFY = "clarify"  # ask about one slot (or consent when slot is None)
    PROPOSE = "propose"  # quote issued, consent requested
    BOOKED = "booked"  # commit verified by an operation record
    INFEASIBLE = "infeasible"  # nothing fits: explain binding constraints, ask for a specific choice
    ANSWER = "answer"  # replied to a question, state and quote unchanged
    CLOSED = "closed"  # passenger withdrew
    HANDOFF = "handoff"
    UNRESOLVED = "unresolved"  # budget exhausted or an unknown write could not be settled


TERMINAL_ACTIONS = frozenset({ActionType.BOOKED, ActionType.CLOSED, ActionType.HANDOFF, ActionType.UNRESOLVED})


class GuardCode(StrEnum):
    """A rule overrode or blocked the model. Every one is counted in evaluation."""

    INVALID_REFERENCE = "invalid_reference"  # unknown airport or option
    PARTY_MISMATCH = "party_mismatch"
    CONTRADICTION = "contradiction"
    NO_ACTIVE_QUOTE = "no_active_quote"  # approval with nothing on offer
    STALE_REFERENCE = "stale_reference"  # approval names an option other than the active offer
    CHANGE_WITH_APPROVAL = "change_with_approval"  # constraints changed in the same turn as approval
    CONDITIONAL_APPROVAL = "conditional_approval"
    LOW_CONFIDENCE = "low_confidence"  # uncertainty threshold turned an action into a clarification


class Intervention(Contract):
    code: GuardCode
    slot: Slot | None = None
    detail: str = ""


class ToolEvent(Contract):
    seq: int
    tool: ToolName
    result_id: str | None  # None when the call timed out
    at: Minute
    summary: dict[str, str | int | bool | None] = {}
    error: ErrorCode | None = None


class OptionView(Contract):
    """An option as shown to the passenger. Letters are stable for the whole session, assigned in route id order."""

    label: str
    itinerary: Itinerary
    feasible: bool
    rank: int | None = None  # 1 is best
    rejections: tuple[Rejection, ...] = ()


class FailedAttempt(Contract):
    operation_key: str
    label: str
    quote_id: str
    error: ErrorCode


class AgentTurn(Contract):
    turn_index: int
    utterance: str  # empty for an explicit button confirmation
    source: str = Field(pattern="^(text|button)$")
    prediction: Prediction | None  # raw, before any guard; None for a button confirmation
    interventions: tuple[Intervention, ...] = ()
    state: DialogueState  # after guards
    diff: tuple[SlotDiff, ...]  # one per slot known before or after, unchanged ones included
    action: ActionType
    asked_slot: Slot | None = None
    reason_codes: tuple[str, ...] = ()
    options: tuple[OptionView, ...] = ()
    binding: tuple[RejectionCode, ...] = ()
    quote: Quote | None = None  # the active quote after this turn
    quote_label: str | None = None
    withdrawn_labels: tuple[str, ...] = ()  # offers invalidated this turn
    failed_attempts: tuple[FailedAttempt, ...] = ()  # commits that failed this turn
    replacement: Replacement | None = None
    unused_budget_minor: Pence | None = None
    tool_events: tuple[ToolEvent, ...] = ()
    reply: str
    predictor_ms: float = 0.0
    total_ms: float = 0.0
