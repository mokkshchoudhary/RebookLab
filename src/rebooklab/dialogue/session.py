"""Serializable state required to resume one agent conversation."""

from __future__ import annotations

from rebooklab.contracts.agent import ActionType
from rebooklab.contracts.base import Contract
from rebooklab.contracts.dialogue import DialogueState, HistoryTurn, Slot
from rebooklab.contracts.planning import Itinerary
from rebooklab.contracts.world import Booking, CommitRequest, Quote, Replacement


class AgentSession(Contract):
    booking: Booking
    state: DialogueState
    history: tuple[HistoryTurn, ...] = ()
    turn_index: int = 0
    tool_call_count: int = 0
    option_letters: dict[str, str] = {}
    active_quote: Quote | None = None
    quote_label: str | None = None
    quote_itinerary: Itinerary | None = None
    rejected_routes: tuple[str, ...] = ()
    last_question: Slot | None = None
    clarification_counts: dict[Slot, int] = {}
    consent_clarifications: int = 0
    terminal: ActionType | None = None
    clarifications_total: int = 0
    last_operation_key: str | None = None
    last_commit_request: CommitRequest | None = None
    last_replacement: Replacement | None = None
