"""Language understanding: what a predictor sees, what it emits, and the event-sourced dialogue state."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import Field, model_validator

from rebooklab.contracts.base import Contract, Minute, Pence, parse_hhmm


class Slot(StrEnum):
    ORIGIN = "origin"  # airport id
    DESTINATION = "destination"  # airport id
    PARTY_SIZE = "party_size"  # int >= 1
    EARLIEST_DEPARTURE = "earliest_departure"  # "HH:MM" with comparison
    ARRIVAL_DEADLINE = "arrival_deadline"  # "HH:MM" with comparison
    MAX_EXTRA_MINOR = "max_extra_minor"  # pence with basis
    NONSTOP = "nonstop"  # True, with modality hard or soft
    MAX_STOPS = "max_stops"  # 0 or 1, always hard


TIME_SLOTS = frozenset({Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE})


class SlotOp(StrEnum):
    SET = "set"
    KEEP = "keep"  # never listed in ChangeSet.changes: absence means keep
    CLEAR = "clear"
    AMBIGUOUS = "ambiguous"


class Comparison(StrEnum):
    INCLUSIVE = "inclusive"  # by 18:00, from 09:00
    EXCLUSIVE = "exclusive"  # before 18:00, after 09:00


class Basis(StrEnum):
    PARTY = "party"
    PERSON = "person"


class Modality(StrEnum):
    HARD = "hard"
    SOFT = "soft"


class Intent(StrEnum):
    REQUEST = "request"  # first statement of needs
    REVISE = "revise"  # changes a goal: "actually we can go later"
    CORRECT = "correct"  # repairs a misunderstanding: "no, I said Bracken"
    CONFIRM = "confirm"
    REJECT = "reject"  # declines the offer without withdrawing
    QUESTION = "question"  # "can I take D?" is a question, not a confirmation
    WITHDRAW = "withdraw"  # stop altogether, keep things as they are
    HANDOFF = "handoff"  # asks for a person
    AMBIGUOUS = "ambiguous"  # cannot be acted on: "maybe", "hmm ok but"
    OTHER = "other"  # small talk, irrelevant


class Decision(StrEnum):
    """Stance on the active offer. Only APPROVE can ever lead to a write."""

    NONE = "none"
    APPROVE = "approve"
    REJECT = "reject"
    CONDITIONAL = "conditional"  # "yes, if it costs less"
    AMBIGUOUS = "ambiguous"


class Evidence(Contract):
    """Character offsets into the current utterance: utterance[start:end] == text."""

    start: int = Field(ge=0)
    end: int
    text: str

    @model_validator(mode="after")
    def _length_matches(self) -> Evidence:
        if self.end - self.start != len(self.text) or not self.text:
            raise ValueError("evidence offsets do not match its text")
        return self


class SlotChange(Contract):
    slot: Slot
    operation: SlotOp
    value: str | int | bool | None = None
    comparison: Comparison | None = None
    basis: Basis | None = None  # None on an amount means the passenger did not say: treat as ambiguous when party > 1
    modality: Modality | None = None
    evidence: Evidence | None = None

    @model_validator(mode="after")
    def _well_typed(self) -> SlotChange:
        if self.operation is SlotOp.KEEP:
            raise ValueError("keep is expressed by omitting the slot")
        if self.operation is not SlotOp.SET:
            return self
        value, slot = self.value, self.slot
        is_int = isinstance(value, int) and not isinstance(value, bool)
        if slot in TIME_SLOTS:
            if not isinstance(value, str) or self.comparison is None:
                raise ValueError(f"{slot} needs an HH:MM value and a comparison")
            parse_hhmm(value)
        elif slot is Slot.NONSTOP:
            if value is not True or self.modality is None:
                raise ValueError("nonstop is set to true with a modality, or cleared")
        elif slot in (Slot.ORIGIN, Slot.DESTINATION):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{slot} needs an airport id")
        elif not is_int or (slot is Slot.PARTY_SIZE and value < 1) or value < 0:  # type: ignore[operator]
            raise ValueError(f"{slot} needs a valid integer")
        elif slot is Slot.MAX_STOPS and value not in (0, 1):
            raise ValueError("max_stops is 0 or 1")
        return self


class UnresolvedReason(StrEnum):
    MISSING_CANDIDATE = "missing_candidate"  # slot predicted as set but no usable value found
    AMBIGUOUS_VALUE = "ambiguous_value"
    AMBIGUOUS_BASIS = "ambiguous_basis"
    CONTRADICTION = "contradiction"
    PARTY_MISMATCH = "party_mismatch"  # stated party differs from the booking's passengers


class Unresolved(Contract):
    slot: Slot | None  # None when the whole turn is unclear
    reason: UnresolvedReason


class ChangeSet(Contract):
    """The validated prediction for one turn."""

    intent: Intent
    changes: tuple[SlotChange, ...] = ()
    decision: Decision = Decision.NONE
    option_ref: str | None = None  # option letter the passenger named, e.g. "D"; None means the active offer or nothing
    unresolved: tuple[Unresolved, ...] = ()

    @model_validator(mode="after")
    def _one_change_per_slot(self) -> ChangeSet:
        slots = [c.slot for c in self.changes]
        if len(slots) != len(set(slots)):
            raise ValueError("a slot may change once per turn")
        return self

    def change(self, slot: Slot) -> SlotChange | None:
        return next((c for c in self.changes if c.slot is slot), None)


# --- Shared candidates: identical for every predictor -----------------------------------------------------------


class CandidateKind(StrEnum):
    TIME = "time"
    AMOUNT = "amount"
    LOCATION = "location"
    COUNT = "count"  # people or stops
    OPTION = "option"  # "D", "option D"


class Candidate(Contract):
    kind: CandidateKind
    evidence: Evidence
    value: str | int  # "HH:MM", pence, airport id, count, option letter


class Role(StrEnum):
    """What a candidate is for. NONE covers irrelevant numbers and values being negated or replaced."""

    NONE = "none"
    ORIGIN = "origin"
    DESTINATION = "destination"
    PARTY_SIZE = "party_size"
    EARLIEST_DEPARTURE = "earliest_departure"
    ARRIVAL_DEADLINE = "arrival_deadline"
    MAX_EXTRA_MINOR = "max_extra_minor"
    MAX_STOPS = "max_stops"
    OPTION_REF = "option_ref"


ROLES_BY_KIND: dict[CandidateKind, frozenset[Role]] = {
    CandidateKind.TIME: frozenset({Role.NONE, Role.EARLIEST_DEPARTURE, Role.ARRIVAL_DEADLINE}),
    CandidateKind.AMOUNT: frozenset({Role.NONE, Role.MAX_EXTRA_MINOR}),
    CandidateKind.LOCATION: frozenset({Role.NONE, Role.ORIGIN, Role.DESTINATION}),
    CandidateKind.COUNT: frozenset({Role.NONE, Role.PARTY_SIZE, Role.MAX_STOPS}),
    CandidateKind.OPTION: frozenset({Role.NONE, Role.OPTION_REF}),
}


class CandidateHeads(Contract):
    """Probabilities for one candidate. Keys missing from a dict have probability 0."""

    role: dict[Role, float]
    comparison: dict[Comparison, float] = {}  # times only
    basis: dict[Basis, float] = {}  # amounts only; "not stated" is the remaining mass


class HeadOutputs(Contract):
    """What every predictor produces before the one shared decoder turns it into a ChangeSet."""

    intent: dict[Intent, float]
    decision: dict[Decision, float]
    slot_ops: dict[Slot, dict[SlotOp, float]]
    nonstop_modality: dict[Modality, float]
    candidates: tuple[CandidateHeads, ...]  # parallel to the candidate list


# --- Dialogue state ---------------------------------------------------------------------------------------------


class SlotValue(Contract):
    value: str | int | bool
    comparison: Comparison | None = None
    basis: Basis | None = None
    modality: Modality | None = None
    turn_index: int = -1  # -1 means it came from the booking


class DialogueState(Contract):
    """Fold of all applied change sets. `revision` increases by one whenever any slot value actually changes."""

    slots: dict[Slot, SlotValue] = {}
    revision: int = 0
    unresolved: tuple[Unresolved, ...] = ()
    withdrawn: bool = False


class SlotDiff(Contract):
    slot: Slot
    before: SlotValue | None
    after: SlotValue | None

    @property
    def changed(self) -> bool:
        ignore = {"turn_index"}
        before = self.before.model_dump(exclude=ignore) if self.before else None
        after = self.after.model_dump(exclude=ignore) if self.after else None
        return before != after


# --- Predictor interface ----------------------------------------------------------------------------------------


class Speaker(StrEnum):
    PASSENGER = "passenger"
    AGENT = "agent"


class HistoryTurn(Contract):
    speaker: Speaker
    text: str


class BookingFacts(Contract):
    origin: str
    destination: str
    party_size: int


class QuoteSummary(Contract):
    label: str  # option letter
    total_extra_minor: Pence
    party_size: int
    departs: Minute
    arrives: Minute
    stops: int


class AirportName(Contract):
    id: str
    name: str


class TurnInput(Contract):
    """Everything a predictor may see. Only observable facts: no goal, tag, split, shock or label."""

    utterance: str = Field(min_length=1, max_length=500)
    history: tuple[HistoryTurn, ...] = ()  # most recent last, at most HISTORY_TURNS
    last_question: Slot | None = None  # slot the agent just asked about
    booking: BookingFacts
    active_quote: QuoteSummary | None = None
    state: DialogueState = DialogueState()
    airports: tuple[AirportName, ...]


HISTORY_TURNS = 6


class Prediction(Contract):
    changeset: ChangeSet
    candidates: tuple[Candidate, ...]
    heads: HeadOutputs
    confidence: float = Field(ge=0, le=1)  # that the whole change set is right; calibrated if `calibrated`
    calibrated: bool = False
    truncated: bool = False  # context did not fit the model


class Predictor(Protocol):
    @property
    def model_id(self) -> str: ...

    def predict(self, turn: TurnInput) -> Prediction: ...
