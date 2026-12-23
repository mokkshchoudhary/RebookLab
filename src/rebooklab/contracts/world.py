"""The simulator boundary: entities, typed tool requests/results, shocks and the World protocol.

Rules every World implementation follows (in-process and PostgreSQL must agree exactly):

* IDs are deterministic per world: quotes Q-0001, Q-0002...; replacements R-0001...; tool results T-0001...
* Seat availability of an itinerary is the minimum over its legs. A leg's ``version`` increases by one on every
  change to its seats, fare or status. A booking's ``version`` increases when it gets a replacement.
* Quotes do not reserve seats. Issuing a quote supersedes every other active quote for that booking.
* ``commit_rebooking`` checks, in this exact order, and reports the first failure:
    1. idempotency key already recorded: same fingerprint returns the recorded result (success or failure, even after
       quote expiry); different contents give IDEMPOTENCY_CONFLICT (never recorded, the original stays)
    2. booking exists (NOT_FOUND), has no replacement (ALREADY_REBOOKED)
    3. quote exists for this booking (NOT_FOUND), is active (QUOTE_SUPERSEDED), now < expires_at (QUOTE_EXPIRED)
    4. booking version matches the quote (BOOKING_CHANGED)
    5. approval names this quote, amount and party size (APPROVAL_MISMATCH)
    6. request.constraint_revision == approval.constraint_revision == quote.constraint_revision (CONSTRAINTS_CHANGED)
    7. per leg in travel order: active (LEG_CANCELLED), departs after now (DEPARTED); then the fare sum equals the quote
       (PRICE_CHANGED); then every leg has seats for the party (INSUFFICIENT_SEATS); then leg versions match the quote
       (INVENTORY_CHANGED)
  Success creates one replacement, decrements every leg, bumps versions and consumes the quote, all atomically.
  Failures from step 2 on are recorded as a failed operation under the key and change nothing else.
* Shocks fire once, at the given occurrence of their checkpoint. TOOL_TIMEOUT means the call did not execute.
  RESPONSE_LOST means the commit DID execute but the caller sees TIMEOUT; get_operation then reveals the truth.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Generic, Protocol, TypeVar

from pydantic import Field, model_validator

from rebooklab.contracts.base import Contract, Minute, Pence

QUOTE_LIFETIME_MINUTES = 10
MIN_TRANSFER_MINUTES = 30
MAX_TRANSFER_MINUTES = 180


class LegStatus(StrEnum):
    ACTIVE = "active"
    CANCELLED = "cancelled"


class Airport(Contract):
    id: str
    name: str


class Leg(Contract):
    id: str
    origin: str  # airport id
    destination: str
    departs: Minute
    arrives: Minute
    fare_extra_minor: Pence  # per passenger
    seats: int = Field(ge=0)
    status: LegStatus = LegStatus.ACTIVE
    version: int = 1

    @model_validator(mode="after")
    def _forward_in_time(self) -> Leg:
        if self.arrives <= self.departs or self.origin == self.destination:
            raise ValueError("a leg must move forward in time between two airports")
        return self


class Booking(Contract):
    id: str
    passengers: tuple[str, ...] = Field(min_length=1)  # fictional display names
    origin: str
    destination: str
    original_leg_id: str
    version: int = 1
    replacement_id: str | None = None


class Replacement(Contract):
    id: str
    booking_id: str
    leg_ids: tuple[str, ...] = Field(min_length=1, max_length=2)
    passengers: tuple[str, ...]
    total_extra_minor: Pence
    quote_id: str
    operation_key: str
    created_at: Minute


class QuoteStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    CONSUMED = "consumed"


class Quote(Contract):
    id: str
    booking_id: str
    booking_version: int
    party_size: int = Field(ge=1)
    leg_ids: tuple[str, ...] = Field(min_length=1, max_length=2)
    leg_versions: tuple[int, ...]
    total_extra_minor: Pence
    constraint_revision: int
    issued_at: Minute
    expires_at: int  # may equal or exceed the end of the day
    status: QuoteStatus = QuoteStatus.ACTIVE


class ApprovalSource(StrEnum):
    TEXT = "text"
    BUTTON = "button"


class Approval(Contract):
    """What the passenger agreed to. Scoped to exactly one quote."""

    quote_id: str
    total_extra_minor: Pence
    party_size: int
    constraint_revision: int
    source: ApprovalSource
    turn_index: int


class SearchRequest(Contract):
    origin: str
    destination: str


class QuoteRequest(Contract):
    booking_id: str
    leg_ids: tuple[str, ...] = Field(min_length=1, max_length=2)
    constraint_revision: int


class CommitRequest(Contract):
    idempotency_key: str = Field(min_length=1, max_length=128)
    booking_id: str
    quote_id: str
    constraint_revision: int  # the session's current revision
    approval: Approval


class ErrorCode(StrEnum):
    NOT_FOUND = "not_found"
    FORBIDDEN = "forbidden"
    INVALID_ITINERARY = "invalid_itinerary"
    ALREADY_REBOOKED = "already_rebooked"
    QUOTE_SUPERSEDED = "quote_superseded"
    QUOTE_EXPIRED = "quote_expired"
    BOOKING_CHANGED = "booking_changed"
    APPROVAL_MISMATCH = "approval_mismatch"
    CONSTRAINTS_CHANGED = "constraints_changed"
    LEG_CANCELLED = "leg_cancelled"
    DEPARTED = "departed"
    PRICE_CHANGED = "price_changed"
    INSUFFICIENT_SEATS = "insufficient_seats"
    INVENTORY_CHANGED = "inventory_changed"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    TIMEOUT = "timeout"


class ToolError(Contract):
    code: ErrorCode
    message: str
    leg_id: str | None = None


class ToolName(StrEnum):
    GET_BOOKING = "get_booking"
    SEARCH_SERVICES = "search_services"
    ISSUE_QUOTE = "issue_quote"
    COMMIT_REBOOKING = "commit_rebooking"
    GET_OPERATION = "get_operation"


class SearchData(Contract):
    """Every leg, active or cancelled, on a direct or two-leg path between the endpoints, sorted by leg id.

    Transfer times are not pre-filtered: the planner rejects bad connections with a reason.
    """

    legs: tuple[Leg, ...]
    inventory_version: int  # increases whenever any leg in the world changes


class OperationStatus(StrEnum):
    COMMITTED = "committed"
    FAILED = "failed"


class Operation(Contract):
    key: str
    fingerprint: str  # sha256 of the canonical JSON of the CommitRequest without the key
    booking_id: str
    quote_id: str
    status: OperationStatus
    replacement: Replacement | None = None
    error: ToolError | None = None
    recorded_at: Minute


T = TypeVar("T")


class ToolResult(Contract, Generic[T]):
    """Exactly one of data and error is set, except a failed commit, which may carry both (the failed Operation)."""

    result_id: str
    tool: ToolName
    effective_time: Minute
    world_version: int  # increases on every state change in the world
    data: T | None = None
    error: ToolError | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class Checkpoint(StrEnum):
    BEFORE_SEARCH = "before_search"
    BEFORE_QUOTE = "before_quote"
    BEFORE_COMMIT = "before_commit"


class ShockKind(StrEnum):
    LOST_SEATS = "lost_seats"  # another simulated customer takes `seats` seats on leg_id (never below zero)
    CANCELLED_LEG = "cancelled_leg"
    EXPIRED_QUOTE = "expired_quote"  # clock jumps to the active quote's expiry
    PRICE_CHANGE = "price_change"  # leg fare changes by delta_minor, never below zero
    TOOL_TIMEOUT = "tool_timeout"
    RESPONSE_LOST = "response_lost"  # only at BEFORE_COMMIT


class Shock(Contract):
    id: str
    kind: ShockKind
    checkpoint: Checkpoint
    occurrence: int = Field(default=1, ge=1)
    leg_id: str | None = None
    seats: int = Field(default=1, ge=1)
    delta_minor: int = 0

    @model_validator(mode="after")
    def _has_target(self) -> Shock:
        needs_leg = {ShockKind.LOST_SEATS, ShockKind.CANCELLED_LEG, ShockKind.PRICE_CHANGE}
        if (self.kind in needs_leg) != (self.leg_id is not None):
            raise ValueError(f"leg_id is required for exactly {sorted(needs_leg)}")
        if self.kind is ShockKind.RESPONSE_LOST and self.checkpoint is not Checkpoint.BEFORE_COMMIT:
            raise ValueError("response_lost only applies to a commit")
        return self


class ActionRecord(Contract):
    """Append-only log entry. Seat changes made by shocks and commits are recorded so inventory can be audited."""

    seq: int
    at: Minute
    kind: str  # a ToolName value, "shock" or "clock"
    detail: dict[str, str | int | bool | None] = {}
    seat_delta: dict[str, int] = {}
    error: ErrorCode | None = None


class WorldSeed(Contract):
    """Everything needed to create a world. Contains shocks, so it must never reach a predictor or the agent."""

    seed_id: str
    start: Minute
    airports: tuple[Airport, ...]
    legs: tuple[Leg, ...]
    bookings: tuple[Booking, ...]
    shocks: tuple[Shock, ...] = ()


class WorldSnapshot(Contract):
    """Full privileged state for the independent evaluator and parity tests. Collections are sorted by id/seq."""

    now: Minute
    world_version: int
    airports: tuple[Airport, ...]
    legs: tuple[Leg, ...]
    bookings: tuple[Booking, ...]
    quotes: tuple[Quote, ...]
    replacements: tuple[Replacement, ...]
    operations: tuple[Operation, ...]
    actions: tuple[ActionRecord, ...]


class World(Protocol):
    """One isolated simulated world. Methods return errors as data; they never raise for domain failures."""

    @property
    def world_id(self) -> str: ...

    def airports(self) -> tuple[Airport, ...]: ...
    def now(self) -> int: ...
    def get_booking(self, booking_id: str) -> ToolResult[Booking]: ...
    def search_services(self, request: SearchRequest) -> ToolResult[SearchData]: ...
    def issue_quote(self, request: QuoteRequest) -> ToolResult[Quote]: ...
    def commit_rebooking(self, request: CommitRequest) -> ToolResult[Operation]: ...
    def get_operation(self, key: str) -> ToolResult[Operation]: ...

    # Simulation controls. Never exposed as agent tools.
    def advance_clock(self, minutes: int) -> None: ...
    def add_shock(self, shock: Shock) -> None: ...
    def snapshot(self) -> WorldSnapshot: ...


class WorldStore(Protocol):
    def create(self, seed: WorldSeed) -> World: ...
    def open(self, world_id: str) -> World: ...  # KeyError when absent
    def delete(self, world_id: str) -> None: ...
