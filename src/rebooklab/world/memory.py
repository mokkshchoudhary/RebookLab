"""Deterministic in-process simulator with atomic per-world operations."""

from __future__ import annotations

from threading import RLock
from typing import TypeVar

from rebooklab.contracts.base import DAY_MINUTES
from rebooklab.contracts.world import (
    ActionRecord,
    Airport,
    Booking,
    Checkpoint,
    CommitRequest,
    ErrorCode,
    LegStatus,
    Operation,
    OperationStatus,
    Quote,
    QuoteRequest,
    QuoteStatus,
    Replacement,
    SearchData,
    SearchRequest,
    Shock,
    ShockKind,
    ToolError,
    ToolName,
    ToolResult,
    World,
    WorldSeed,
    WorldSnapshot,
)
from rebooklab.world.canonical import commit_fingerprint
from rebooklab.world.rules import itinerary_error, make_quote, make_replacement, relevant_legs, validate_commit

T = TypeVar("T")


class MemoryWorld:
    def __init__(self, seed: WorldSeed, world_id: str | None = None) -> None:
        self._id = world_id or seed.seed_id
        self._lock = RLock()
        self._now = seed.start
        self._world_version = 1
        self._inventory_version = 1
        self._airports = {item.id: item for item in seed.airports}
        self._legs = {item.id: item for item in seed.legs}
        self._bookings = {item.id: item for item in seed.bookings}
        self._quotes: dict[str, Quote] = {}
        self._replacements: dict[str, Replacement] = {}
        self._operations: dict[str, Operation] = {}
        self._actions: list[ActionRecord] = []
        self._shocks = sorted(seed.shocks, key=lambda item: item.id)
        self._shock_fired: set[str] = set()
        self._checkpoint_counts = {checkpoint: 0 for checkpoint in Checkpoint}
        self._result_seq = 0
        self._quote_seq = 0
        self._replacement_seq = 0

    @property
    def world_id(self) -> str:
        return self._id

    def airports(self) -> tuple[Airport, ...]:
        with self._lock:
            return tuple(sorted(self._airports.values(), key=lambda item: item.id))

    def now(self) -> int:
        with self._lock:
            return self._now

    def _log(
        self,
        kind: str,
        detail: dict[str, str | int | bool | None] | None = None,
        seat_delta: dict[str, int] | None = None,
        error: ErrorCode | None = None,
    ) -> None:
        self._actions.append(
            ActionRecord(
                seq=len(self._actions) + 1,
                at=self._now,
                kind=kind,
                detail=detail or {},
                seat_delta=seat_delta or {},
                error=error,
            )
        )

    def _result(self, tool: ToolName, data: T | None = None, error: ToolError | None = None) -> ToolResult[T]:
        self._result_seq += 1
        return ToolResult[T](
            result_id=f"T-{self._result_seq:04d}",
            tool=tool,
            effective_time=self._now,
            world_version=self._world_version,
            data=data,
            error=error,
        )

    def _checkpoint(self, checkpoint: Checkpoint) -> bool:
        self._checkpoint_counts[checkpoint] += 1
        occurrence = self._checkpoint_counts[checkpoint]
        timed_out = False
        for shock in self._shocks:
            if shock.id in self._shock_fired or shock.checkpoint is not checkpoint or shock.occurrence != occurrence:
                continue
            if shock.kind is ShockKind.RESPONSE_LOST:
                continue
            self._shock_fired.add(shock.id)
            delta: dict[str, int] = {}
            applied_price_delta = 0
            if shock.kind is ShockKind.LOST_SEATS and shock.leg_id in self._legs:
                leg = self._legs[shock.leg_id]
                amount = min(leg.seats, shock.seats)
                self._legs[leg.id] = leg.model_copy(update={"seats": leg.seats - amount, "version": leg.version + 1})
                delta[leg.id] = -amount
                self._inventory_version += 1
            elif shock.kind is ShockKind.CANCELLED_LEG and shock.leg_id in self._legs:
                leg = self._legs[shock.leg_id]
                self._legs[leg.id] = leg.model_copy(update={"status": LegStatus.CANCELLED, "version": leg.version + 1})
                self._inventory_version += 1
            elif shock.kind is ShockKind.PRICE_CHANGE and shock.leg_id in self._legs:
                leg = self._legs[shock.leg_id]
                fare = max(0, leg.fare_extra_minor + shock.delta_minor)
                applied_price_delta = fare - leg.fare_extra_minor
                self._legs[leg.id] = leg.model_copy(update={"fare_extra_minor": fare, "version": leg.version + 1})
                self._inventory_version += 1
            elif shock.kind is ShockKind.EXPIRED_QUOTE:
                active = [q for q in self._quotes.values() if q.status is QuoteStatus.ACTIVE]
                if active:
                    self._now = min(DAY_MINUTES - 1, max(self._now, min(q.expires_at for q in active)))
            elif shock.kind is ShockKind.TOOL_TIMEOUT:
                timed_out = True
            self._world_version += 1
            shock_detail: dict[str, str | int | bool | None] = {"shock_id": shock.id, "kind": shock.kind.value}
            if shock.leg_id is not None:
                shock_detail["leg_id"] = shock.leg_id
            if shock.kind is ShockKind.PRICE_CHANGE:
                shock_detail["delta_minor"] = applied_price_delta
            self._log(
                "shock",
                shock_detail,
                delta,
                ErrorCode.TIMEOUT if timed_out else None,
            )
        return timed_out

    def get_booking(self, booking_id: str) -> ToolResult[Booking]:
        with self._lock:
            booking = self._bookings.get(booking_id)
            error = ToolError(code=ErrorCode.NOT_FOUND, message="Booking not found.") if booking is None else None
            self._log(ToolName.GET_BOOKING.value, {"booking_id": booking_id}, error=error.code if error else None)
            return self._result(ToolName.GET_BOOKING, booking, error)

    def search_services(self, request: SearchRequest) -> ToolResult[SearchData]:
        with self._lock:
            timeout = self._checkpoint(Checkpoint.BEFORE_SEARCH)
            if timeout:
                error = ToolError(code=ErrorCode.TIMEOUT, message="Search timed out before execution.")
                self._log(
                    ToolName.SEARCH_SERVICES.value,
                    {"origin": request.origin, "destination": request.destination},
                    error=error.code,
                )
                return self._result(ToolName.SEARCH_SERVICES, error=error)
            legs = relevant_legs(tuple(self._legs.values()), request.origin, request.destination)
            data = SearchData(legs=legs, inventory_version=self._inventory_version)
            self._log(ToolName.SEARCH_SERVICES.value, {"origin": request.origin, "destination": request.destination})
            return self._result(ToolName.SEARCH_SERVICES, data)

    def issue_quote(self, request: QuoteRequest) -> ToolResult[Quote]:
        with self._lock:
            timeout = self._checkpoint(Checkpoint.BEFORE_QUOTE)
            booking = self._bookings.get(request.booking_id)
            error: ToolError | None = None
            quote: Quote | None = None
            if timeout:
                error = ToolError(code=ErrorCode.TIMEOUT, message="Quote call timed out before execution.")
            elif booking is None:
                error = ToolError(code=ErrorCode.NOT_FOUND, message="Booking not found.")
            elif booking.replacement_id is not None:
                error = ToolError(code=ErrorCode.ALREADY_REBOOKED, message="Booking already has a replacement.")
            else:
                legs = tuple(self._legs[leg_id] for leg_id in request.leg_ids if leg_id in self._legs)
                if len(legs) != len(request.leg_ids):
                    error = ToolError(code=ErrorCode.INVALID_ITINERARY, message="A requested leg does not exist.")
                else:
                    error = itinerary_error(legs, len(booking.passengers), self._now)
                    if error is None:
                        for current in self._quotes.values():
                            if current.booking_id == booking.id and current.status is QuoteStatus.ACTIVE:
                                self._quotes[current.id] = current.model_copy(update={"status": QuoteStatus.SUPERSEDED})
                        self._quote_seq += 1
                        quote = make_quote(
                            f"Q-{self._quote_seq:04d}", booking, legs, request.constraint_revision, self._now
                        )
                        self._quotes[quote.id] = quote
            detail: dict[str, str | int | bool | None] = {
                "booking_id": request.booking_id,
                "legs": "+".join(request.leg_ids),
            }
            if quote is not None:
                detail["quote_id"] = quote.id
            self._log(ToolName.ISSUE_QUOTE.value, detail, error=error.code if error else None)
            return self._result(ToolName.ISSUE_QUOTE, quote, error)

    def commit_rebooking(self, request: CommitRequest) -> ToolResult[Operation]:
        with self._lock:
            error: ToolError | None = None
            timeout = self._checkpoint(Checkpoint.BEFORE_COMMIT)
            if timeout:
                timeout_error = ToolError(code=ErrorCode.TIMEOUT, message="Commit timed out before execution.")
                self._log(
                    ToolName.COMMIT_REBOOKING.value,
                    {
                        "key": request.idempotency_key,
                        "booking_id": request.booking_id,
                        "quote_id": request.quote_id,
                        "replay": False,
                    },
                    error=timeout_error.code,
                )
                return self._result(ToolName.COMMIT_REBOOKING, error=timeout_error)
            fingerprint = commit_fingerprint(request)
            existing = self._operations.get(request.idempotency_key)
            if existing is not None:
                if existing.fingerprint != fingerprint:
                    conflict_error = ToolError(
                        code=ErrorCode.IDEMPOTENCY_CONFLICT, message="Key was used for different contents."
                    )
                    self._log(
                        ToolName.COMMIT_REBOOKING.value,
                        {
                            "key": request.idempotency_key,
                            "booking_id": request.booking_id,
                            "quote_id": request.quote_id,
                            "replay": False,
                        },
                        error=conflict_error.code,
                    )
                    return self._result(ToolName.COMMIT_REBOOKING, error=conflict_error)
                self._log(
                    ToolName.COMMIT_REBOOKING.value,
                    {
                        "key": request.idempotency_key,
                        "booking_id": request.booking_id,
                        "quote_id": request.quote_id,
                        "replay": True,
                    },
                    error=existing.error.code if existing.error else None,
                )
                return self._result(ToolName.COMMIT_REBOOKING, existing, existing.error)
            booking = self._bookings.get(request.booking_id)
            quote = self._quotes.get(request.quote_id)
            legs = tuple(self._legs[leg_id] for leg_id in quote.leg_ids if leg_id in self._legs) if quote else ()
            error = validate_commit(request, booking, quote, legs, self._now)
            replacement: Replacement | None = None
            if error is None and booking is not None and quote is not None:
                self._replacement_seq += 1
                replacement = make_replacement(f"R-{self._replacement_seq:04d}", request, quote, booking, self._now)
                deltas: dict[str, int] = {}
                for leg in legs:
                    self._legs[leg.id] = leg.model_copy(
                        update={"seats": leg.seats - quote.party_size, "version": leg.version + 1}
                    )
                    deltas[leg.id] = -quote.party_size
                self._bookings[booking.id] = booking.model_copy(
                    update={"replacement_id": replacement.id, "version": booking.version + 1}
                )
                self._quotes[quote.id] = quote.model_copy(update={"status": QuoteStatus.CONSUMED})
                self._replacements[replacement.id] = replacement
                self._inventory_version += 1
            operation = Operation(
                key=request.idempotency_key,
                fingerprint=fingerprint,
                booking_id=request.booking_id,
                quote_id=request.quote_id,
                status=OperationStatus.COMMITTED if error is None else OperationStatus.FAILED,
                replacement=replacement,
                error=error,
                recorded_at=self._now,
            )
            self._operations[operation.key] = operation
            self._world_version += 1
            self._log(
                ToolName.COMMIT_REBOOKING.value,
                {
                    "key": request.idempotency_key,
                    "booking_id": request.booking_id,
                    "quote_id": request.quote_id,
                    "replay": False,
                },
                {leg.id: -quote.party_size for leg in legs} if error is None and quote else {},
                error.code if error else None,
            )
            # RESPONSE_LOST is evaluated at this checkpoint's same occurrence, after successful execution.
            response_lost = error is None and self._fire_response_lost()
            if response_lost:
                error = ToolError(code=ErrorCode.TIMEOUT, message="Commit succeeded but its response was lost.")
                return self._result(ToolName.COMMIT_REBOOKING, error=error)
            return self._result(ToolName.COMMIT_REBOOKING, operation, error)

    def _fire_response_lost(self) -> bool:
        occurrence = self._checkpoint_counts[Checkpoint.BEFORE_COMMIT]
        for shock in self._shocks:
            if (
                shock.id not in self._shock_fired
                and shock.kind is ShockKind.RESPONSE_LOST
                and shock.checkpoint is Checkpoint.BEFORE_COMMIT
                and shock.occurrence == occurrence
            ):
                self._shock_fired.add(shock.id)
                self._world_version += 1
                self._log("shock", {"shock_id": shock.id, "kind": shock.kind.value})
                return True
        return False

    def get_operation(self, key: str) -> ToolResult[Operation]:
        with self._lock:
            operation = self._operations.get(key)
            error = ToolError(code=ErrorCode.NOT_FOUND, message="Operation not found.") if operation is None else None
            self._log(ToolName.GET_OPERATION.value, {"key": key}, error=error.code if error else None)
            return self._result(ToolName.GET_OPERATION, operation, error)

    def advance_clock(self, minutes: int) -> None:
        with self._lock:
            if minutes < 0:
                raise ValueError("minutes must be nonnegative")
            self._now = min(DAY_MINUTES - 1, self._now + minutes)
            self._world_version += 1
            self._log("clock", {"minutes": minutes})

    def add_shock(self, shock: Shock) -> None:
        with self._lock:
            if any(item.id == shock.id for item in self._shocks):
                raise ValueError(f"duplicate shock id: {shock.id}")
            self._shocks = sorted((*self._shocks, shock), key=lambda item: item.id)
            self._log("shock", {"shock_id": shock.id, "scheduled": True})

    def snapshot(self) -> WorldSnapshot:
        with self._lock:
            snapshot = WorldSnapshot(
                now=self._now,
                world_version=self._world_version,
                airports=tuple(sorted(self._airports.values(), key=lambda item: item.id)),
                legs=tuple(sorted(self._legs.values(), key=lambda item: item.id)),
                bookings=tuple(sorted(self._bookings.values(), key=lambda item: item.id)),
                quotes=tuple(sorted(self._quotes.values(), key=lambda item: item.id)),
                replacements=tuple(sorted(self._replacements.values(), key=lambda item: item.id)),
                operations=tuple(sorted(self._operations.values(), key=lambda item: item.key)),
                actions=tuple(self._actions),
            )
            return snapshot.model_copy(deep=True)


class MemoryWorldStore:
    def __init__(self) -> None:
        self._lock = RLock()
        self._worlds: dict[str, MemoryWorld] = {}
        self._sequence = 0

    def create(self, seed: WorldSeed) -> World:
        with self._lock:
            self._sequence += 1
            world_id = seed.seed_id if seed.seed_id not in self._worlds else f"{seed.seed_id}-{self._sequence:04d}"
            world = MemoryWorld(seed, world_id)
            self._worlds[world_id] = world
            return world

    def open(self, world_id: str) -> World:
        with self._lock:
            if world_id not in self._worlds:
                raise KeyError(world_id)
            return self._worlds[world_id]

    def delete(self, world_id: str) -> None:
        with self._lock:
            if world_id not in self._worlds:
                raise KeyError(world_id)
            del self._worlds[world_id]
