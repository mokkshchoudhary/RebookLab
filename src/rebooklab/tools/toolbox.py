"""Booking-scoped, metered access to the five simulator tools."""

from __future__ import annotations

from typing import TypeVar

from rebooklab.contracts.agent import ToolEvent
from rebooklab.contracts.world import (
    Airport,
    Booking,
    CommitRequest,
    ErrorCode,
    Operation,
    Quote,
    QuoteRequest,
    SearchData,
    SearchRequest,
    ToolError,
    ToolName,
    ToolResult,
    World,
)

T = TypeVar("T")


class ToolBudgetExhausted(RuntimeError):
    """Raised before a call that would exceed the session's tool budget."""


class ToolBox:
    def __init__(self, world: World, booking_id: str, max_calls: int = 24) -> None:
        self._world = world
        self.booking_id = booking_id
        self.max_calls = max_calls
        self._calls = 0
        self._events: list[ToolEvent] = []
        self._known_operation_keys: set[str] = set()

    @property
    def call_count(self) -> int:
        return self._calls

    def restore_count(self, count: int) -> None:
        """Restore the metering position when an AgentSession is resumed."""
        if count < self._calls:
            raise ValueError("restored tool count cannot move backwards")
        self._calls = count

    @property
    def events(self) -> tuple[ToolEvent, ...]:
        return tuple(self._events)

    def now(self) -> int:
        return self._world.now()

    def airports(self) -> tuple[Airport, ...]:
        return self._world.airports()

    def _record(self, result: ToolResult[T], summary: dict[str, str | int | bool | None]) -> ToolResult[T]:
        self._calls += 1
        self._events.append(
            ToolEvent(
                seq=self._calls,
                tool=result.tool,
                result_id=result.result_id,
                at=result.effective_time,
                summary=summary,
                error=result.error.code if result.error else None,
            )
        )
        return result

    def _begin(self) -> None:
        if self._calls >= self.max_calls:
            raise ToolBudgetExhausted("session tool call budget exhausted")

    def _forbidden(self, tool: ToolName) -> ToolResult[object]:
        self._begin()
        result = ToolResult[object](
            result_id=f"local-{self._calls + 1}",
            tool=tool,
            effective_time=0,
            world_version=0,
            error=ToolError(code=ErrorCode.FORBIDDEN, message="Tool is scoped to another booking."),
        )
        return self._record(result, {"scope": "booking"})

    def get_booking(self, booking_id: str) -> ToolResult[Booking]:
        if booking_id != self.booking_id:
            return self._forbidden(ToolName.GET_BOOKING)  # type: ignore[return-value]
        self._begin()
        return self._record(self._world.get_booking(booking_id), {"booking_id": booking_id})

    def search_services(self, request: SearchRequest) -> ToolResult[SearchData]:
        self._begin()
        return self._record(
            self._world.search_services(request), {"origin": request.origin, "destination": request.destination}
        )

    def issue_quote(self, request: QuoteRequest) -> ToolResult[Quote]:
        if request.booking_id != self.booking_id:
            return self._forbidden(ToolName.ISSUE_QUOTE)  # type: ignore[return-value]
        self._begin()
        return self._record(
            self._world.issue_quote(request), {"booking_id": request.booking_id, "legs": "+".join(request.leg_ids)}
        )

    def commit_rebooking(self, request: CommitRequest) -> ToolResult[Operation]:
        if request.booking_id != self.booking_id:
            return self._forbidden(ToolName.COMMIT_REBOOKING)  # type: ignore[return-value]
        self._begin()
        self._known_operation_keys.add(request.idempotency_key)
        return self._record(
            self._world.commit_rebooking(request), {"booking_id": request.booking_id, "quote_id": request.quote_id}
        )

    def get_operation(self, key: str) -> ToolResult[Operation]:
        if key not in self._known_operation_keys:
            return self._forbidden(ToolName.GET_OPERATION)  # type: ignore[return-value]
        self._begin()
        return self._record(self._world.get_operation(key), {"key": key})
