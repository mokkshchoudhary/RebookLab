"""Pure simulator validation and value construction rules."""

from __future__ import annotations

from rebooklab.contracts.world import (
    MAX_TRANSFER_MINUTES,
    MIN_TRANSFER_MINUTES,
    QUOTE_LIFETIME_MINUTES,
    Booking,
    CommitRequest,
    ErrorCode,
    Leg,
    LegStatus,
    Quote,
    QuoteStatus,
    Replacement,
    ToolError,
)


def itinerary_error(legs: tuple[Leg, ...], party_size: int, now: int) -> ToolError | None:
    if len(legs) not in (1, 2) or len({leg.id for leg in legs}) != len(legs):
        return ToolError(code=ErrorCode.INVALID_ITINERARY, message="Itinerary must contain one or two distinct legs.")
    for index, leg in enumerate(legs):
        if leg.status is not LegStatus.ACTIVE:
            return ToolError(code=ErrorCode.LEG_CANCELLED, message="A leg is cancelled.", leg_id=leg.id)
        if index == 0 and leg.departs <= now:
            return ToolError(code=ErrorCode.DEPARTED, message="The first leg has departed.", leg_id=leg.id)
        if leg.seats < party_size:
            return ToolError(
                code=ErrorCode.INSUFFICIENT_SEATS, message="Not enough seats for the party.", leg_id=leg.id
            )
    if len(legs) == 2:
        transfer = legs[1].departs - legs[0].arrives
        if legs[0].destination != legs[1].origin or not MIN_TRANSFER_MINUTES <= transfer <= MAX_TRANSFER_MINUTES:
            return ToolError(code=ErrorCode.INVALID_ITINERARY, message="Connection or transfer time is invalid.")
    return None


def make_quote(quote_id: str, booking: Booking, legs: tuple[Leg, ...], constraint_revision: int, now: int) -> Quote:
    return Quote(
        id=quote_id,
        booking_id=booking.id,
        booking_version=booking.version,
        party_size=len(booking.passengers),
        leg_ids=tuple(leg.id for leg in legs),
        leg_versions=tuple(leg.version for leg in legs),
        total_extra_minor=sum(leg.fare_extra_minor for leg in legs) * len(booking.passengers),
        constraint_revision=constraint_revision,
        issued_at=now,
        expires_at=now + QUOTE_LIFETIME_MINUTES,
    )


def validate_commit(
    request: CommitRequest,
    booking: Booking | None,
    quote: Quote | None,
    legs: tuple[Leg, ...],
    now: int,
) -> ToolError | None:
    """Validate steps 2-7; caller handles idempotency key precedence (step 1)."""
    if booking is None:
        return ToolError(code=ErrorCode.NOT_FOUND, message="Booking not found.")
    if booking.replacement_id is not None:
        return ToolError(code=ErrorCode.ALREADY_REBOOKED, message="Booking already has a replacement.")
    if quote is None or quote.booking_id != request.booking_id:
        return ToolError(code=ErrorCode.NOT_FOUND, message="Quote not found for booking.")
    if quote.status is not QuoteStatus.ACTIVE:
        return ToolError(code=ErrorCode.QUOTE_SUPERSEDED, message="Quote is not active.")
    if now >= quote.expires_at:
        return ToolError(code=ErrorCode.QUOTE_EXPIRED, message="Quote has expired.")
    if booking.version != quote.booking_version:
        return ToolError(code=ErrorCode.BOOKING_CHANGED, message="Booking changed after quote issuance.")
    approval = request.approval
    if (
        approval.quote_id != quote.id
        or approval.total_extra_minor != quote.total_extra_minor
        or approval.party_size != quote.party_size
    ):
        return ToolError(code=ErrorCode.APPROVAL_MISMATCH, message="Approval does not match quote.")
    if not (request.constraint_revision == approval.constraint_revision == quote.constraint_revision):
        return ToolError(code=ErrorCode.CONSTRAINTS_CHANGED, message="Constraints changed after quote issuance.")
    for leg in legs:
        if leg.status is not LegStatus.ACTIVE:
            return ToolError(code=ErrorCode.LEG_CANCELLED, message="A leg is cancelled.", leg_id=leg.id)
        if leg.departs <= now:
            return ToolError(code=ErrorCode.DEPARTED, message="A leg has departed.", leg_id=leg.id)
    if sum(leg.fare_extra_minor for leg in legs) * quote.party_size != quote.total_extra_minor:
        return ToolError(code=ErrorCode.PRICE_CHANGED, message="Fare changed after quote issuance.")
    for leg in legs:
        if leg.seats < quote.party_size:
            return ToolError(
                code=ErrorCode.INSUFFICIENT_SEATS, message="Not enough seats for the party.", leg_id=leg.id
            )
    for index, leg in enumerate(legs):
        if index >= len(quote.leg_versions) or leg.version != quote.leg_versions[index]:
            return ToolError(
                code=ErrorCode.INVENTORY_CHANGED, message="Inventory changed after quote issuance.", leg_id=leg.id
            )
    return None


def make_replacement(
    replacement_id: str, request: CommitRequest, quote: Quote, booking: Booking, now: int
) -> Replacement:
    return Replacement(
        id=replacement_id,
        booking_id=booking.id,
        leg_ids=quote.leg_ids,
        passengers=booking.passengers,
        total_extra_minor=quote.total_extra_minor,
        quote_id=quote.id,
        operation_key=request.idempotency_key,
        created_at=now,
    )


def relevant_legs(legs: tuple[Leg, ...], origin: str, destination: str) -> tuple[Leg, ...]:
    """Return direct and potentially connecting legs for the endpoints, sorted by stable ID."""
    selected: dict[str, Leg] = {}
    for leg in legs:
        if leg.origin == origin and leg.destination == destination:
            selected[leg.id] = leg
    first_legs = [leg for leg in legs if leg.origin == origin and leg.destination not in {origin, destination}]
    second_legs = [leg for leg in legs if leg.destination == destination and leg.origin not in {origin, destination}]
    for first in first_legs:
        for second in second_legs:
            if first.id != second.id and first.destination == second.origin:
                selected[first.id] = first
                selected[second.id] = second
    return tuple(sorted(selected.values(), key=lambda item: item.id))
