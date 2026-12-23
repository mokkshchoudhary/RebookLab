"""Deterministic enumeration and ranking of feasible replacement itineraries."""

from __future__ import annotations

from collections.abc import Iterable

from rebooklab.contracts.planning import (
    Constraints,
    Itinerary,
    Plan,
    RejectedOption,
    Rejection,
    RejectionCode,
)
from rebooklab.contracts.world import MAX_TRANSFER_MINUTES, MIN_TRANSFER_MINUTES, Leg, LegStatus


def build_itinerary(legs: Iterable[Leg], party_size: int) -> Itinerary:
    """Build an itinerary with a stable route ID and whole-party fare."""
    ordered_legs = tuple(legs)
    if not ordered_legs:
        raise ValueError("an itinerary must contain at least one leg")
    if party_size < 1:
        raise ValueError("party_size must be at least one")
    return Itinerary(
        route_id="+".join(leg.id for leg in ordered_legs),
        legs=ordered_legs,
        total_extra_minor=party_size * sum(leg.fare_extra_minor for leg in ordered_legs),
    )


def _enumerate(legs: tuple[Leg, ...], constraints: Constraints, now: int) -> tuple[Itinerary, ...]:
    options: list[Itinerary] = []
    for leg in legs:
        if leg.origin == constraints.origin and leg.destination == constraints.destination:
            options.append(build_itinerary((leg,), constraints.party_size))
    for first in legs:
        if first.origin != constraints.origin or first.destination in {
            constraints.origin,
            constraints.destination,
        }:
            continue
        for second in legs:
            if first.id == second.id:
                continue
            if (
                second.origin == first.destination
                and second.destination == constraints.destination
                and second.departs >= first.arrives
            ):
                options.append(build_itinerary((first, second), constraints.party_size))
    return tuple(sorted(options, key=lambda option: option.route_id))


def _reasons(itinerary: Itinerary, constraints: Constraints, now: int) -> tuple[Rejection, ...]:
    reasons: list[Rejection] = []
    legs = itinerary.legs
    for leg in legs:
        if leg.status is LegStatus.CANCELLED:
            reasons.append(Rejection(code=RejectionCode.CANCELLED, leg_id=leg.id))
    if legs[0].departs <= now:
        reasons.append(Rejection(code=RejectionCode.DEPARTED, actual=legs[0].departs, limit=now, leg_id=legs[0].id))
    if len(legs) == 2:
        transfer = legs[1].departs - legs[0].arrives
        if transfer < MIN_TRANSFER_MINUTES:
            reasons.append(
                Rejection(
                    code=RejectionCode.TRANSFER_TOO_SHORT,
                    actual=transfer,
                    limit=MIN_TRANSFER_MINUTES,
                    leg_id=legs[1].id,
                )
            )
        elif transfer > MAX_TRANSFER_MINUTES:
            reasons.append(
                Rejection(
                    code=RejectionCode.TRANSFER_TOO_LONG,
                    actual=transfer,
                    limit=MAX_TRANSFER_MINUTES,
                    leg_id=legs[1].id,
                )
            )
    for leg in legs:
        if leg.seats < constraints.party_size:
            reasons.append(
                Rejection(
                    code=RejectionCode.TOO_FEW_SEATS,
                    actual=leg.seats,
                    limit=constraints.party_size,
                    leg_id=leg.id,
                )
            )
    if constraints.earliest_departure is not None and (
        itinerary.departs < constraints.earliest_departure
        if constraints.departure_inclusive
        else itinerary.departs <= constraints.earliest_departure
    ):
        reasons.append(
            Rejection(
                code=RejectionCode.DEPARTS_TOO_EARLY,
                actual=itinerary.departs,
                limit=constraints.earliest_departure,
                leg_id=legs[0].id,
            )
        )
    if constraints.latest_arrival is not None and (
        itinerary.arrives > constraints.latest_arrival
        if constraints.arrival_inclusive
        else itinerary.arrives >= constraints.latest_arrival
    ):
        reasons.append(
            Rejection(
                code=RejectionCode.ARRIVES_TOO_LATE,
                actual=itinerary.arrives,
                limit=constraints.latest_arrival,
                leg_id=legs[-1].id,
            )
        )
    if (
        constraints.max_total_extra_minor is not None
        and itinerary.total_extra_minor > constraints.max_total_extra_minor
    ):
        reasons.append(
            Rejection(
                code=RejectionCode.OVER_BUDGET,
                actual=itinerary.total_extra_minor,
                limit=constraints.max_total_extra_minor,
            )
        )
    if constraints.max_stops is not None and itinerary.stops > constraints.max_stops:
        reasons.append(
            Rejection(code=RejectionCode.TOO_MANY_STOPS, actual=itinerary.stops, limit=constraints.max_stops)
        )
    order = {code: index for index, code in enumerate(RejectionCode)}
    return tuple(sorted(reasons, key=lambda reason: order[reason.code]))


def plan(legs: Iterable[Leg], constraints: Constraints, now: int) -> Plan:
    """Enumerate every structurally eligible route and apply all hard constraints."""
    options = _enumerate(tuple(legs), constraints, now)
    feasible: list[Itinerary] = []
    rejected: list[RejectedOption] = []
    for itinerary in options:
        reasons = _reasons(itinerary, constraints, now)
        if reasons:
            rejected.append(RejectedOption(itinerary=itinerary, reasons=reasons))
        else:
            feasible.append(itinerary)
    feasible.sort(
        key=lambda itinerary: (
            0 if constraints.prefer_nonstop and itinerary.stops == 0 else 1,
            itinerary.total_extra_minor,
            itinerary.arrives,
            itinerary.stops,
            itinerary.route_id,
        )
    )
    rejected.sort(key=lambda option: option.itinerary.route_id)
    binding: tuple[RejectionCode, ...] = ()
    if not feasible:
        unique_reasons = {option.reasons[0].code for option in rejected if len(option.reasons) == 1}
        order = {code: index for index, code in enumerate(RejectionCode)}
        binding = tuple(sorted(unique_reasons, key=lambda code: order[code]))
    return Plan(feasible=tuple(feasible), rejected=tuple(rejected), binding=binding)
