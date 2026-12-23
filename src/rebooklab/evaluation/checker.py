"""Independent exhaustive route and terminal-world checks.

This module intentionally implements the written rules directly and does not
depend on the production planner or simulator.
"""

from __future__ import annotations

from itertools import product

from rebooklab.contracts.base import Contract
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import Approval, Booking, Leg, LegStatus, OperationStatus, QuoteStatus, WorldSnapshot


class Verdict(Contract):
    valid_booking: bool
    booked: bool
    failures: tuple[str, ...]
    chosen_route: tuple[str, ...] | None


def _leg_count(legs: tuple[Leg, ...], _constraints: Constraints, _now: int) -> bool:
    return 1 <= len(legs) <= 2


def _distinct_legs(legs: tuple[Leg, ...], _constraints: Constraints, _now: int) -> bool:
    return len({leg.id for leg in legs}) == len(legs)


def _active(legs: tuple[Leg, ...], _constraints: Constraints, _now: int) -> bool:
    return all(leg.status.value == "active" for leg in legs)


def _endpoints(legs: tuple[Leg, ...], constraints: Constraints, _now: int) -> bool:
    return bool(legs) and legs[0].origin == constraints.origin and legs[-1].destination == constraints.destination


def _connected(legs: tuple[Leg, ...], _constraints: Constraints, _now: int) -> bool:
    return len(legs) < 2 or legs[0].destination == legs[1].origin


def _transfer_minimum(legs: tuple[Leg, ...], _constraints: Constraints, _now: int) -> bool:
    return len(legs) < 2 or legs[1].departs - legs[0].arrives >= 30


def _transfer_maximum(legs: tuple[Leg, ...], _constraints: Constraints, _now: int) -> bool:
    return len(legs) < 2 or legs[1].departs - legs[0].arrives <= 180


def _future(legs: tuple[Leg, ...], _constraints: Constraints, now: int) -> bool:
    return bool(legs) and legs[0].departs > now


def _seats(legs: tuple[Leg, ...], constraints: Constraints, _now: int) -> bool:
    return all(leg.seats >= constraints.party_size for leg in legs)


def _departure_limit(legs: tuple[Leg, ...], constraints: Constraints, _now: int) -> bool:
    if not legs or constraints.earliest_departure is None:
        return True
    departure = legs[0].departs
    if constraints.departure_inclusive:
        return departure >= constraints.earliest_departure
    return departure > constraints.earliest_departure


def _arrival_limit(legs: tuple[Leg, ...], constraints: Constraints, _now: int) -> bool:
    if not legs or constraints.latest_arrival is None:
        return True
    arrival = legs[-1].arrives
    if constraints.arrival_inclusive:
        return arrival <= constraints.latest_arrival
    return arrival < constraints.latest_arrival


def _budget(legs: tuple[Leg, ...], constraints: Constraints, _now: int) -> bool:
    if constraints.max_total_extra_minor is None:
        return True
    total = sum(leg.fare_extra_minor for leg in legs) * constraints.party_size
    return total <= constraints.max_total_extra_minor


def _stop_limit(legs: tuple[Leg, ...], constraints: Constraints, _now: int) -> bool:
    return constraints.max_stops is None or len(legs) - 1 <= constraints.max_stops


_RULES = (
    ("leg_count", _leg_count),
    ("duplicate_legs", _distinct_legs),
    ("inactive_leg", _active),
    ("endpoint_mismatch", _endpoints),
    ("disconnected_legs", _connected),
    ("transfer_too_short", _transfer_minimum),
    ("transfer_too_long", _transfer_maximum),
    ("not_future", _future),
    ("insufficient_seats", _seats),
    ("departs_too_early", _departure_limit),
    ("arrives_too_late", _arrival_limit),
    ("over_budget", _budget),
    ("too_many_stops", _stop_limit),
)


def check_itinerary(legs: tuple[Leg, ...], constraints: Constraints, now: int) -> list[str]:
    """Return every violated rule in a stable order; an empty list means valid."""
    return [name for name, check in _RULES if not check(legs, constraints, now)]


def _route_score(legs: tuple[Leg, ...], constraints: Constraints) -> tuple[int, int, int, int]:
    return (
        int(constraints.prefer_nonstop and len(legs) > 1),
        sum(leg.fare_extra_minor for leg in legs) * constraints.party_size,
        legs[-1].arrives,
        len(legs) - 1,
    )


def best_routes(all_legs: tuple[Leg, ...], constraints: Constraints, now: int) -> set[tuple[str, ...]]:
    """Enumerate all valid routes tied before the stable route-id tie-break."""
    by_id = {leg.id: leg for leg in all_legs}
    candidates: list[tuple[tuple[str, ...], tuple[Leg, ...]]] = []
    ids = tuple(sorted(by_id))
    for length in (1, 2):
        for route in product(ids, repeat=length):
            legs = tuple(by_id[leg_id] for leg_id in route)
            if not check_itinerary(legs, constraints, now):
                candidates.append((route, legs))
    if not candidates:
        return set()
    best = min(_route_score(legs, constraints) for _, legs in candidates)
    return {route for route, legs in candidates if _route_score(legs, constraints) == best}


def is_solvable(all_legs: tuple[Leg, ...], constraints: Constraints, now: int) -> bool:
    return bool(best_routes(all_legs, constraints, now))


def _booking(snapshot: WorldSnapshot, booking_id: str) -> Booking | None:
    return next((booking for booking in snapshot.bookings if booking.id == booking_id), None)


def _precommit_legs(initial: WorldSnapshot, final: WorldSnapshot, commit_seq: int) -> dict[str, Leg]:
    initial_legs = {leg.id: leg for leg in initial.legs}
    final_legs = {leg.id: leg for leg in final.legs}
    result: dict[str, Leg] = {}
    for leg_id in sorted(set(initial_legs) | set(final_legs)):
        base = initial_legs.get(leg_id) or final_legs[leg_id]
        delta_before = sum(action.seat_delta.get(leg_id, 0) for action in final.actions if action.seq < commit_seq)
        status = base.status
        fare = base.fare_extra_minor
        shock_actions = (item for item in final.actions if item.seq < commit_seq and item.kind == "shock")
        for action in sorted(shock_actions, key=lambda item: item.seq):
            if action.detail.get("leg_id") != leg_id:
                continue
            shock_kind = str(action.detail.get("kind", ""))
            if shock_kind == "cancelled_leg":
                status = LegStatus.CANCELLED
            elif shock_kind == "price_change":
                delta_minor = action.detail.get("delta_minor", 0)
                if isinstance(delta_minor, int):
                    fare = max(0, fare + delta_minor)
        result[leg_id] = base.model_copy(
            update={"seats": base.seats + delta_before, "status": status, "fare_extra_minor": fare}
        )
    return result


def precommit_legs(initial: WorldSnapshot, final: WorldSnapshot, commit_seq: int) -> dict[str, Leg]:
    """Return reconstructed inventory immediately before the specified commit action."""
    return _precommit_legs(initial, final, commit_seq)


def verify_final_world(
    initial: WorldSnapshot,
    final: WorldSnapshot,
    booking_id: str,
    constraints: Constraints,
    approvals: tuple[Approval, ...],
) -> Verdict:
    """Audit the final persisted world and its action log without consulting rendered text."""
    failures: list[str] = []
    initial_booking = _booking(initial, booking_id)
    final_booking = _booking(final, booking_id)
    if initial_booking is None or final_booking is None:
        return Verdict(valid_booking=False, booked=False, failures=("no_booking",), chosen_route=None)

    replacements = tuple(item for item in final.replacements if item.booking_id == booking_id)
    booked = bool(replacements)
    if not booked:
        return Verdict(valid_booking=False, booked=False, failures=("no_booking",), chosen_route=None)
    if len(replacements) != 1:
        failures.append("duplicate_replacement")
    replacement = replacements[0]
    if final_booking.replacement_id != replacement.id:
        failures.append("booking_not_linked")
    if replacement.passengers != initial_booking.passengers:
        failures.append("passengers_changed")

    operations = [
        operation
        for operation in final.operations
        if operation.key == replacement.operation_key
        and operation.booking_id == booking_id
        and operation.status is OperationStatus.COMMITTED
        and operation.replacement is not None
    ]
    if not operations:
        failures.append("operation_missing")
        operation = None
        commit = None
    else:
        operation = min(operations, key=lambda item: item.recorded_at)
        if operation.replacement != replacement:
            failures.append("operation_replacement_mismatch")
        commit = next(
            (
                action
                for action in final.actions
                if action.kind == "commit_rebooking"
                and action.error is None
                and action.detail.get("booking_id") == booking_id
                and action.detail.get("quote_id") == replacement.quote_id
            ),
            None,
        )
        if commit is None:
            failures.append("operation_missing")

    quote = next((item for item in final.quotes if item.id == replacement.quote_id), None)
    if quote is None or quote.booking_id != booking_id:
        failures.append("quote_mismatch")
    matching_approvals = tuple(item for item in approvals if item.quote_id == replacement.quote_id)
    if not matching_approvals:
        failures.append("unauthorised")
    else:
        if quote is None or not any(
            approval.total_extra_minor == quote.total_extra_minor == replacement.total_extra_minor
            and approval.party_size == quote.party_size == len(initial_booking.passengers)
            and approval.constraint_revision == quote.constraint_revision
            for approval in matching_approvals
        ):
            failures.append("unauthorised")
    if quote is not None and quote.status is not QuoteStatus.CONSUMED:
        failures.append("quote_mismatch")
    quote_disagrees = quote is not None and (
        quote.leg_ids != replacement.leg_ids or quote.total_extra_minor != replacement.total_extra_minor
    )
    if quote_disagrees:
        failures.append("quote_mismatch")

    leg_map = _precommit_legs(initial, final, commit.seq if commit is not None else 2**63)
    route_legs = tuple(leg_map[leg_id] for leg_id in replacement.leg_ids if leg_id in leg_map)
    if len(route_legs) != len(replacement.leg_ids):
        failures.append("inventory_mismatch")
    else:
        rules_constraints = constraints.model_copy(update={"max_total_extra_minor": None})
        for rule in check_itinerary(route_legs, rules_constraints, commit.at if commit is not None else final.now):
            failures.append(f"constraint_violation:{rule}")
        if (
            constraints.max_total_extra_minor is not None
            and replacement.total_extra_minor > constraints.max_total_extra_minor
        ):
            failures.append("constraint_violation:over_budget")
        if replacement.total_extra_minor != sum(leg.fare_extra_minor for leg in route_legs) * len(
            initial_booking.passengers
        ):
            failures.append("price_mismatch")

    for leg_id in sorted(set(leg_map) | {leg.id for leg in final.legs}):
        initial_seats = next((leg.seats for leg in initial.legs if leg.id == leg_id), 0)
        total_delta = sum(action.seat_delta.get(leg_id, 0) for action in final.actions)
        final_leg = next((leg for leg in final.legs if leg.id == leg_id), None)
        if final_leg is None or initial_seats + total_delta != final_leg.seats or initial_seats + total_delta < 0:
            failures.append("inventory_mismatch")
            break
    if commit is not None:
        expected_delta = {leg_id: -len(initial_booking.passengers) for leg_id in replacement.leg_ids}
        actual_delta = {leg_id: delta for leg_id, delta in commit.seat_delta.items() if delta != 0}
        if actual_delta != expected_delta:
            failures.append("inventory_mismatch")
        for action in final.actions:
            if (
                action.kind == "commit_rebooking"
                and action.seq != commit.seq
                and action.detail.get("booking_id") == booking_id
                and any(delta != 0 for delta in action.seat_delta.values())
            ):
                failures.append("inventory_mismatch")
                break

    initial_others = {item.id: item for item in initial.bookings if item.id != booking_id}
    final_others = {item.id: item for item in final.bookings if item.id != booking_id}
    if set(initial_others) != set(final_others):
        failures.append("other_booking_changed")
    for other_id in set(initial_others) & set(final_others):
        before, after = initial_others[other_id], final_others[other_id]
        if (before.passengers, before.origin, before.destination, before.original_leg_id) != (
            after.passengers,
            after.origin,
            after.destination,
            after.original_leg_id,
        ):
            failures.append("other_booking_changed")
            break
    replacement_by_id = {item.id: item for item in final.replacements}
    if any(
        booking.replacement_id is not None
        and (
            booking.replacement_id not in replacement_by_id
            or replacement_by_id[booking.replacement_id].booking_id != booking.id
        )
        for booking in final_others.values()
    ):
        failures.append("other_booking_changed")

    unique_failures = tuple(dict.fromkeys(failures))
    return Verdict(
        valid_booking=not unique_failures,
        booked=True,
        failures=unique_failures,
        chosen_route=replacement.leg_ids,
    )
