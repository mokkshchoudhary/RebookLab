"""Event-sourced dialogue state fold and conversion to planner constraints."""

from __future__ import annotations

from rebooklab.contracts.base import parse_hhmm
from rebooklab.contracts.dialogue import (
    Basis,
    BookingFacts,
    ChangeSet,
    Comparison,
    DialogueState,
    Intent,
    Modality,
    Slot,
    SlotChange,
    SlotDiff,
    SlotOp,
    SlotValue,
    Unresolved,
    UnresolvedReason,
)
from rebooklab.contracts.planning import Constraints


def initial_state(facts: BookingFacts) -> DialogueState:
    """Create the initial state from immutable booking facts."""
    return DialogueState(
        slots={
            Slot.ORIGIN: SlotValue(value=facts.origin),
            Slot.DESTINATION: SlotValue(value=facts.destination),
            Slot.PARTY_SIZE: SlotValue(value=facts.party_size),
        },
        revision=0,
    )


def _value(change: SlotChange, turn_index: int) -> SlotValue:
    return SlotValue(
        value=change.value,
        comparison=change.comparison,
        basis=change.basis,
        modality=change.modality,
        turn_index=turn_index,
    )


def apply_changes(
    state: DialogueState, changeset: ChangeSet, turn_index: int
) -> tuple[DialogueState, tuple[SlotDiff, ...]]:
    """Fold one validated turn, retaining unresolved items until their slot is revisited."""
    slots = dict(state.slots)
    before = dict(state.slots)
    changed_slots: set[Slot] = set()
    for change in changeset.changes:
        if change.operation is SlotOp.SET:
            slots[change.slot] = _value(change, turn_index)
        elif change.operation is SlotOp.CLEAR:
            slots.pop(change.slot, None)
            if change.slot is Slot.NONSTOP:
                stops = slots.get(Slot.MAX_STOPS)
                if stops is not None and stops.value == 0:
                    slots.pop(Slot.MAX_STOPS, None)
                    if before.get(Slot.MAX_STOPS) is not None:
                        changed_slots.add(Slot.MAX_STOPS)
        elif change.operation is SlotOp.AMBIGUOUS and change.slot is Slot.MAX_EXTRA_MINOR and change.value is not None:
            slots[change.slot] = SlotValue(value=change.value, basis=None, turn_index=turn_index)
        if before.get(change.slot) != slots.get(change.slot):
            old, new = before.get(change.slot), slots.get(change.slot)
            if (old.model_dump(exclude={"turn_index"}) if old else None) != (
                new.model_dump(exclude={"turn_index"}) if new else None
            ):
                changed_slots.add(change.slot)

    # A one-stop limit makes an earlier hard nonstop requirement redundant.
    max_stops = next((c for c in changeset.changes if c.slot is Slot.MAX_STOPS and c.operation is SlotOp.SET), None)
    if max_stops is not None and max_stops.value == 1:
        nonstop = slots.get(Slot.NONSTOP)
        if nonstop is not None and nonstop.modality is Modality.HARD:
            slots.pop(Slot.NONSTOP, None)
            if Slot.NONSTOP in before:
                changed_slots.add(Slot.NONSTOP)

    # Recompute cross-slot contradictions from the current state on every turn.
    earliest = slots.get(Slot.EARLIEST_DEPARTURE)
    deadline = slots.get(Slot.ARRIVAL_DEADLINE)
    contradiction_slots: list[Slot] = []
    if (
        earliest
        and deadline
        and isinstance(earliest.value, str)
        and isinstance(deadline.value, str)
        and parse_hhmm(earliest.value) >= parse_hhmm(deadline.value)
    ):
        changed_time = next(
            (
                slot
                for slot in (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE)
                if any(change.slot is slot for change in changeset.changes)
            ),
            None,
        )
        if changed_time is not None:
            contradiction_slots.append(changed_time)
    origin, destination = slots.get(Slot.ORIGIN), slots.get(Slot.DESTINATION)
    if origin is not None and destination is not None and origin.value == destination.value:
        changed_route = next(
            (
                slot
                for slot in (Slot.ORIGIN, Slot.DESTINATION)
                if any(change.slot is slot for change in changeset.changes)
            ),
            None,
        )
        if changed_route is not None:
            contradiction_slots.append(changed_route)

    revisited = {change.slot for change in changeset.changes}
    unresolved = [
        item
        for item in state.unresolved
        if item.slot is not None and item.slot not in revisited and item.reason is not UnresolvedReason.CONTRADICTION
    ]
    unresolved.extend(
        item
        for item in changeset.unresolved
        if item.slot is not None and item.reason is not UnresolvedReason.CONTRADICTION
    )
    unresolved.extend(Unresolved(slot=slot, reason=UnresolvedReason.CONTRADICTION) for slot in contradiction_slots)
    # Dedupe while preserving first occurrence order.
    unresolved = list(dict.fromkeys(unresolved))
    withdrawn = state.withdrawn
    if changeset.intent is Intent.WITHDRAW:
        withdrawn = True
    elif changeset.intent in (Intent.REQUEST, Intent.REVISE) and changeset.changes:
        withdrawn = False

    revision = state.revision + (1 if changed_slots else 0)
    new_state = DialogueState(slots=slots, revision=revision, unresolved=tuple(unresolved), withdrawn=withdrawn)
    all_slots = sorted(set(before) | set(slots), key=lambda slot: list(Slot).index(slot))
    diffs = tuple(SlotDiff(slot=slot, before=before.get(slot), after=slots.get(slot)) for slot in all_slots)
    return new_state, diffs


def to_constraints(state: DialogueState) -> Constraints:
    """Resolve current slots into the typed planner contract, rejecting unknown multi-person basis."""
    slots = state.slots
    if Slot.ORIGIN not in slots or Slot.DESTINATION not in slots or Slot.PARTY_SIZE not in slots:
        raise ValueError("origin, destination and party size are required")
    party = int(slots[Slot.PARTY_SIZE].value)
    amount = slots.get(Slot.MAX_EXTRA_MINOR)
    total: int | None = None
    if amount is not None:
        if amount.basis is None and party > 1:
            raise ValueError("budget basis is unknown for a party larger than one")
        total = int(amount.value) * party if amount.basis is Basis.PERSON else int(amount.value)
    earliest = slots.get(Slot.EARLIEST_DEPARTURE)
    latest = slots.get(Slot.ARRIVAL_DEADLINE)
    nonstop = slots.get(Slot.NONSTOP)
    max_stops = slots.get(Slot.MAX_STOPS)
    hard_nonstop = nonstop is not None and nonstop.modality is Modality.HARD
    stops_limit = 0 if hard_nonstop else int(max_stops.value) if max_stops is not None else None
    return Constraints(
        origin=str(slots[Slot.ORIGIN].value),
        destination=str(slots[Slot.DESTINATION].value),
        party_size=party,
        earliest_departure=parse_hhmm(str(earliest.value)) if earliest else None,
        departure_inclusive=earliest.comparison is not Comparison.EXCLUSIVE if earliest else True,
        latest_arrival=parse_hhmm(str(latest.value)) if latest else None,
        arrival_inclusive=latest.comparison is not Comparison.EXCLUSIVE if latest else True,
        max_total_extra_minor=total,
        max_stops=stops_limit,
        prefer_nonstop=nonstop is not None and nonstop.modality is Modality.SOFT,
    )
