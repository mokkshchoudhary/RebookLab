"""Shared prediction decoder and canonical change-set assembly."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import TypeVar, cast

from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    Basis,
    Candidate,
    CandidateKind,
    ChangeSet,
    Comparison,
    Decision,
    HeadOutputs,
    Intent,
    Modality,
    Role,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
    Unresolved,
    UnresolvedReason,
)

T = TypeVar("T")


_ALLOWED = {Slot.MAX_STOPS: range(2), Slot.PARTY_SIZE: range(1, 10)}  # other counts cannot fill these slots


def _argmax(scores: dict[T, float], default: T) -> T:
    if not scores:
        return default
    first = next(iter(scores))
    if isinstance(first, Enum):
        enum_values = {member: index for index, member in enumerate(type(cast(Enum, first)))}
        return max(scores, key=lambda item: (scores[item], -enum_values.get(cast(Enum, item), len(enum_values))))
    return max(scores, key=lambda item: scores[item])


def assemble(
    turn: TurnInput,
    intent: Intent,
    decision: Decision,
    option_ref: str | None,
    changes: tuple[SlotChange, ...] | list[SlotChange],
) -> ChangeSet:
    """Apply shared semantic guards and order changes by Slot declaration order."""
    ordered: list[SlotChange] = []
    unresolved: list[Unresolved] = []
    order = {slot: i for i, slot in enumerate(Slot)}
    for change in sorted(changes, key=lambda item: order[item.slot]):
        current = change
        if change.slot is Slot.MAX_EXTRA_MINOR and change.operation is SlotOp.SET and change.basis is None:
            if turn.booking.party_size == 1:
                current = change.model_copy(update={"basis": Basis.PARTY})
            else:
                current = change.model_copy(update={"operation": SlotOp.AMBIGUOUS})
                unresolved.append(Unresolved(slot=Slot.MAX_EXTRA_MINOR, reason=UnresolvedReason.AMBIGUOUS_BASIS))
        elif (
            change.slot is Slot.PARTY_SIZE
            and change.operation is SlotOp.SET
            and change.value != turn.booking.party_size
        ):
            current = change.model_copy(update={"operation": SlotOp.AMBIGUOUS})
            unresolved.append(Unresolved(slot=Slot.PARTY_SIZE, reason=UnresolvedReason.PARTY_MISMATCH))
        elif change.slot in (Slot.ORIGIN, Slot.DESTINATION, Slot.PARTY_SIZE) and change.operation is SlotOp.CLEAR:
            current = change.model_copy(update={"operation": SlotOp.AMBIGUOUS})
            unresolved.append(Unresolved(slot=change.slot, reason=UnresolvedReason.CONTRADICTION))
        elif change.operation is SlotOp.AMBIGUOUS:
            unresolved.append(Unresolved(slot=change.slot, reason=UnresolvedReason.AMBIGUOUS_VALUE))
        ordered.append(current)
    return ChangeSet(
        intent=intent, decision=decision, option_ref=option_ref, changes=tuple(ordered), unresolved=tuple(unresolved)
    )


def _best_role(scores: dict[Role, float], kind: CandidateKind) -> Role:
    allowed = ROLES_BY_KIND[kind]
    best = Role.NONE
    best_score = float("-inf")
    for role in Role:
        if role in allowed and scores.get(role, 0.0) > best_score:
            best, best_score = role, scores.get(role, 0.0)
    return best


def decode(turn: TurnInput, candidates: tuple[Candidate, ...], heads: HeadOutputs) -> ChangeSet:
    """Decode model heads into the sole normalized ChangeSet representation."""
    intent = _argmax(heads.intent, Intent.OTHER)
    decision = _argmax(heads.decision, Decision.NONE)
    missing: list[Unresolved] = []
    usable = min(len(candidates), len(heads.candidates))
    operations = {slot: _argmax(heads.slot_ops.get(slot, {}), SlotOp.KEEP) for slot in Slot}
    role_to_index: dict[Role, int] = {}
    for role in Role:
        matches = [
            (scores.role.get(role, 0.0), i)
            for i, (candidate, scores) in enumerate(zip(candidates[:usable], heads.candidates[:usable], strict=True))
            if role in ROLES_BY_KIND[candidate.kind] and _best_role(scores.role, candidate.kind) is role
        ]
        if matches:
            # Highest role probability wins; later candidate wins exact ties.
            role_to_index[role] = max(matches, key=lambda pair: (pair[0], pair[1]))[1]
    role_slots = {
        Role.ORIGIN: Slot.ORIGIN,
        Role.DESTINATION: Slot.DESTINATION,
        Role.PARTY_SIZE: Slot.PARTY_SIZE,
        Role.EARLIEST_DEPARTURE: Slot.EARLIEST_DEPARTURE,
        Role.ARRIVAL_DEADLINE: Slot.ARRIVAL_DEADLINE,
        Role.MAX_EXTRA_MINOR: Slot.MAX_EXTRA_MINOR,
        Role.MAX_STOPS: Slot.MAX_STOPS,
    }
    changes: list[SlotChange] = []
    used: set[int] = set()
    for role, slot in role_slots.items():
        operation = operations[slot]
        if operation in (SlotOp.KEEP, SlotOp.CLEAR):
            if operation is SlotOp.CLEAR:
                changes.append(SlotChange(slot=slot, operation=operation))
            continue
        ambiguous = operation is SlotOp.AMBIGUOUS
        if ambiguous and slot not in (
            Slot.MAX_EXTRA_MINOR,
            Slot.PARTY_SIZE,
            Slot.EARLIEST_DEPARTURE,
            Slot.ARRIVAL_DEADLINE,
            Slot.MAX_STOPS,
        ):
            changes.append(SlotChange(slot=slot, operation=operation))
            continue
        index = role_to_index.get(role)
        allowed = _ALLOWED.get(slot)
        if index is None or index in used or (allowed is not None and candidates[index].value not in allowed):
            if ambiguous:
                changes.append(SlotChange(slot=slot, operation=SlotOp.AMBIGUOUS))
                continue
            missing.append(Unresolved(slot=slot, reason=UnresolvedReason.MISSING_CANDIDATE))
            continue
        used.add(index)
        candidate, candidate_heads = candidates[index], heads.candidates[index]
        value = candidate.value
        change_operation = SlotOp.SET if ambiguous and slot in (Slot.MAX_EXTRA_MINOR, Slot.PARTY_SIZE) else operation
        if slot in (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE):
            changes.append(
                SlotChange(
                    slot=slot,
                    operation=change_operation,
                    value=None if ambiguous else value,
                    comparison=None if ambiguous else _argmax(candidate_heads.comparison, Comparison.INCLUSIVE),
                    evidence=candidate.evidence,
                )
            )
        elif slot is Slot.MAX_EXTRA_MINOR:
            basis_total = sum(candidate_heads.basis.values())
            not_stated = max(0.0, 1.0 - basis_total)
            best_basis: Basis | None = (
                max(candidate_heads.basis, key=lambda basis: candidate_heads.basis[basis])
                if candidate_heads.basis
                else None
            )
            basis = (
                None if not candidate_heads.basis or not_stated >= max(candidate_heads.basis.values()) else best_basis
            )
            changes.append(
                SlotChange(slot=slot, operation=change_operation, value=value, basis=basis, evidence=candidate.evidence)
            )
        elif slot is Slot.PARTY_SIZE:
            changes.append(SlotChange(slot=slot, operation=change_operation, value=value, evidence=candidate.evidence))
        elif slot is Slot.MAX_STOPS:
            changes.append(
                SlotChange(
                    slot=slot,
                    operation=change_operation,
                    value=None if ambiguous else value,
                    evidence=candidate.evidence,
                )
            )
        else:
            changes.append(SlotChange(slot=slot, operation=change_operation, value=value, evidence=candidate.evidence))
    nonstop_op = operations[Slot.NONSTOP]
    if nonstop_op is SlotOp.CLEAR:
        changes.append(SlotChange(slot=Slot.NONSTOP, operation=SlotOp.CLEAR))
    elif nonstop_op in (SlotOp.SET, SlotOp.AMBIGUOUS):
        modality = _argmax(heads.nonstop_modality, Modality.SOFT)
        changes.append(SlotChange(slot=Slot.NONSTOP, operation=nonstop_op, value=True, modality=modality))
    option_index = role_to_index.get(Role.OPTION_REF)
    option_ref = str(candidates[option_index].value) if option_index is not None else None
    result = assemble(turn, intent, decision, option_ref, changes)
    return result.model_copy(update={"unresolved": result.unresolved + tuple(missing)})


def raw_confidence(heads: HeadOutputs) -> float:
    """Minimum top probability across decisions actually represented in the heads."""
    tops = [_top(heads.intent), _top(heads.decision)]
    tops.extend(_top(heads.slot_ops.get(slot, {})) for slot in Slot)
    for candidate in heads.candidates:
        tops.append(_top(candidate.role))
        predicted_role = _argmax(candidate.role, Role.NONE)
        if predicted_role in (Role.EARLIEST_DEPARTURE, Role.ARRIVAL_DEADLINE):
            tops.append(_top(candidate.comparison))
        if predicted_role is Role.MAX_EXTRA_MINOR:
            tops.append(max(_top(candidate.basis), max(0.0, 1.0 - sum(candidate.basis.values()))))
    nonstop_op = _argmax(heads.slot_ops.get(Slot.NONSTOP, {}), SlotOp.KEEP)
    if nonstop_op in (SlotOp.SET, SlotOp.AMBIGUOUS):
        tops.append(_top(heads.nonstop_modality))
    return min(tops, default=0.0)


def _top(scores: Mapping[T, float]) -> float:
    return max(scores.values(), default=0.0)
