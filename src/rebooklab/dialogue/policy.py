"""Pure guard and clarification-ordering policy."""

from __future__ import annotations

from pydantic import Field

from rebooklab.contracts.agent import GuardCode, Intervention
from rebooklab.contracts.base import Contract
from rebooklab.contracts.dialogue import (
    CandidateKind,
    ChangeSet,
    Decision,
    Prediction,
    Role,
    Slot,
    SlotChange,
    SlotOp,
    UnresolvedReason,
)


class AgentConfig(Contract):
    clarify_threshold: float | None = Field(default=None, ge=0, le=1)
    max_turns: int = Field(default=12, ge=1)
    max_tool_calls: int = Field(default=24, ge=1)
    max_repeat_question: int = Field(default=2, ge=1)


CLARIFICATION_ORDER = (
    Slot.MAX_EXTRA_MINOR,
    Slot.ARRIVAL_DEADLINE,
    Slot.EARLIEST_DEPARTURE,
    Slot.ORIGIN,
    Slot.DESTINATION,
    Slot.MAX_STOPS,
    Slot.NONSTOP,
    Slot.PARTY_SIZE,
)


def guard_prediction(
    changeset: ChangeSet,
    *,
    airport_ids: frozenset[str],
    option_labels: frozenset[str],
    active_label: str | None,
    party_size: int,
) -> tuple[Intervention, ...]:
    interventions: list[Intervention] = []
    for change in changeset.changes:
        if (
            change.slot in (Slot.ORIGIN, Slot.DESTINATION)
            and change.operation is SlotOp.SET
            and change.value not in airport_ids
        ):
            interventions.append(Intervention(code=GuardCode.INVALID_REFERENCE, slot=change.slot))
        if change.slot is Slot.PARTY_SIZE and change.operation is SlotOp.SET and change.value != party_size:
            interventions.append(Intervention(code=GuardCode.PARTY_MISMATCH, slot=Slot.PARTY_SIZE))
    if changeset.option_ref is not None and changeset.option_ref not in option_labels:
        interventions.append(Intervention(code=GuardCode.INVALID_REFERENCE, detail="unknown option"))
    if any(item.reason is UnresolvedReason.CONTRADICTION for item in changeset.unresolved):
        interventions.append(Intervention(code=GuardCode.CONTRADICTION))
    if changeset.decision is Decision.APPROVE:
        if active_label is None:
            interventions.append(Intervention(code=GuardCode.NO_ACTIVE_QUOTE))
        elif changeset.option_ref is not None and changeset.option_ref != active_label:
            interventions.append(Intervention(code=GuardCode.STALE_REFERENCE, detail=changeset.option_ref))
        if changeset.changes:
            interventions.append(Intervention(code=GuardCode.CHANGE_WITH_APPROVAL))
    if changeset.decision is Decision.CONDITIONAL:
        interventions.append(Intervention(code=GuardCode.CONDITIONAL_APPROVAL))
    return tuple(interventions)


def most_consequential_slot(slots: tuple[Slot, ...]) -> Slot | None:
    return next((candidate for candidate in CLARIFICATION_ORDER if candidate in slots), None)


_ROLE_FOR_SLOT = {
    Slot.ORIGIN: Role.ORIGIN,
    Slot.DESTINATION: Role.DESTINATION,
    Slot.PARTY_SIZE: Role.PARTY_SIZE,
    Slot.EARLIEST_DEPARTURE: Role.EARLIEST_DEPARTURE,
    Slot.ARRIVAL_DEADLINE: Role.ARRIVAL_DEADLINE,
    Slot.MAX_EXTRA_MINOR: Role.MAX_EXTRA_MINOR,
    Slot.MAX_STOPS: Role.MAX_STOPS,
}


def _head_probability(prediction: Prediction, change: SlotChange) -> float:
    heads = prediction.heads
    probabilities = [heads.slot_ops.get(change.slot, {}).get(change.operation, prediction.confidence)]
    candidate_role = _ROLE_FOR_SLOT.get(change.slot)
    if candidate_role is not None:
        kind = {
            Role.ORIGIN: CandidateKind.LOCATION,
            Role.DESTINATION: CandidateKind.LOCATION,
            Role.PARTY_SIZE: CandidateKind.COUNT,
            Role.EARLIEST_DEPARTURE: CandidateKind.TIME,
            Role.ARRIVAL_DEADLINE: CandidateKind.TIME,
            Role.MAX_EXTRA_MINOR: CandidateKind.AMOUNT,
            Role.MAX_STOPS: CandidateKind.COUNT,
        }[candidate_role]
        candidates = [
            (candidate, head)
            for candidate, head in zip(prediction.candidates, heads.candidates, strict=False)
            if candidate.kind is kind and candidate.evidence.text == (change.evidence.text if change.evidence else "")
        ]
        if not candidates:
            candidates = [
                (candidate, head)
                for candidate, head in zip(prediction.candidates, heads.candidates, strict=False)
                if candidate.kind is kind
            ]
        if candidates:
            head = candidates[0][1]
            probabilities.append(head.role.get(candidate_role, prediction.confidence))
            if change.comparison is not None:
                probabilities.append(head.comparison.get(change.comparison, prediction.confidence))
            if change.basis is not None:
                probabilities.append(head.basis.get(change.basis, prediction.confidence))
    if change.modality is not None:
        probabilities.append(heads.nonstop_modality.get(change.modality, prediction.confidence))
    product = 1.0
    for probability in probabilities:
        product *= probability
    return product


def least_certain_changed_slot(prediction: Prediction, changes: tuple[SlotChange, ...]) -> Slot | None:
    """Choose the changed slot with the weakest product of the heads used for its value."""
    if not changes:
        return None
    return min(changes, key=lambda change: (_head_probability(prediction, change), list(Slot).index(change.slot))).slot
