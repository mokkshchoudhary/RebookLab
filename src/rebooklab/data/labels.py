"""Gold labels from the passenger's meaning and the renderer's character spans. No predictor is involved."""

from __future__ import annotations

from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    Candidate,
    CandidateKind,
    ChangeSet,
    Evidence,
    HeadOutputs,
    Modality,
    Role,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
)
from rebooklab.contracts.scenario import CandidateLabel
from rebooklab.data.phrasing import Act, Rendered
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import assemble

ROLE_OF_SLOT = {
    Slot.ORIGIN: Role.ORIGIN,
    Slot.DESTINATION: Role.DESTINATION,
    Slot.PARTY_SIZE: Role.PARTY_SIZE,
    Slot.EARLIEST_DEPARTURE: Role.EARLIEST_DEPARTURE,
    Slot.ARRIVAL_DEADLINE: Role.ARRIVAL_DEADLINE,
    Slot.MAX_EXTRA_MINOR: Role.MAX_EXTRA_MINOR,
    Slot.MAX_STOPS: Role.MAX_STOPS,
}


def _overlap(a: Evidence, b: Evidence) -> bool:
    return a.start < b.end and b.start < a.end


def _fits(candidate: Candidate, change: SlotChange) -> bool:
    return ROLE_OF_SLOT[change.slot] in ROLES_BY_KIND[candidate.kind] and candidate.value == change.value


def gold_changeset(turn: TurnInput, act: Act, rendered: Rendered) -> ChangeSet:
    """The change set this utterance means, with evidence on the shared candidate spans where they exist."""
    turn = turn.model_copy(update={"utterance": rendered.utterance})
    candidates = generate_candidates(turn)
    changes: list[SlotChange] = []
    for change in act.changes:
        span = rendered.evidence.get(change.slot)
        if span is not None and change.slot in ROLE_OF_SLOT:
            matches = (c.evidence for c in candidates if _fits(c, change) and _overlap(c.evidence, span))
            span = next(matches, span)
        changes.append(change.model_copy(update={"evidence": span}))
    named = act.option_ref if rendered.option_evidence else None
    return assemble(turn, act.intent, act.decision, named, changes)


def label_candidates(
    turn: TurnInput, gold: ChangeSet, rendered: Rendered
) -> tuple[tuple[CandidateLabel, ...], tuple[str, ...]]:
    """One role per shared candidate, plus the slots whose value the candidate generator missed.

    A value repeated in one message ("by 5:30; it should read 5:30, not 6") gets its role on every mention outside the
    negated and irrelevant parts.
    """
    candidates = generate_candidates(turn)
    unrelated = (*rendered.negated_spans.values(), *rendered.distractor_spans)
    valued = [c for c in gold.changes if c.value is not None and c.slot in ROLE_OF_SLOT]
    owner: dict[int, SlotChange] = {}
    for index, candidate in enumerate(candidates):
        fitting = [change for change in valued if _fits(candidate, change)]
        exact = [change for change in fitting if change.evidence == candidate.evidence]
        if exact:
            owner[index] = exact[0]
        elif len(fitting) == 1 and not any(_overlap(candidate.evidence, span) for span in unrelated):
            owner[index] = fitting[0]
    labels = [
        CandidateLabel(
            role=ROLE_OF_SLOT[owner[index].slot],
            comparison=owner[index].comparison,
            basis=owner[index].basis,
        )
        if index in owner
        else CandidateLabel(role=Role.NONE)
        for index in range(len(candidates))
    ]
    found = {change.slot for change in owner.values()}
    missing = [change.slot.value for change in valued if change.slot not in found]
    if gold.option_ref is not None:
        named = [i for i, c in enumerate(candidates) if c.kind is CandidateKind.OPTION and c.value == gold.option_ref]
        for index in named:
            labels[index] = CandidateLabel(role=Role.OPTION_REF)
        if not named:
            missing.append(Role.OPTION_REF.value)
    return tuple(labels), tuple(missing)


def one_hot_heads(gold: ChangeSet, labels: tuple[CandidateLabel, ...]) -> HeadOutputs:
    """What a perfect predictor would output for these labels."""
    operations = {slot: {SlotOp.KEEP: 1.0} for slot in Slot}
    operations.update({change.slot: {change.operation: 1.0} for change in gold.changes})
    modality = next((change.modality for change in gold.changes if change.modality), Modality.SOFT)
    return HeadOutputs.model_validate(
        {
            "intent": {gold.intent: 1.0},
            "decision": {gold.decision: 1.0},
            "slot_ops": operations,
            "nonstop_modality": {modality: 1.0},
            "candidates": [
                {
                    "role": {label.role: 1.0},
                    "comparison": {label.comparison: 1.0} if label.comparison else {},
                    "basis": {label.basis: 1.0} if label.basis else {},
                }
                for label in labels
            ],
        }
    )
