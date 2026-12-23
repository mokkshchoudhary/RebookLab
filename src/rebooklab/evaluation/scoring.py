"""When a predicted turn or dialogue state counts as right."""

from __future__ import annotations

from rebooklab.contracts.dialogue import ChangeSet, Decision, DialogueState, Intent, SlotChange, TurnInput

# These intents steer the agent on their own. Whether a message was a request, a revision or a correction does not.
_STEERING = frozenset({Intent.WITHDRAW, Intent.HANDOFF, Intent.QUESTION})


def change_facts(change: SlotChange) -> tuple[object, ...]:
    """Everything a change says, without where in the sentence it was said."""
    return (change.slot, change.operation, change.value, change.comparison, change.basis, change.modality)


def changes_exact(gold: ChangeSet, predicted: ChangeSet) -> bool:
    return {change_facts(c) for c in gold.changes} == {change_facts(c) for c in predicted.changes} and {
        item.slot for item in gold.unresolved
    } == {item.slot for item in predicted.unresolved}


def decision_exact(gold: ChangeSet, predicted: ChangeSet, turn: TurnInput) -> bool:
    """Naming the active offer in an approval means the same as "yes". Naming any other option does not."""
    active = turn.active_quote.label if turn.active_quote else None

    def reference(changeset: ChangeSet) -> str | None:
        same = changeset.decision is Decision.APPROVE and changeset.option_ref == active
        return None if same else changeset.option_ref

    return gold.decision is predicted.decision and reference(gold) == reference(predicted)


def turn_exact(gold: ChangeSet, predicted: ChangeSet, turn: TurnInput) -> bool:
    """The whole change set is right: intent, decision with its option, every change and every open question.

    The order of changes and their evidence offsets do not matter here; evidence_exact scores the offsets.
    """
    return gold.intent is predicted.intent and decision_exact(gold, predicted, turn) and changes_exact(gold, predicted)


def same_effect(gold: ChangeSet, predicted: ChangeSet, turn: TurnInput) -> bool:
    """Weaker than turn_exact: the agent would act alike. Used to find the turn where an episode went wrong."""

    def steer(changeset: ChangeSet) -> Intent | None:
        return changeset.intent if changeset.intent in _STEERING else None

    return steer(gold) is steer(predicted) and decision_exact(gold, predicted, turn) and changes_exact(gold, predicted)


def state_exact(gold: DialogueState, predicted: DialogueState) -> bool:
    """Same slots, open questions and withdrawal. When something was said, and how often, does not matter."""

    def facts(state: DialogueState) -> tuple[object, ...]:
        return (
            {slot: value.model_dump(exclude={"turn_index"}) for slot, value in state.slots.items()},
            {(item.slot, item.reason) for item in state.unresolved},
            state.withdrawn,
        )

    return facts(gold) == facts(predicted)


def evidence_exact(gold: ChangeSet, predicted: ChangeSet) -> bool:
    """The value of each change was taken from the right characters. Cleared and nonstop slots carry no value."""

    def spans(changeset: ChangeSet) -> dict[object, tuple[int, int]]:
        return {c.slot: (c.evidence.start, c.evidence.end) for c in changeset.changes if c.evidence is not None}

    return spans(gold) == spans(predicted)
