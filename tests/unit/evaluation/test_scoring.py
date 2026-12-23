import pytest

from rebooklab.contracts.dialogue import (
    ChangeSet,
    Comparison,
    Decision,
    Evidence,
    Intent,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
    Unresolved,
    UnresolvedReason,
)
from rebooklab.contracts.scenario import DialogueRecord, Split
from rebooklab.data.generate import build_group
from rebooklab.evaluation.scoring import evidence_exact, same_effect, state_exact, turn_exact

DEADLINE = SlotChange(
    slot=Slot.ARRIVAL_DEADLINE,
    operation=SlotOp.SET,
    value="17:30",
    comparison=Comparison.INCLUSIVE,
    evidence=Evidence(start=9, end=13, text="5:30"),
)
BUDGET = SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.SET, value=8000)


@pytest.fixture(scope="module")
def record() -> DialogueRecord:
    return build_group(8, Split.VALIDATION, 0)[0][0]


@pytest.fixture(scope="module")
def offered(record: DialogueRecord) -> TurnInput:
    return next(turn.input for turn in record.turns if turn.input.active_quote is not None)


def test_order_and_evidence_do_not_change_exactness(offered: TurnInput) -> None:
    gold = ChangeSet(intent=Intent.REVISE, changes=(DEADLINE, BUDGET))
    moved = DEADLINE.model_copy(update={"evidence": Evidence(start=10, end=14, text="5:30")})
    predicted = ChangeSet(intent=Intent.REVISE, changes=(BUDGET, moved))
    assert turn_exact(gold, predicted, offered)
    assert not evidence_exact(gold, predicted)


@pytest.mark.parametrize(
    "update",
    [
        {"changes": (BUDGET,)},
        {"changes": (DEADLINE.model_copy(update={"comparison": Comparison.EXCLUSIVE}), BUDGET)},
        {"unresolved": (Unresolved(slot=Slot.MAX_EXTRA_MINOR, reason=UnresolvedReason.AMBIGUOUS_BASIS),)},
        {"decision": Decision.APPROVE},
    ],
)
def test_any_difference_in_meaning_is_wrong(offered: TurnInput, update: dict[str, object]) -> None:
    gold = ChangeSet(intent=Intent.REVISE, changes=(DEADLINE, BUDGET))
    assert not turn_exact(gold, gold.model_copy(update=update), offered)


def test_approving_by_name_equals_yes_only_for_the_active_offer(offered: TurnInput) -> None:
    assert offered.active_quote is not None
    yes = ChangeSet(intent=Intent.CONFIRM, decision=Decision.APPROVE)
    named = yes.model_copy(update={"option_ref": offered.active_quote.label})
    other = yes.model_copy(update={"option_ref": "Z"})
    assert turn_exact(yes, named, offered)
    assert not turn_exact(yes, other, offered)


def test_same_effect_forgives_only_the_kind_of_change(offered: TurnInput) -> None:
    revise = ChangeSet(intent=Intent.REVISE, changes=(DEADLINE,))
    assert same_effect(revise, revise.model_copy(update={"intent": Intent.CORRECT}), offered)
    assert not turn_exact(revise, revise.model_copy(update={"intent": Intent.CORRECT}), offered)
    leaving = ChangeSet(intent=Intent.WITHDRAW)
    assert not same_effect(leaving, ChangeSet(intent=Intent.OTHER), offered)


def test_state_comparison_ignores_when_things_were_said(record: DialogueRecord) -> None:
    state = record.turns[0].gold_state_after
    later = {slot: value.model_copy(update={"turn_index": 9}) for slot, value in state.slots.items()}
    assert state_exact(state, state.model_copy(update={"slots": later, "revision": 7}))
    assert not state_exact(state, state.model_copy(update={"withdrawn": True}))
