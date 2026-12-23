import pytest

from rebooklab.contracts.dialogue import (
    BookingFacts,
    CandidateHeads,
    Decision,
    HeadOutputs,
    Intent,
    Modality,
    Role,
    Slot,
    SlotOp,
    TurnInput,
    UnresolvedReason,
)
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import decode


@pytest.mark.parametrize(("slot", "role"), [(Slot.MAX_STOPS, Role.MAX_STOPS), (Slot.PARTY_SIZE, Role.PARTY_SIZE)])
def test_a_count_that_cannot_fill_the_slot_is_unresolved_not_a_crash(slot: Slot, role: Role) -> None:
    text = "there are three of us" if slot is Slot.MAX_STOPS else "no changes please"
    turn = TurnInput(utterance=text, booking=BookingFacts(origin="x", destination="y", party_size=3), airports=())
    candidates = generate_candidates(turn)
    assert candidates
    heads = HeadOutputs(
        intent={Intent.REQUEST: 1.0},
        decision={Decision.NONE: 1.0},
        slot_ops={slot: {SlotOp.SET: 1.0}},
        nonstop_modality={Modality.SOFT: 1.0},
        candidates=tuple(CandidateHeads(role={role: 1.0}) for _ in candidates),
    )
    result = decode(turn, candidates, heads)
    assert result.changes == ()
    assert [(item.slot, item.reason) for item in result.unresolved] == [(slot, UnresolvedReason.MISSING_CANDIDATE)]
