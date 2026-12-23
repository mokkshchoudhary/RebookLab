from __future__ import annotations

import pytest

from rebooklab.contracts.dialogue import (
    AirportName,
    Basis,
    BookingFacts,
    CandidateHeads,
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
    SlotValue,
    TurnInput,
    Unresolved,
    UnresolvedReason,
)
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import assemble, decode, raw_confidence
from rebooklab.dialogue.state import apply_changes, initial_state, to_constraints

AIRPORTS = (AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken"))


def turn(text: str, *, question: Slot | None = None, party: int = 2, state=None) -> TurnInput:
    return TurnInput(
        utterance=text,
        booking=BookingFacts(origin="ALD", destination="BRK", party_size=party),
        airports=AIRPORTS,
        last_question=question,
        state=state or initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=party)),
    )


def values(text: str, kind: CandidateKind, *, question: Slot | None = None) -> list[tuple[str, str | int]]:
    return [
        (candidate.evidence.text, candidate.value)
        for candidate in generate_candidates(turn(text, question=question))
        if candidate.kind is kind
    ]


@pytest.mark.parametrize(
    "utterance,kind,expected",
    [
        ("by 6 pm", CandidateKind.TIME, [("6 pm", "18:00")]),
        ("6pm", CandidateKind.TIME, [("6pm", "18:00")]),
        ("at 6:30 p.m.", CandidateKind.TIME, [("6:30 p.m.", "18:30")]),
        ("by 5.30pm", CandidateKind.TIME, [("5.30pm", "17:30")]),
        ("after 18:00", CandidateKind.TIME, [("18:00", "18:00")]),
        ("by 1800", CandidateKind.TIME, [("1800", "18:00")]),
        ("noon", CandidateKind.TIME, [("noon", "12:00")]),
        ("midday", CandidateKind.TIME, [("midday", "12:00")]),
        ("half past five", CandidateKind.TIME, [("half past five", "17:30")]),
        ("quarter to six", CandidateKind.TIME, [("quarter to six", "17:45")]),
        ("five thirty", CandidateKind.TIME, [("five thirty", "17:30")]),
        ("six o'clock", CandidateKind.TIME, [("six o'clock", "18:00")]),
        ("6 in the evening", CandidateKind.TIME, [("6 in the evening", "18:00")]),
        ("6 in the morning", CandidateKind.TIME, [("6 in the morning", "06:00")]),
        ("before 6", CandidateKind.TIME, [("6", "18:00")]),
        ("by six", CandidateKind.TIME, [("six", "18:00")]),
        ("by 8", CandidateKind.TIME, [("8", "08:00")]),
        ("deadline is six", CandidateKind.TIME, []),
        ("25:00", CandidateKind.TIME, []),
        ("13 pm", CandidateKind.TIME, []),
        ("midnight", CandidateKind.TIME, []),
        ("£60", CandidateKind.AMOUNT, [("£60", 6000)]),
        ("£60.50", CandidateKind.AMOUNT, [("£60.50", 6050)]),
        ("£1,200", CandidateKind.AMOUNT, [("£1,200", 120000)]),
        ("60 pounds", CandidateKind.AMOUNT, [("60 pounds", 6000)]),
        ("60 quid", CandidateKind.AMOUNT, [("60 quid", 6000)]),
        ("GBP 60", CandidateKind.AMOUNT, [("GBP 60", 6000)]),
        ("sixty pounds", CandidateKind.AMOUNT, [("sixty pounds", 6000)]),
        ("a hundred pounds", CandidateKind.AMOUNT, [("a hundred pounds", 10000)]),
        ("45 each", CandidateKind.AMOUNT, [("45", 4500)]),
        ("45 altogether", CandidateKind.AMOUNT, [("45", 4500)]),
        ("not £60, £80", CandidateKind.AMOUNT, [("£60", 6000), ("£80", 8000)]),
        ("Flight 604 costs £50", CandidateKind.AMOUNT, [("£50", 5000)]),
        ("my age is 60", CandidateKind.AMOUNT, []),
        ("call me on 07700900123", CandidateKind.AMOUNT, []),
        ("Alder to Bracken", CandidateKind.LOCATION, [("Alder", "ALD"), ("Bracken", "BRK")]),
        ("ALD then BRK", CandidateKind.LOCATION, [("ALD", "ALD"), ("BRK", "BRK")]),
        ("Aldre", CandidateKind.LOCATION, [("Aldre", "ALD")]),
        ("Brakcen", CandidateKind.LOCATION, [("Brakcen", "BRK")]),
        ("two of us", CandidateKind.COUNT, [("two", 2)]),
        ("2 people", CandidateKind.COUNT, [("2", 2)]),
        ("three passengers", CandidateKind.COUNT, [("three", 3)]),
        ("both of us", CandidateKind.COUNT, [("both of us", 2)]),
        ("just me", CandidateKind.COUNT, [("just me", 1)]),
        ("me and my wife", CandidateKind.COUNT, [("me and my wife", 2)]),
        ("party of four", CandidateKind.COUNT, [("four", 4)]),
        ("one stop", CandidateKind.COUNT, [("one stop", 1)]),
        ("1 connection", CandidateKind.COUNT, [("1 connection", 1)]),
        ("a single change", CandidateKind.COUNT, [("single change", 1)]),
        ("no more than one stop", CandidateKind.COUNT, [("no more than one stop", 1)]),
        ("option D", CandidateKind.OPTION, [("D", "D")]),
        ("offer B", CandidateKind.OPTION, [("B", "B")]),
        ("the D one", CandidateKind.OPTION, [("D", "D")]),
        ("book D", CandidateKind.OPTION, [("D", "D")]),
        ("take D", CandidateKind.OPTION, [("D", "D")]),
        ("D", CandidateKind.OPTION, [("D", "D")]),
        ("A", CandidateKind.OPTION, []),
        ("I agree", CandidateKind.OPTION, []),
        ("tomorrow", CandidateKind.TIME, []),
        ("thanks, that helps", CandidateKind.AMOUNT, []),
    ],
)
def test_candidate_table(utterance, kind, expected):
    question = (
        Slot.MAX_EXTRA_MINOR if kind is CandidateKind.AMOUNT and utterance in {"45 each", "45 altogether"} else None
    )
    assert values(utterance, kind, question=question) == expected


def test_at_least_sixty_candidate_rows():
    assert len(test_candidate_table.pytestmark[0].args[1]) >= 60


@pytest.mark.parametrize(
    "utterance,kind,expected",
    [
        ("by 0600", CandidateKind.TIME, [("0600", "06:00")]),
        ("by 2359", CandidateKind.TIME, [("2359", "23:59")]),
        ("by 1260", CandidateKind.TIME, []),
        ("06:30", CandidateKind.TIME, [("06:30", "06:30")]),
        ("18:00", CandidateKind.TIME, [("18:00", "18:00")]),
        ("6:30", CandidateKind.TIME, [("6:30", "18:30")]),
        ("by quarter to one", CandidateKind.TIME, [("quarter to one", "12:45")]),
        ("by half past 5", CandidateKind.TIME, [("half past 5", "17:30")]),
        ("by quarter past six", CandidateKind.TIME, [("quarter past six", "18:15")]),
        ("by ten to six", CandidateKind.TIME, [("ten to six", "17:50")]),
        ("by twenty past five", CandidateKind.TIME, [("twenty past five", "17:20")]),
        ("by half five", CandidateKind.TIME, [("half five", "17:30")]),
        ("by six in the evening", CandidateKind.TIME, [("six in the evening", "18:00")]),
        ("by 6 o\u2019clock", CandidateKind.TIME, [("6 o\u2019clock", "18:00")]),
        ("by five forty-five", CandidateKind.TIME, [("five forty-five", "17:45")]),
        ("by 5:30 pm", CandidateKind.TIME, [("5:30 pm", "17:30")]),
        ("before about 6", CandidateKind.TIME, [("6", "18:00")]),
        ("by like six", CandidateKind.TIME, [("six", "18:00")]),
        ("by around 6", CandidateKind.TIME, [("6", "18:00")]),
        ("no later than 6", CandidateKind.TIME, [("6", "18:00")]),
        ("at the latest by 6", CandidateKind.TIME, [("6", "18:00")]),
        ("6 at the latest", CandidateKind.TIME, [("6 at the latest", "18:00")]),
        ("6 or earlier", CandidateKind.TIME, [("6 or earlier", "18:00")]),
        ("6 or later", CandidateKind.TIME, [("6 or later", "18:00")]),
        ("two hundred pounds", CandidateKind.AMOUNT, [("two hundred pounds", 20000)]),
        ("a hundred and twenty pounds", CandidateKind.AMOUNT, [("a hundred and twenty pounds", 12000)]),
        ("sixty quid", CandidateKind.AMOUNT, [("sixty quid", 6000)]),
        ("fifty quid", CandidateKind.AMOUNT, [("fifty quid", 5000)]),
        ("£60.5", CandidateKind.AMOUNT, [("£60.5", 6050)]),
        ("60 GBP", CandidateKind.AMOUNT, [("60 GBP", 6000)]),
        ("60 pounds 50", CandidateKind.AMOUNT, []),
        ("the connection", CandidateKind.COUNT, []),
        ("many stops", CandidateKind.COUNT, []),
        ("my change", CandidateKind.COUNT, []),
        ("a person", CandidateKind.COUNT, []),
        ("one person", CandidateKind.COUNT, [("one", 1)]),
        ("party of two", CandidateKind.COUNT, [("two", 2)]),
        ("the 2 of us", CandidateKind.COUNT, [("2", 2)]),
        ("me and my mum", CandidateKind.COUNT, [("me and my mum", 2)]),
        ("me and my friend", CandidateKind.COUNT, [("me and my friend", 2)]),
        ("me and my colleague", CandidateKind.COUNT, [("me and my colleague", 2)]),
        ("me and my daughter", CandidateKind.COUNT, [("me and my daughter", 2)]),
        ("me and my son", CandidateKind.COUNT, [("me and my son", 2)]),
        ("take a flight", CandidateKind.OPTION, []),
        ("book a seat", CandidateKind.OPTION, []),
        ("option d", CandidateKind.OPTION, [("d", "D")]),
        ("book d", CandidateKind.OPTION, []),
        ("book D", CandidateKind.OPTION, [("D", "D")]),
        ("take D", CandidateKind.OPTION, [("D", "D")]),
        ("go with D", CandidateKind.OPTION, [("D", "D")]),
        ("choose D", CandidateKind.OPTION, [("D", "D")]),
    ],
)
def test_reviewed_candidate_regressions(utterance, kind, expected):
    current = generate_candidates(
        turn(utterance, question=Slot.ARRIVAL_DEADLINE if kind is CandidateKind.TIME else None)
    )
    assert [(candidate.kind, candidate.evidence.text, candidate.value) for candidate in current] == [
        (kind, text, value) for text, value in expected
    ]


def test_airport_full_name_and_ambiguous_typo_and_longest_overlap():
    airports = (
        AirportName(id="NORTH", name="North Alder"),
        AirportName(id="SOUTH", name="North Alden"),
    )
    t = turn("North Alder", question=None).model_copy(update={"airports": airports})
    assert [(c.evidence.text, c.value) for c in generate_candidates(t)] == [("North Alder", "NORTH")]
    typo = turn("North Alde").model_copy(update={"airports": airports})
    assert [(c.evidence.text, c.value) for c in generate_candidates(typo)] == [
        ("North Alde", "NORTH"),
        ("North Alde", "SOUTH"),
    ]


def test_decoder_ambiguous_candidate_evidence_and_equivalence():
    t = turn("by 6", question=Slot.ARRIVAL_DEADLINE)
    candidates = generate_candidates(t)
    deadline_head = CandidateHeads(role={Role.ARRIVAL_DEADLINE: 0.9})
    ambiguous = decode(t, candidates, heads([deadline_head], ops={Slot.ARRIVAL_DEADLINE: {SlotOp.AMBIGUOUS: 0.9}}))
    assert ambiguous.change(Slot.ARRIVAL_DEADLINE).value is None
    assert ambiguous.change(Slot.ARRIVAL_DEADLINE).evidence.text == "6"

    amount_turn = turn("£80", question=Slot.MAX_EXTRA_MINOR)
    amount_candidates = generate_candidates(amount_turn)
    amount_head = CandidateHeads(role={Role.MAX_EXTRA_MINOR: 0.9})
    set_result = decode(
        amount_turn, amount_candidates, heads([amount_head], ops={Slot.MAX_EXTRA_MINOR: {SlotOp.SET: 1}})
    )
    ambiguous_result = decode(
        amount_turn, amount_candidates, heads([amount_head], ops={Slot.MAX_EXTRA_MINOR: {SlotOp.AMBIGUOUS: 1}})
    )
    assert set_result.change(Slot.MAX_EXTRA_MINOR) == ambiguous_result.change(Slot.MAX_EXTRA_MINOR)
    assert ambiguous_result.change(Slot.MAX_EXTRA_MINOR).operation is SlotOp.AMBIGUOUS


def test_ambiguous_party_candidate_is_assembled_through_mismatch_guard():
    t = turn("party of three", party=2)
    candidates = generate_candidates(t)
    candidate_head = CandidateHeads(role={Role.PARTY_SIZE: 0.9})
    result = decode(t, candidates, heads([candidate_head], ops={Slot.PARTY_SIZE: {SlotOp.AMBIGUOUS: 1}}))
    assert result.change(Slot.PARTY_SIZE).value == 3
    assert result.unresolved[0].reason is UnresolvedReason.PARTY_MISMATCH


@pytest.mark.parametrize(
    "first,second,changed",
    [
        (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE),
        (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE, Slot.ARRIVAL_DEADLINE),
        (Slot.ORIGIN, Slot.DESTINATION, Slot.ORIGIN),
        (Slot.ORIGIN, Slot.DESTINATION, Slot.DESTINATION),
    ],
)
def test_state_contradiction_clears_when_changed_slot_repairs_it(first, second, changed):
    state = initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=2))
    if first in (Slot.ORIGIN, Slot.DESTINATION):
        initial = ChangeSet(
            intent=Intent.REVISE, changes=(SlotChange(slot=Slot.ORIGIN, operation=SlotOp.SET, value="BRK"),)
        )
    else:
        initial = ChangeSet(
            intent=Intent.REVISE,
            changes=(
                SlotChange(
                    slot=Slot.EARLIEST_DEPARTURE, operation=SlotOp.SET, value="18:00", comparison=Comparison.INCLUSIVE
                ),
                SlotChange(
                    slot=Slot.ARRIVAL_DEADLINE, operation=SlotOp.SET, value="17:00", comparison=Comparison.INCLUSIVE
                ),
            ),
        )
    state, _ = apply_changes(state, initial, 0)
    assert any(item.reason is UnresolvedReason.CONTRADICTION for item in state.unresolved)
    if first in (Slot.ORIGIN, Slot.DESTINATION):
        fix = SlotChange(slot=changed, operation=SlotOp.SET, value="ALD")
    elif changed is Slot.EARLIEST_DEPARTURE:
        fix = SlotChange(slot=changed, operation=SlotOp.SET, value="16:00", comparison=Comparison.INCLUSIVE)
    else:
        fix = SlotChange(slot=changed, operation=SlotOp.SET, value="20:00", comparison=Comparison.INCLUSIVE)
    state, _ = apply_changes(state, ChangeSet(intent=Intent.REVISE, changes=(fix,)), 1)
    assert not any(item.reason is UnresolvedReason.CONTRADICTION for item in state.unresolved)


def test_candidates_order_offsets_and_pending_basis():
    state = initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=2))
    state = state.model_copy(update={"slots": {**state.slots, Slot.MAX_EXTRA_MINOR: SlotValue(value=6000, basis=None)}})
    result = generate_candidates(turn("by 5:30, altogether", state=state))
    assert [(c.evidence.start, c.evidence.end, c.kind) for c in result] == sorted(
        (c.evidence.start, c.evidence.end, c.kind) for c in result
    )
    basis = next(c for c in result if c.evidence.text == "altogether")
    assert basis.kind is CandidateKind.AMOUNT and basis.value == 6000


def test_assemble_guards_and_order():
    two = turn("x", party=2)
    result = assemble(
        two,
        Intent.REVISE,
        Decision.NONE,
        None,
        [
            SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.SET, value=8000),
            SlotChange(slot=Slot.PARTY_SIZE, operation=SlotOp.SET, value=3),
            SlotChange(slot=Slot.ORIGIN, operation=SlotOp.CLEAR),
            SlotChange(slot=Slot.DESTINATION, operation=SlotOp.AMBIGUOUS),
        ],
    )
    assert [item.slot for item in result.changes] == [
        Slot.ORIGIN,
        Slot.DESTINATION,
        Slot.PARTY_SIZE,
        Slot.MAX_EXTRA_MINOR,
    ]
    assert [item.reason for item in result.unresolved] == [
        UnresolvedReason.CONTRADICTION,
        UnresolvedReason.AMBIGUOUS_VALUE,
        UnresolvedReason.PARTY_MISMATCH,
        UnresolvedReason.AMBIGUOUS_BASIS,
    ]
    one = assemble(
        turn("x", party=1),
        Intent.REQUEST,
        Decision.NONE,
        None,
        [SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.SET, value=5000)],
    )
    assert one.changes[0].basis is Basis.PARTY and not one.unresolved


def heads(candidates=(), *, intent=Intent.REQUEST, decision=Decision.NONE, ops=None, modality=None):
    return HeadOutputs(
        intent={intent: 0.9},
        decision={decision: 0.9},
        slot_ops=ops or {},
        nonstop_modality=modality or {Modality.SOFT: 0.9},
        candidates=tuple(candidates),
    )


def test_decode_missing_candidates_competition_and_tie_later():
    t = turn("by 5 or by 6")
    candidates = generate_candidates(t)
    candidate_heads = (
        CandidateHeads(role={Role.ARRIVAL_DEADLINE: 0.8, Role.NONE: 0.1}, comparison={Comparison.EXCLUSIVE: 0.8}),
        CandidateHeads(role={Role.ARRIVAL_DEADLINE: 0.8, Role.NONE: 0.1}, comparison={Comparison.INCLUSIVE: 0.8}),
    )
    decoded = decode(t, candidates, heads(candidate_heads, ops={Slot.ARRIVAL_DEADLINE: {SlotOp.SET: 0.9}}))
    assert decoded.change(Slot.ARRIVAL_DEADLINE).value == "18:00"
    assert decoded.change(Slot.ARRIVAL_DEADLINE).comparison is Comparison.INCLUSIVE
    missing = decode(t, (), heads(ops={Slot.ARRIVAL_DEADLINE: {SlotOp.SET: 0.9}}))
    assert missing.unresolved[0].reason is UnresolvedReason.MISSING_CANDIDATE
    assert missing.unresolved[0].slot is Slot.ARRIVAL_DEADLINE


def test_raw_confidence_is_minimum_head_top():
    candidate_head = CandidateHeads(role={Role.NONE: 0.7, Role.ARRIVAL_DEADLINE: 0.3})
    operations = {slot: {SlotOp.KEEP: 0.9} for slot in Slot}
    assert raw_confidence(heads([candidate_head], ops=operations)) == pytest.approx(0.7)


def test_decoder_enum_ties_follow_declaration_order():
    decoded = decode(
        turn("hello"),
        (),
        HeadOutputs(
            intent={Intent.REVISE: 0.5, Intent.REQUEST: 0.5},
            decision={Decision.NONE: 1.0},
            slot_ops={},
            nonstop_modality={Modality.SOFT: 1.0},
            candidates=(),
        ),
    )
    assert decoded.intent is Intent.REQUEST


def test_decoder_ambiguous_operation_does_not_require_a_candidate():
    decoded = decode(
        turn("I am unsure"),
        (),
        heads(ops={Slot.ARRIVAL_DEADLINE: {SlotOp.AMBIGUOUS: 0.9}}),
    )
    assert decoded.change(Slot.ARRIVAL_DEADLINE).operation is SlotOp.AMBIGUOUS
    assert decoded.unresolved[0].reason is UnresolvedReason.AMBIGUOUS_VALUE


def test_three_demo_turn_state_transitions_and_reconfirmation_pending_basis():
    facts = BookingFacts(origin="ALD", destination="BRK", party_size=2)
    state = initial_state(facts)
    first = ChangeSet(
        intent=Intent.REQUEST,
        changes=(
            SlotChange(
                slot=Slot.ARRIVAL_DEADLINE, operation=SlotOp.SET, value="18:00", comparison=Comparison.INCLUSIVE
            ),
            SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.SET, value=6000, basis=Basis.PARTY),
            SlotChange(slot=Slot.NONSTOP, operation=SlotOp.SET, value=True, modality=Modality.SOFT),
        ),
    )
    state, _ = apply_changes(state, first, 0)
    second = ChangeSet(
        intent=Intent.REVISE,
        changes=(
            SlotChange(
                slot=Slot.ARRIVAL_DEADLINE,
                operation=SlotOp.SET,
                value="17:30",
                comparison=Comparison.INCLUSIVE,
            ),
            SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.SET, value=8000, basis=Basis.PARTY),
        ),
    )
    state, diffs = apply_changes(state, second, 1)
    assert state.slots[Slot.ARRIVAL_DEADLINE].value == "17:30"
    assert state.slots[Slot.NONSTOP].modality is Modality.SOFT
    assert {diff.slot for diff in diffs if diff.changed} == {Slot.ARRIVAL_DEADLINE, Slot.MAX_EXTRA_MINOR}
    assert state.revision == 2
    basis_unknown = ChangeSet(
        intent=Intent.REVISE, changes=(SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.AMBIGUOUS, value=8000),)
    )
    state, _ = apply_changes(state, basis_unknown, 2)
    with pytest.raises(ValueError, match="basis"):
        to_constraints(state)
    pending_turn = turn("altogether", state=state)
    assert generate_candidates(pending_turn)[0].value == 8000
    assert any(c.evidence.text == "altogether" for c in generate_candidates(pending_turn))
    yes = ChangeSet(intent=Intent.CONFIRM, decision=Decision.APPROVE)
    state, _ = apply_changes(state, yes, 3)
    assert state.slots[Slot.MAX_EXTRA_MINOR].basis is None


def test_empty_changes_are_identity_and_revision_monotonic():
    state = initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=2))
    for index, changeset in enumerate(
        [ChangeSet(intent=Intent.OTHER), ChangeSet(intent=Intent.REVISE), ChangeSet(intent=Intent.REQUEST)]
    ):
        previous = state
        state, diffs = apply_changes(state, changeset, index)
        assert state.slots == previous.slots
        assert state.revision == previous.revision
        assert not any(diff.changed for diff in diffs)


def test_unresolved_persists_until_slot_revisited_and_turnwide_is_ephemeral():
    state = initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=2))
    unresolved = ChangeSet(
        intent=Intent.AMBIGUOUS,
        unresolved=(
            Unresolved(slot=Slot.ARRIVAL_DEADLINE, reason=UnresolvedReason.MISSING_CANDIDATE),
            Unresolved(slot=None, reason=UnresolvedReason.AMBIGUOUS_VALUE),
        ),
    )
    state, _ = apply_changes(state, unresolved, 0)
    assert len(state.unresolved) == 1 and state.unresolved[0].slot is Slot.ARRIVAL_DEADLINE
    state, _ = apply_changes(state, ChangeSet(intent=Intent.OTHER), 1)
    assert len(state.unresolved) == 1
    resolved = ChangeSet(
        intent=Intent.REVISE,
        changes=(
            SlotChange(
                slot=Slot.ARRIVAL_DEADLINE, operation=SlotOp.SET, value="17:30", comparison=Comparison.INCLUSIVE
            ),
        ),
    )
    state, _ = apply_changes(state, resolved, 2)
    assert not state.unresolved


def test_nonstop_clear_and_new_max_stops_rules_update_state_and_constraints():
    state = initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=2))
    state, _ = apply_changes(
        state,
        ChangeSet(
            intent=Intent.REVISE,
            changes=(
                SlotChange(slot=Slot.NONSTOP, operation=SlotOp.SET, value=True, modality=Modality.HARD),
                SlotChange(slot=Slot.MAX_STOPS, operation=SlotOp.SET, value=0),
            ),
        ),
        0,
    )
    state, diffs = apply_changes(
        state,
        ChangeSet(
            intent=Intent.REVISE,
            changes=(SlotChange(slot=Slot.NONSTOP, operation=SlotOp.CLEAR),),
        ),
        1,
    )
    assert Slot.NONSTOP not in state.slots and Slot.MAX_STOPS not in state.slots
    assert {diff.slot for diff in diffs if diff.changed} == {Slot.NONSTOP, Slot.MAX_STOPS}
    assert state.revision == 2
    state, _ = apply_changes(
        state,
        ChangeSet(
            intent=Intent.REVISE,
            changes=(
                SlotChange(slot=Slot.NONSTOP, operation=SlotOp.SET, value=True, modality=Modality.HARD),
                SlotChange(slot=Slot.MAX_STOPS, operation=SlotOp.SET, value=1),
            ),
        ),
        2,
    )
    assert Slot.NONSTOP not in state.slots
    assert to_constraints(state).max_stops == 1


def test_constraint_conversion_preserves_comparison_and_scales_person_budget():
    state = initial_state(BookingFacts(origin="ALD", destination="BRK", party_size=2))
    state, _ = apply_changes(
        state,
        ChangeSet(
            intent=Intent.REQUEST,
            changes=(
                SlotChange(
                    slot=Slot.EARLIEST_DEPARTURE,
                    operation=SlotOp.SET,
                    value="09:00",
                    comparison=Comparison.EXCLUSIVE,
                ),
                SlotChange(
                    slot=Slot.ARRIVAL_DEADLINE,
                    operation=SlotOp.SET,
                    value="18:00",
                    comparison=Comparison.INCLUSIVE,
                ),
                SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.SET, value=2500, basis=Basis.PERSON),
                SlotChange(slot=Slot.NONSTOP, operation=SlotOp.SET, value=True, modality=Modality.SOFT),
            ),
        ),
        0,
    )
    constraints = to_constraints(state)
    assert constraints.earliest_departure == 540 and not constraints.departure_inclusive
    assert constraints.latest_arrival == 1080 and constraints.arrival_inclusive
    assert constraints.max_total_extra_minor == 5000 and constraints.prefer_nonstop
