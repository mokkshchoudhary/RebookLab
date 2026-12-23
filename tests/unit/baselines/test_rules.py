"""Author-written rule regression table; these cases are not human benchmark data."""

from __future__ import annotations

import pytest

from rebooklab.baselines.rules import RulesPredictor
from rebooklab.contracts.dialogue import (
    AirportName,
    BookingFacts,
    Comparison,
    Decision,
    DialogueState,
    HistoryTurn,
    Intent,
    QuoteSummary,
    Slot,
    SlotOp,
    Speaker,
    TurnInput,
)


def turn(
    utterance: str,
    *,
    history: tuple = (),
    last_question: Slot | None = None,
    quote: bool = False,
) -> TurnInput:
    return TurnInput(
        utterance=utterance,
        history=history,
        last_question=last_question,
        state=DialogueState(revision=1 if history else 0),
        booking=BookingFacts(origin="ALD", destination="BRK", party_size=2),
        active_quote=(
            QuoteSummary(label="B", total_extra_minor=4000, party_size=2, departs=600, arrives=1060, stops=1)
            if quote
            else None
        ),
        airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
    )


# Expected ChangeSets are expressed as intent/decision plus the exact changes
# relevant to the utterance. The many natural variants keep the ordered rules
# auditable without coupling this baseline to generated training data.
CASES: list[tuple[str, Intent, Decision, Slot | None, object | None, SlotOp | None, Comparison | None]] = [
    (
        "We're leaving Alder for Bracken by 6 pm",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "We depart out of Alder and need to get to Bracken before 5:30",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:30",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "Leaving Alder, reach Bracken no later than 18:15",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:15",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "Departing from Alder, arrive at Bracken at 6 pm",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "I need to be there by 17:00",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "We must land before 19:00",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "19:00",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "Our latest arrival is 16:20",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "16:20",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "Get us there earlier than 5 pm",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:00",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "Until 6 is okay for arrival",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "No later than 17:45 is essential",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:45",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "We can leave after 09:30",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "09:30",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "Earliest departure from Alder is 10:00",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "10:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "Do not leave before 08:15",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "08:15",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "We leave later than 11:00",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "11:00",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "From 09:00 onwards",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "09:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    ("I can spend 60 pounds extra", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 6000, SlotOp.AMBIGUOUS, None),
    ("Our budget is 45 pounds each", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 4500, SlotOp.SET, None),
    ("Allow 45 pounds per person", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 4500, SlotOp.SET, None),
    (
        "The maximum extra is 80 pounds altogether",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        8000,
        SlotOp.SET,
        None,
    ),
    ("We can afford 70 quid in total", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 7000, SlotOp.SET, None),
    ("Stretch to 55 pounds for both", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 5500, SlotOp.SET, None),
    ("Up to 30 pounds between us", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 3000, SlotOp.SET, None),
    ("25 pounds all in is my limit", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 2500, SlotOp.SET, None),
    (
        "We paid 200 pounds last time, but can spend 40 pounds for both",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        4000,
        SlotOp.SET,
        None,
    ),
    (
        "The taxi cost 20 pounds; budget another 50 pounds for both",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        5000,
        SlotOp.SET,
        None,
    ),
    (
        "Hotel was 100 pounds, I can add 35 pounds for both",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        3500,
        SlotOp.SET,
        None,
    ),
    (
        "A refund of 20 pounds came through; max spend 45 pounds total",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        4500,
        SlotOp.SET,
        None,
    ),
    (
        "My ticket already cost 90 pounds; extra budget 30 pounds total",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        3000,
        SlotOp.SET,
        None,
    ),
    ("We are a party of two", Intent.REQUEST, Decision.NONE, Slot.PARTY_SIZE, 2, SlotOp.SET, None),
    ("Three passengers need to travel", Intent.REQUEST, Decision.NONE, Slot.PARTY_SIZE, 3, SlotOp.AMBIGUOUS, None),
    ("A single stop is acceptable", Intent.REQUEST, Decision.NONE, Slot.MAX_STOPS, 1, SlotOp.SET, None),
    ("No more than one connection", Intent.REQUEST, Decision.NONE, Slot.MAX_STOPS, 1, SlotOp.SET, None),
    ("Direct only, please", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("It must be nonstop", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("The flight has to be direct", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("No stops is non-negotiable", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("I'd prefer nonstop if possible", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("Ideally a direct service", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("A nonstop would be nice", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("I'd rather fly direct", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("I don't mind changing", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, None, SlotOp.CLEAR, None),
    ("Direct doesn't matter any more", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, None, SlotOp.CLEAR, None),
    ("Stops are fine now", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, None, SlotOp.CLEAR, None),
    ("Changes are fine; any route works", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, None, SlotOp.CLEAR, None),
    ("Money is no object", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, None, SlotOp.CLEAR, None),
    ("There is no budget limit", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, None, SlotOp.CLEAR, None),
    ("Forget the deadline", Intent.REQUEST, Decision.NONE, Slot.ARRIVAL_DEADLINE, None, SlotOp.CLEAR, None),
    ("Any time is fine", Intent.REQUEST, Decision.NONE, Slot.ARRIVAL_DEADLINE, None, SlotOp.CLEAR, None),
    (
        "Budget is not 60 pounds, 80 pounds total",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        8000,
        SlotOp.SET,
        None,
    ),
    ("No, I said Bracken", Intent.CORRECT, Decision.NONE, Slot.DESTINATION, "BRK", SlotOp.SET, None),
    (
        "Instead of 6 make it 7 pm",
        Intent.CORRECT,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "19:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        ("Actually we need to be there by 5:30 pm. I can stretch to 80 pounds total. Everything else stays the same."),
        Intent.REVISE,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:30",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    ("From Alder to Bracken", Intent.REQUEST, Decision.NONE, Slot.ORIGIN, "ALD", SlotOp.SET, None),
    ("Into Bracken by six", Intent.REQUEST, Decision.NONE, Slot.DESTINATION, "BRK", SlotOp.SET, None),
    ("We need to reach Bracken", Intent.REQUEST, Decision.NONE, Slot.DESTINATION, "BRK", SlotOp.SET, None),
    ("Can I take D?", Intent.QUESTION, Decision.NONE, None, None, None, None),
    ("Is option D still free?", Intent.QUESTION, Decision.NONE, None, None, None, None),
    ("Yes, book that one", Intent.CONFIRM, Decision.APPROVE, None, None, None, None),
    ("Sounds good, go ahead", Intent.CONFIRM, Decision.APPROVE, None, None, None, None),
    ("Do it", Intent.CONFIRM, Decision.APPROVE, None, None, None, None),
    ("That works for me", Intent.CONFIRM, Decision.APPROVE, None, None, None, None),
    ("Book option D", Intent.CONFIRM, Decision.APPROVE, None, None, None, None),
    ("No thanks", Intent.REJECT, Decision.REJECT, None, None, None, None),
    ("I don't want that option", Intent.REJECT, Decision.REJECT, None, None, None, None),
    ("Yes, if it is cheaper", Intent.CONFIRM, Decision.CONDITIONAL, None, None, None, None),
    (
        "Okay as long as it costs at most 40 pounds",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        4000,
        SlotOp.AMBIGUOUS,
        None,
    ),
    ("Maybe", Intent.AMBIGUOUS, Decision.AMBIGUOUS, None, None, None, None),
    ("I guess", Intent.AMBIGUOUS, Decision.AMBIGUOUS, None, None, None, None),
    ("Hmm", Intent.AMBIGUOUS, Decision.AMBIGUOUS, None, None, None, None),
    ("Let me think", Intent.AMBIGUOUS, Decision.AMBIGUOUS, None, None, None, None),
    ("Leave it", Intent.WITHDRAW, Decision.NONE, None, None, None, None),
    ("Cancel this request", Intent.WITHDRAW, Decision.NONE, None, None, None, None),
    ("I'll sort it out myself", Intent.WITHDRAW, Decision.NONE, None, None, None, None),
    ("Please speak to a person", Intent.HANDOFF, Decision.NONE, None, None, None, None),
    ("Can you get me to Alder by 6?", Intent.QUESTION, Decision.NONE, None, None, None, None),
    ("Yes", Intent.CONFIRM, Decision.APPROVE, None, None, None, None),
    ("No", Intent.REJECT, Decision.REJECT, None, None, None, None),
    (
        "The 6 pm deadline still stands",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "Actually, leave at 9 am",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "09:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    ("We can spend 60 pounds each", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 6000, SlotOp.SET, None),
    ("Budget 60 pounds for both of us", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 6000, SlotOp.SET, None),
    (
        "I'd like to arrive at 18:00",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "We should depart after 10",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "10:00",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "Our maximum is under 50 pounds",
        Intent.REQUEST,
        Decision.NONE,
        Slot.MAX_EXTRA_MINOR,
        5000,
        SlotOp.AMBIGUOUS,
        None,
    ),
    (
        "The latest is at 5 pm",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    ("Need a direct flight, preferably", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("No changes under any circumstances", Intent.REQUEST, Decision.NONE, Slot.NONSTOP, True, SlotOp.SET, None),
    ("Actually, everything else stays the same", Intent.OTHER, Decision.NONE, None, None, None, None),
    (
        "By 6 pm, and the budget is 40",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    ("We can pay up to 75 pounds total", Intent.REQUEST, Decision.NONE, Slot.MAX_EXTRA_MINOR, 7500, SlotOp.SET, None),
    ("Could we leave from Alder at 9?", Intent.QUESTION, Decision.NONE, Slot.ORIGIN, "ALD", SlotOp.SET, None),
    (
        "No later than 5:30, please",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "17:30",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "After 10:15 works",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "10:15",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
    (
        "At or after 09:30",
        Intent.REQUEST,
        Decision.NONE,
        Slot.EARLIEST_DEPARTURE,
        "09:30",
        SlotOp.SET,
        Comparison.INCLUSIVE,
    ),
    (
        "Earlier than 18:00",
        Intent.REQUEST,
        Decision.NONE,
        Slot.ARRIVAL_DEADLINE,
        "18:00",
        SlotOp.SET,
        Comparison.EXCLUSIVE,
    ),
]


@pytest.mark.parametrize("utterance,intent,decision,slot,value,operation,comparison", CASES)
def test_rules_table(
    utterance: str,
    intent: Intent,
    decision: Decision,
    slot: Slot | None,
    value: object | None,
    operation: SlotOp | None,
    comparison: Comparison | None,
) -> None:
    history = (
        (HistoryTurn(speaker=Speaker.PASSENGER, text="Earlier request was made."),) if intent is Intent.REVISE else ()
    )
    prediction = RulesPredictor().predict(
        turn(utterance, history=history, quote=decision in (Decision.APPROVE, Decision.REJECT, Decision.CONDITIONAL))
    )
    actual = prediction.changeset
    assert actual.intent is intent
    assert actual.decision is decision
    if slot is None:
        return
    change = actual.change(slot)
    assert change is not None
    assert change.operation is operation
    if operation in (SlotOp.SET, SlotOp.AMBIGUOUS) and value is not None:
        assert change.value == value
        if comparison is not None:
            assert change.comparison is comparison
        if slot is Slot.MAX_EXTRA_MINOR and "each" in utterance.casefold() and operation is SlotOp.SET:
            assert change.basis is not None and change.basis.value == "person"


def test_last_question_assigns_short_reply_but_yes_without_quote_is_not_approval() -> None:
    from rebooklab.contracts.dialogue import HistoryTurn, Speaker

    history = (HistoryTurn(speaker=Speaker.AGENT, text="What is your latest arrival time?"),)
    result = RulesPredictor().predict(turn("5:30", history=history, last_question=Slot.ARRIVAL_DEADLINE))
    change = result.changeset.change(Slot.ARRIVAL_DEADLINE)
    assert change is not None and change.value == "17:30"
    yes = RulesPredictor().predict(turn("Yes", last_question=Slot.ARRIVAL_DEADLINE))
    assert yes.changeset.decision is not Decision.APPROVE
    assert yes.changeset.intent is Intent.REQUEST


def test_demo_offer_amendment_approval_is_not_mixed_with_revision() -> None:
    predictor = RulesPredictor()
    amended = predictor.predict(
        turn(
            (
                "Actually we need to be there by 5:30 pm. I can stretch to 80 pounds total. "
                "Everything else stays the same."
            ),
            quote=True,
            history=(HistoryTurn(speaker=Speaker.PASSENGER, text="Original constraints were established."),),
        )
    )
    assert amended.changeset.intent is Intent.REVISE
    assert amended.changeset.decision is Decision.NONE
    assert amended.changeset.change(Slot.MAX_EXTRA_MINOR).value == 8000  # type: ignore[union-attr]
    approval = predictor.predict(turn("Yes, book that one", quote=True))
    assert approval.changeset.decision is Decision.APPROVE


@pytest.mark.parametrize(
    "utterance,decision",
    [
        ("Yes, book E for both of us for 75 pounds", Decision.APPROVE),
        ("Yes, 75 pounds for both passengers", Decision.APPROVE),
        ("Yes, book option E for two people at 37.50 pounds each", Decision.APPROVE),
        ("Sure, the 75 pounds total for us both", Decision.APPROVE),
        ("Go ahead with E, arriving at 5:20 pm", Decision.APPROVE),
        ("Yes, take E leaving at 10:00", Decision.APPROVE),
        ("Correct, two of us on E for 75 pounds", Decision.APPROVE),
        ("Book that one, 37.50 pounds each for both of us", Decision.APPROVE),
        ("Is 75 pounds for both of us?", Decision.NONE),
        ("Is option E the one arriving at 17:20?", Decision.NONE),
        ("Would 37.50 pounds each mean 75 pounds total?", Decision.NONE),
        ("75 pounds is too much for both of us", Decision.REJECT),
        ("No thanks, E at 75 pounds is too expensive", Decision.REJECT),
        ("I don't want the 17:20 arrival", Decision.REJECT),
        ("No, two people for 75 pounds still costs too much", Decision.REJECT),
        ("Yes, book E for both of us for 75 pounds", Decision.APPROVE),
    ],
)
def test_active_quote_facts_are_restatements_in_offer_replies(utterance: str, decision: Decision) -> None:
    base = turn(utterance, quote=True)
    quote = base.active_quote.model_copy(
        update={"label": "E", "total_extra_minor": 7500, "departs": 600, "arrives": 1040}
    )
    result = RulesPredictor().predict(base.model_copy(update={"active_quote": quote}))
    assert result.changeset.decision is decision
    assert not result.changeset.changes
    assert result.changeset.option_ref in (None, "E")  # naming the offer itself is fine; the guard checks the label


@pytest.mark.parametrize(
    "utterance,slot,value,basis",
    [
        ("Yes, book it, but only if it is under 60 pounds", Slot.MAX_EXTRA_MINOR, 6000, None),
        ("Yes, but we must be there by 5", Slot.ARRIVAL_DEADLINE, "17:00", None),
        ("Actually 80 pounds for both of us", Slot.MAX_EXTRA_MINOR, 8000, "party"),
    ],
)
def test_changed_values_near_offer_replies_remain_changes(
    utterance: str, slot: Slot, value: object, basis: str | None
) -> None:
    base = turn(utterance, quote=True, history=(HistoryTurn(speaker=Speaker.PASSENGER, text="Earlier request."),))
    result = RulesPredictor().predict(base)
    change = result.changeset.change(slot)
    assert change is not None and change.value == value
    if basis is not None:
        assert change.basis is not None and change.basis.value == basis


def test_opening_request_keeps_stating_party_size() -> None:
    result = RulesPredictor().predict(turn("We are both of us travelling from Alder to Bracken"))
    change = result.changeset.change(Slot.PARTY_SIZE)
    assert change is not None and change.operation is SlotOp.SET and change.value == 2


def test_metadata_and_confidence_are_explicit() -> None:
    prediction = RulesPredictor().predict(turn("I can spend 60 pounds extra"))
    assert RulesPredictor().model_id == "rules"
    assert prediction.confidence == 0.8
    assert prediction.calibrated is False
    assert prediction.heads.candidates


@pytest.mark.parametrize(
    "utterance,slot,comparison",
    [
        ("Leave after 09:00; arrive before 18:00", Slot.ARRIVAL_DEADLINE, Comparison.EXCLUSIVE),
        ("Do not leave before 09:00", Slot.EARLIEST_DEPARTURE, Comparison.INCLUSIVE),
        ("Arrive by 18:00, then leave after 09:00", Slot.EARLIEST_DEPARTURE, Comparison.EXCLUSIVE),
    ],
)
def test_comparison_is_local_to_each_time_clause(utterance: str, slot: Slot, comparison: Comparison) -> None:
    result = RulesPredictor().predict(turn(utterance))
    change = result.changeset.change(slot)
    assert change is not None and change.comparison is comparison


@pytest.mark.parametrize(
    "utterance,basis",
    [("I can spend 40 pounds each", "person"), ("I can spend 80 pounds altogether", "party")],
)
def test_budget_basis_uses_explicit_scope_cues(utterance: str, basis: str) -> None:
    result = RulesPredictor().predict(turn(utterance))
    change = result.changeset.change(Slot.MAX_EXTRA_MINOR)
    assert change is not None and change.basis is not None and change.basis.value == basis


@pytest.mark.parametrize(
    "utterance,operation,modality",
    [
        ("Direct only", SlotOp.SET, "hard"),
        ("I'd prefer direct if possible", SlotOp.SET, "soft"),
        ("Direct no longer matters", SlotOp.CLEAR, None),
    ],
)
def test_nonstop_has_hard_soft_and_clear_states(utterance: str, operation: SlotOp, modality: str | None) -> None:
    result = RulesPredictor().predict(turn(utterance))
    change = result.changeset.change(Slot.NONSTOP)
    assert change is not None and change.operation is operation
    if modality is not None:
        assert change.modality is not None and change.modality.value == modality


def test_rest_unchanged_tail_does_not_create_revision_or_rejection() -> None:
    result = RulesPredictor().predict(turn("Everything else stays the same"))
    assert result.changeset.intent is Intent.OTHER
    assert result.changeset.decision is Decision.NONE
    assert not result.changeset.changes


def test_conditional_yes_and_undecided_are_not_approval() -> None:
    predictor = RulesPredictor()
    conditional = predictor.predict(turn("Yes, if it costs less", quote=True))
    unsure = predictor.predict(turn("Maybe", quote=True))
    assert conditional.changeset.decision is Decision.CONDITIONAL
    assert unsure.changeset.decision is Decision.AMBIGUOUS


def test_question_naming_option_is_not_approval() -> None:
    result = RulesPredictor().predict(turn("Can I take option D?", quote=True))
    assert result.changeset.intent is Intent.QUESTION
    assert result.changeset.decision is Decision.NONE


@pytest.mark.parametrize(
    "utterance,intent",
    [("Cancel this request", Intent.WITHDRAW), ("Please speak to a person", Intent.HANDOFF)],
)
def test_withdrawal_and_handoff_are_distinct(utterance: str, intent: Intent) -> None:
    assert RulesPredictor().predict(turn(utterance)).changeset.intent is intent
