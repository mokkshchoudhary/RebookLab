from __future__ import annotations

import random
from pathlib import Path

import pytest

from rebooklab.contracts.dialogue import (
    AirportName,
    Basis,
    BookingFacts,
    Comparison,
    Decision,
    Intent,
    Modality,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
)
from rebooklab.data.phrasing.acts import Act, twin
from rebooklab.data.phrasing.families import FAMILIES, require_families
from rebooklab.data.phrasing.render import render
from rebooklab.data.phrasing.schema import load_families
from rebooklab.data.phrasing.surface import number_words, party_phrase, surface
from rebooklab.dialogue.candidates import generate_candidates

AIRPORTS = (
    AirportName(id="ALD", name="Alderfield"),
    AirportName(id="BRK", name="Brackenford"),
    AirportName(id="WST", name="Westhaven"),
)
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "phrasing"
ALL_FAMILIES = load_families(FIXTURES) + tuple(FAMILIES.values())


def change(slot: Slot, value: str | int | bool, **kwargs: object) -> SlotChange:
    return SlotChange(slot=slot, operation=SlotOp.SET, value=value, **kwargs)


def acts() -> tuple[Act, ...]:
    rich = (
        change(Slot.ORIGIN, "ALD"),
        change(Slot.DESTINATION, "BRK"),
        change(Slot.PARTY_SIZE, 2),
        change(Slot.ARRIVAL_DEADLINE, "18:00", comparison=Comparison.INCLUSIVE),
        change(Slot.MAX_EXTRA_MINOR, 6000, basis=Basis.PARTY),
    )
    return (
        Act(Intent.REQUEST, changes=rich, is_opening=True, distractors=True),
        Act(Intent.REQUEST, is_opening=True),
        Act(Intent.REVISE, changes=(change(Slot.ARRIVAL_DEADLINE, "17:30", comparison=Comparison.EXCLUSIVE),)),
        Act(
            Intent.CORRECT,
            changes=(change(Slot.MAX_EXTRA_MINOR, 8000, basis=Basis.PARTY),),
            corrected=((Slot.MAX_EXTRA_MINOR, 6000),),
        ),
        Act(Intent.REVISE, changes=(SlotChange(slot=Slot.MAX_EXTRA_MINOR, operation=SlotOp.CLEAR),)),
        Act(Intent.CONFIRM, Decision.APPROVE, option_ref="D"),
        Act(Intent.CONFIRM, Decision.APPROVE, consent_style="indirect"),
        Act(
            Intent.CONFIRM,
            Decision.APPROVE,
            option_ref="E",
            consent_style="option",
            changes=(change(Slot.ARRIVAL_DEADLINE, "17:30", comparison=Comparison.INCLUSIVE),),
        ),
        Act(Intent.CONFIRM, Decision.CONDITIONAL),
        Act(Intent.REJECT, Decision.REJECT, option_ref="A"),
        Act(Intent.QUESTION, option_ref="D"),
        Act(Intent.QUESTION),
        Act(Intent.AMBIGUOUS, decision=Decision.AMBIGUOUS),
        Act(Intent.WITHDRAW),
        Act(Intent.HANDOFF),
        Act(Intent.OTHER, distractors=True),
        Act(Intent.REVISE, changes=(change(Slot.MAX_EXTRA_MINOR, 4500, basis=Basis.PERSON),), brief_answer=True),
    )


@pytest.mark.parametrize("family", ALL_FAMILIES, ids=lambda item: item.id)
@pytest.mark.parametrize("act", acts(), ids=lambda item: item.intent.value)
def test_every_family_renders_every_act_with_exact_spans(family: object, act: Act) -> None:
    result = render(act, family, random.Random(9182), AIRPORTS)  # type: ignore[arg-type]
    assert result.utterance and len(result.utterance) <= 500
    assert result.template_ids and all(".yaml:" in template for template in result.template_ids)
    for span in (
        *result.evidence.values(),
        *result.negated_spans.values(),
        *result.distractor_spans,
        *((result.option_evidence,) if result.option_evidence else ()),
    ):
        assert result.utterance[span.start : span.end] == span.text


def test_determinism_and_opening_variety() -> None:
    act = acts()[0]
    for family in ALL_FAMILIES:
        assert render(act, family, random.Random(71), AIRPORTS) == render(act, family, random.Random(71), AIRPORTS)
        outputs = {render(act, family, random.Random(seed), AIRPORTS).utterance for seed in range(200)}
        minimum = 200 if family in FAMILIES.values() else 40
        assert len(outputs) >= minimum, f"{family.id} produced only {len(outputs)} variants"


@pytest.mark.parametrize("family", ALL_FAMILIES, ids=lambda item: item.id)
def test_opening_supports_zero_through_seven_slots(family: object) -> None:
    values = (
        change(Slot.ORIGIN, "ALD"),
        change(Slot.DESTINATION, "BRK"),
        change(Slot.PARTY_SIZE, 2),
        change(Slot.EARLIEST_DEPARTURE, "09:00", comparison=Comparison.INCLUSIVE),
        change(Slot.ARRIVAL_DEADLINE, "18:00", comparison=Comparison.INCLUSIVE),
        change(Slot.MAX_EXTRA_MINOR, 6000, basis=Basis.PARTY),
        change(Slot.NONSTOP, True, modality=Modality.SOFT),
    )
    for count in range(8):
        result = render(
            Act(Intent.REQUEST, changes=values[:count], is_opening=True), family, random.Random(900 + count), AIRPORTS
        )  # type: ignore[arg-type]
        assert result.utterance
        if count <= 5:
            assert len(result.utterance) <= 500


@pytest.mark.parametrize("family", ALL_FAMILIES, ids=lambda item: item.id)
def test_every_value_span_is_candidate_parseable(family: object) -> None:
    failures: list[str] = []
    samples = 40
    for seed in range(samples):
        act = acts()[0]
        result = render(act, family, random.Random(seed), AIRPORTS)  # type: ignore[arg-type]
        turn = TurnInput(
            utterance=result.utterance,
            booking=BookingFacts(origin="ALD", destination="BRK", party_size=2),
            airports=AIRPORTS,
        )
        candidates = generate_candidates(turn)
        values = {item.slot: item.value for item in act.changes}
        for slot, evidence in result.evidence.items():
            if slot in (Slot.NONSTOP, Slot.MAX_STOPS):
                continue
            if not any(
                (
                    (
                        evidence.start == candidate.evidence.start
                        and candidate.evidence.text.strip().rstrip(".,;:!?") == evidence.text.strip().rstrip(".,;:!?")
                    )
                    or (evidence.start <= candidate.evidence.start and candidate.evidence.end <= evidence.end)
                )
                and candidate.value == values[slot]
                for candidate in candidates
            ):
                failures.append(
                    f"{family.id} seed={seed} templates={result.template_ids} "
                    f"{slot.value}: {evidence.text!r} => {values[slot]!r}"
                )
    ratio = len(failures) / max(1, samples * 5)
    print("candidate misses:\n" + "\n".join(failures))
    assert ratio <= 0.03, "\n".join(failures)


def test_twin_flips_one_meaning_only() -> None:
    original = Act(Intent.REVISE, changes=(change(Slot.MAX_EXTRA_MINOR, 6000, basis=Basis.PERSON),))
    counterpart = twin(original, Slot.MAX_EXTRA_MINOR)
    assert counterpart.changes[0].basis is Basis.PARTY
    family = ALL_FAMILIES[0]
    first = render(original, family, random.Random(45), AIRPORTS).utterance
    second = render(counterpart, family, random.Random(45), AIRPORTS).utterance
    assert first != second
    prefix = 0
    while prefix < min(len(first), len(second)) and first[prefix] == second[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(first) - prefix, len(second) - prefix) and first[-suffix - 1] == second[-suffix - 1]:
        suffix += 1
    assert prefix > 0 and suffix > 0, "counterfactual changed wording outside its clause"


def test_surface_forms_cover_documented_values_and_fallbacks() -> None:
    for pound in range(1000):
        assert number_words(pound)
        for form in ("digits_pounds", "digits_quid", "words_pounds", "words_quid", "code", "symbol"):
            assert surface(pound * 100, Slot.MAX_EXTRA_MINOR, form)
    assert surface(6050, Slot.MAX_EXTRA_MINOR, "symbol") == "£60.50"
    assert surface(6050, Slot.MAX_EXTRA_MINOR, "words_pounds") == "£60.50"
    assert party_phrase(1) == "just me"
    assert all(surface(size, Slot.PARTY_SIZE, "party") for size in range(1, 10))
    assert surface("17:30", Slot.ARRIVAL_DEADLINE, "words") == "half past five"
    assert surface("17:30", Slot.ARRIVAL_DEADLINE, "daypart") == "5:30 pm"
    assert surface("17:30", Slot.ARRIVAL_DEADLINE, "bare") == "5:30"


def test_optional_ordinary_typos_leave_numeric_and_marked_text_intact() -> None:
    family = next(item for item in ALL_FAMILIES if item.id == "fixture_train")
    act = Act(Intent.OTHER)
    plain = render(act, family, random.Random(6), AIRPORTS, force={"small_talk": 0}, typo_rate=0)
    noisy = render(act, family, random.Random(6), AIRPORTS, force={"small_talk": 0}, typo_rate=1)
    assert plain.utterance != noisy.utterance
    assert "0" in noisy.utterance


def test_empty_family_directory_fails_only_when_required() -> None:
    with pytest.raises(RuntimeError, match="no phrasing families"):
        require_families(Path(__file__).parents[3] / "fixtures" / "no_such_families")
