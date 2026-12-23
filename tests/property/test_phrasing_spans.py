from __future__ import annotations

import random
import re
from pathlib import Path

from rebooklab.contracts.dialogue import AirportName, Comparison, Intent, Modality, Slot, SlotChange, SlotOp
from rebooklab.data.phrasing.acts import Act
from rebooklab.data.phrasing.families import FAMILIES
from rebooklab.data.phrasing.render import render
from rebooklab.data.phrasing.schema import load_families

AIRPORTS = (AirportName(id="ALD", name="Alderfield"), AirportName(id="BRK", name="Brackenford"))
ALL_FAMILIES = load_families(Path(__file__).resolve().parents[1] / "fixtures" / "phrasing") + tuple(FAMILIES.values())


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z]+", text.casefold())
    return {tuple(words[index : index + 4]) for index in range(max(0, len(words) - 3))}


def test_challenge_families_share_only_a_few_stock_phrases_with_training() -> None:
    held_out = {text.casefold() for family in FAMILIES.values() if family.challenge for text in _all_templates(family)}
    training = {
        text.casefold() for family in FAMILIES.values() if not family.challenge for text in _all_templates(family)
    }
    shared = held_out & training
    assert len(shared) <= 0.02 * len(held_out)
    assert max(len(re.findall(r"[a-z]+", re.sub(r"\{[^}]*\}", " ", text))) for text in shared) <= 4


def test_challenge_openings_do_not_sound_like_training_openings() -> None:
    challenge = [family for family in ALL_FAMILIES if family.challenge]
    training = [family for family in ALL_FAMILIES if not family.challenge]
    challenge_openings = [
        render(
            Act(Intent.REQUEST, is_opening=True), challenge[seed % len(challenge)], random.Random(seed), AIRPORTS
        ).utterance
        for seed in range(300)
    ]
    training_openings = [
        render(
            Act(Intent.REQUEST, is_opening=True), training[seed % len(training)], random.Random(seed), AIRPORTS
        ).utterance
        for seed in range(300)
    ]
    challenge_grams = set().union(*(_fourgrams(text) for text in challenge_openings)) if challenge_openings else set()
    training_grams = set().union(*(_fourgrams(text) for text in training_openings)) if training_openings else set()
    overlap = len(challenge_grams & training_grams) / max(1, len(challenge_grams | training_grams))
    print(
        f"challenge/training opening 4-gram Jaccard overlap: {overlap:.3%}; "
        f"challenge={len(challenge_openings)} training={len(training_openings)}"
    )
    assert overlap < 0.10


def _all_templates(family: object) -> tuple[str, ...]:
    data = family.model_dump()  # type: ignore[attr-defined]
    out: list[str] = []
    for key, value in data.items():
        if key in {"time_forms", "money_forms", "joiners"}:
            continue
        if key in {"clauses", "corrections", "brief"}:
            for group in value.values():
                out.extend(group)
        elif isinstance(value, tuple) and value and isinstance(value[0], str):
            out.extend(value)
    return tuple(out)


def test_location_spans_stay_exact_across_seeded_renderings() -> None:
    act = Act(
        Intent.REQUEST,
        changes=(
            SlotChange(slot=Slot.ORIGIN, operation=SlotOp.SET, value="ALD"),
            SlotChange(slot=Slot.DESTINATION, operation=SlotOp.SET, value="BRK"),
            SlotChange(
                slot=Slot.ARRIVAL_DEADLINE, operation=SlotOp.SET, value="18:00", comparison=Comparison.INCLUSIVE
            ),
            SlotChange(slot=Slot.NONSTOP, operation=SlotOp.SET, value=True, modality=Modality.HARD),
        ),
    )
    for family in ALL_FAMILIES:
        for seed in range(200):
            result = render(act, family, random.Random(seed), AIRPORTS)
            for span in result.evidence.values():
                assert result.utterance[span.start : span.end] == span.text
            assert len(result.utterance) <= 500
