"""Every wording of a value must be readable by the shared candidate generator."""

import pytest

from rebooklab.contracts.dialogue import BookingFacts, Slot, TurnInput
from rebooklab.data.phrasing.schema import MONEY_FORMS, TIME_FORMS
from rebooklab.data.phrasing.surface import surface
from rebooklab.dialogue.candidates import generate_candidates


def values_in(text: str, kind: str) -> list[str | int]:
    turn = TurnInput(utterance=text, booking=BookingFacts(origin="x", destination="y", party_size=2), airports=())
    return [c.value for c in generate_candidates(turn) if c.kind == kind]


@pytest.mark.parametrize("form", TIME_FORMS)
def test_every_time_reads_back(form: str) -> None:
    for minute in range(360, 1440, 5):
        value = f"{minute // 60:02d}:{minute % 60:02d}"
        text = surface(value, Slot.ARRIVAL_DEADLINE, form)
        assert value in values_in(f"we must land by {text} please", "time"), text


@pytest.mark.parametrize("form", MONEY_FORMS)
def test_every_amount_reads_back(form: str) -> None:
    for pounds in range(5, 1000, 5):
        text = surface(pounds * 100, Slot.MAX_EXTRA_MINOR, form)
        assert pounds * 100 in values_in(f"we can add {text} at most", "amount"), text
