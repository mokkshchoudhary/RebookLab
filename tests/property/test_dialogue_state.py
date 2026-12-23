from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from rebooklab.contracts.dialogue import AirportName, BookingFacts, ChangeSet, Intent, TurnInput
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.state import apply_changes, initial_state


@given(st.text(max_size=180))
@settings(max_examples=400, deadline=None)
def test_candidate_evidence_always_matches_raw_text(text: str) -> None:
    if not text.strip():
        return
    facts = BookingFacts(origin="ALD", destination="BRK", party_size=2)
    turn = TurnInput(
        utterance=text,
        booking=facts,
        airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
    )
    candidates = generate_candidates(turn)
    assert list(candidates) == sorted(
        candidates, key=lambda candidate: (candidate.evidence.start, candidate.evidence.end, candidate.kind.value)
    )
    for candidate in candidates:
        evidence = candidate.evidence
        assert text[evidence.start : evidence.end] == evidence.text
        assert evidence.end <= len(text)


@given(st.lists(st.text(min_size=1, max_size=50), max_size=30))
@settings(max_examples=100, deadline=None)
def test_empty_fold_does_not_change_state_and_revision_never_decreases(utterances: list[str]) -> None:
    facts = BookingFacts(origin="ALD", destination="BRK", party_size=2)
    state = initial_state(facts)
    last_revision = state.revision
    for index, _utterance in enumerate(utterances):
        state, _ = apply_changes(state, ChangeSet(intent=Intent.OTHER), index)
        assert state.revision >= last_revision
        assert state.revision == last_revision
        assert state.slots == initial_state(facts).slots
        last_revision = state.revision
