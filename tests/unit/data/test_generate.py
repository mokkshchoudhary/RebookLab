import json
from itertools import pairwise
from pathlib import Path

import pytest

from rebooklab.contracts.dialogue import Slot
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split, Tag
from rebooklab.data.generate import build_dataset, build_group
from rebooklab.data.io import open_test_split, read_split
from rebooklab.data.labels import one_hot_heads
from rebooklab.data.phrasing import CHALLENGE_FAMILIES
from rebooklab.data.profiles import DatasetProfile
from rebooklab.data.worlds import is_held_out
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import decode
from rebooklab.evaluation.checker import best_routes

TINY = DatasetProfile("tiny", {Split.TRAIN: 60, Split.VALIDATION: 12, Split.TEST_CHALLENGE: 20})
NO_EVIDENCE = {"changes": {"__all__": {"evidence"}}}


@pytest.fixture(scope="module")
def records() -> list[DialogueRecord]:
    return [record for index in range(110) for record in build_group(5, Split.TRAIN, index)[0]]


def test_same_seed_same_bytes_for_any_number_of_workers(tmp_path: Path) -> None:
    one = build_dataset(TINY, 3, tmp_path / "one", workers=1)
    two = build_dataset(TINY, 3, tmp_path / "two", workers=2)
    other = build_dataset(TINY, 4, tmp_path / "other", workers=1)
    assert one["split_sha256"] == two["split_sha256"]
    assert (tmp_path / "one/train.jsonl.gz").read_bytes() == (tmp_path / "two/train.jsonl.gz").read_bytes()
    assert one["fingerprint"] != other["fingerprint"]
    assert one["sizes"] == {"train": 60, "validation": 12, "test_challenge": 20}
    with pytest.raises(FileExistsError):
        build_dataset(TINY, 4, tmp_path / "one", workers=1)
    open_test_split(tmp_path / "one", Split.TEST_CHALLENGE, "unit test")
    assert "unit test" in (tmp_path / "one/test_access.jsonl").read_text(encoding="utf-8")


def test_splits_do_not_overlap(tmp_path: Path) -> None:
    overlap = build_dataset(TINY, 3, tmp_path / "data", workers=1)["overlap"]
    for name in ("groups_in_two_splits", "conversations_in_two_splits"):
        assert overlap[name] == []
    assert overlap["challenge_families_seen_elsewhere"] == overlap["challenge_routes_seen_elsewhere"] == []
    challenge = {family.id for family in CHALLENGE_FAMILIES}
    for split in TINY.sizes:
        for record in read_split(tmp_path / "data", split):
            booking = record.world.bookings[0]
            assert (record.language_family in challenge) == (split is Split.TEST_CHALLENGE)
            assert is_held_out(booking.origin, booking.destination) == (split is Split.TEST_CHALLENGE)


def test_labels_can_be_decoded_back_to_the_gold_change_set(records: list[DialogueRecord]) -> None:
    turns = [turn for record in records for turn in record.turns]
    for turn in turns:
        candidates = generate_candidates(turn.input)
        assert len(candidates) == len(turn.candidate_labels)
        if not turn.missing_candidates:
            decoded = decode(turn.input, candidates, one_hot_heads(turn.gold, turn.candidate_labels))
            assert decoded.model_dump(exclude=NO_EVIDENCE) == turn.gold.model_dump(exclude=NO_EVIDENCE)
        for change in turn.gold.changes:
            if change.evidence:
                assert turn.input.utterance[change.evidence.start : change.evidence.end] == change.evidence.text
    assert sum(bool(turn.missing_candidates) for turn in turns) <= 0.02 * len(turns)


def test_inputs_hold_only_what_an_agent_could_observe(records: list[DialogueRecord]) -> None:
    for record in records:
        hidden = {record.id, record.group_id, record.booking_id, record.language_family, record.world.seed_id}
        for turn in record.turns:
            text = json.dumps(turn.input.model_dump(mode="json")).casefold()
            assert not [value for value in hidden if value.casefold() in text]
            assert not [word for word in ("shock", "expected", "abstain", "challenge", "gold") if word in text]


def test_counterfactual_siblings_need_different_decisions(records: list[DialogueRecord]) -> None:
    pairs = 0
    for a, b in pairwise(records):
        if a.group_id == b.group_id and Tag.COUNTERFACTUAL in b.tags:
            pairs += 1
            assert a.world == b.world
            routes = [best_routes(r.world.legs, r.goal.stages[-1].constraints, r.world.start) for r in (a, b)]
            assert routes[0] != routes[1]
            assert [t.input.utterance for t in a.turns] != [t.input.utterance for t in b.turns]
    assert pairs >= 10


def test_every_kind_of_label_and_outcome_occurs(records: list[DialogueRecord]) -> None:
    golds = [turn.gold for record in records for turn in record.turns]
    assert {record.goal.outcome for record in records} == set(ExpectedOutcome)
    assert {gold.intent.value for gold in golds} >= {"request", "revise", "correct", "confirm", "question", "withdraw"}
    assert {gold.decision.value for gold in golds} >= {"none", "approve", "conditional", "ambiguous"}
    assert {change.slot for gold in golds for change in gold.changes} >= set(Slot) - {Slot.MAX_STOPS}
    assert {change.operation.value for gold in golds for change in gold.changes} == {"set", "clear", "ambiguous"}
