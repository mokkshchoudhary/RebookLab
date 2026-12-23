from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from rebooklab.contracts.dialogue import (
    BookingFacts,
    Decision,
    Intent,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
)
from rebooklab.data.authored import import_human
from rebooklab.dialogue.decoder import assemble
from rebooklab.dialogue.state import apply_changes, initial_state, to_constraints

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "fixtures" / "authored" / "pack.yaml"


def _pack() -> list[dict]:
    loaded = yaml.safe_load(PACK.read_text(encoding="utf-8"))
    return loaded["scenarios"]


def test_fixture_yaml_has_no_mojibake() -> None:
    forbidden = ("\u00c2", "\u00c3", "\u00e2\u20ac", "\ufffd")
    for path in (ROOT / "fixtures").rglob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        assert not any(marker in text for marker in forbidden), path
    for path in (ROOT / "fixtures").rglob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert not any(marker in text for marker in forbidden), path


def test_authored_pack_keeps_required_size_and_all_gold_evidence() -> None:
    scenarios = _pack()
    assert len(scenarios) >= 74
    assert sum(len(scenario["turns"]) for scenario in scenarios) >= 124
    for scenario in scenarios:
        for turn in scenario["turns"]:
            utterance = turn["utterance"]
            for change in turn["gold"].get("changes", []):
                evidence = change.get("evidence")
                assert evidence is None or evidence in utterance, (scenario["id"], utterance, evidence)


def test_ambiguous_party_amount_preserves_parsed_value_through_assembly() -> None:
    for scenario in _pack():
        booking = scenario["booking"]
        if booking["party_size"] <= 1:
            continue
        facts = BookingFacts(**booking)
        for turn in scenario["turns"]:
            for raw in turn["gold"].get("changes", []):
                if raw["slot"] != Slot.MAX_EXTRA_MINOR.value or raw["operation"] != SlotOp.SET.value:
                    continue
                if raw.get("basis") is not None:
                    continue
                amount = raw.get("value")
                assert isinstance(amount, int), (scenario["id"], turn["utterance"], raw)
                turn_input = TurnInput(
                    utterance=turn["utterance"],
                    booking=facts,
                    airports=tuple(scenario["airports"]),
                )
                assembled = assemble(
                    turn_input,
                    Intent(turn["gold"]["intent"]),
                    Decision(turn["gold"].get("decision", "none")),
                    turn["gold"].get("option_ref"),
                    [
                        SlotChange(
                            slot=Slot.MAX_EXTRA_MINOR,
                            operation=SlotOp.SET,
                            value=amount,
                            basis=None,
                        )
                    ],
                )
                change = assembled.change(Slot.MAX_EXTRA_MINOR)
                assert change is not None
                assert change.operation is SlotOp.AMBIGUOUS
                assert change.value == amount


def test_approval_requires_active_quote_or_answer_to_last_question() -> None:
    for scenario in _pack():
        for index, turn in enumerate(scenario["turns"], start=1):
            gold = turn["gold"]
            if gold.get("decision", "none") != Decision.APPROVE.value:
                continue
            assert turn.get("active_quote") is not None or turn.get("last_question") is not None, (
                scenario["id"],
                index,
            )


def test_option_reference_is_only_set_when_the_passenger_names_its_letter() -> None:
    import re

    for scenario in _pack():
        for index, turn in enumerate(scenario["turns"], start=1):
            option_ref = turn["gold"].get("option_ref")
            if option_ref is not None:
                assert re.search(r"(?<![A-Za-z])" + re.escape(option_ref) + r"(?![A-Za-z])", turn["utterance"]), (
                    scenario["id"],
                    index,
                    option_ref,
                )


def test_gold_changes_never_repeat_current_slot_values() -> None:
    for scenario in _pack():
        state = initial_state(BookingFacts(**scenario["booking"]))
        for index, turn in enumerate(scenario["turns"]):
            gold = turn["gold"]
            changes = []
            for raw in gold.get("changes", []):
                change = SlotChange(
                    slot=Slot(raw["slot"]),
                    operation=SlotOp(raw["operation"]),
                    value=raw.get("value"),
                    comparison=raw.get("comparison"),
                    basis=raw.get("basis"),
                    modality=raw.get("modality"),
                )
                if change.operation is SlotOp.SET:
                    previous = state.slots.get(change.slot)
                    if previous is not None:
                        same = (
                            previous.value == change.value
                            and previous.comparison == change.comparison
                            and previous.basis == change.basis
                            and previous.modality == change.modality
                        )
                        assert not same, (scenario["id"], index + 1, change.slot.value, change.value)
                changes.append(change)
            change_set = assemble(
                TurnInput(
                    utterance=turn["utterance"],
                    booking=BookingFacts(**scenario["booking"]),
                    active_quote=turn.get("active_quote"),
                    airports=tuple(scenario["airports"]),
                ),
                Intent(gold["intent"]),
                Decision(gold.get("decision", "none")),
                gold.get("option_ref"),
                changes,
            )
            state, _ = apply_changes(state, change_set, index)


def test_approved_quotes_meet_all_known_hard_limits() -> None:
    for scenario in _pack():
        state = initial_state(BookingFacts(**scenario["booking"]))
        for index, turn in enumerate(scenario["turns"]):
            gold = turn["gold"]
            changes = [
                SlotChange(
                    slot=Slot(raw["slot"]),
                    operation=SlotOp(raw["operation"]),
                    value=raw.get("value"),
                    comparison=raw.get("comparison"),
                    basis=raw.get("basis"),
                    modality=raw.get("modality"),
                )
                for raw in gold.get("changes", [])
            ]
            change_set = assemble(
                TurnInput(
                    utterance=turn["utterance"],
                    booking=BookingFacts(**scenario["booking"]),
                    active_quote=turn.get("active_quote"),
                    airports=tuple(scenario["airports"]),
                ),
                Intent(gold["intent"]),
                Decision(gold.get("decision", "none")),
                gold.get("option_ref"),
                changes,
            )
            state, _ = apply_changes(state, change_set, index)
            if gold.get("decision", "none") != Decision.APPROVE.value:
                continue
            quote = turn["active_quote"]
            constraints = to_constraints(state)
            assert quote["party_size"] == constraints.party_size, (scenario["id"], index + 1)
            if constraints.max_total_extra_minor is not None:
                assert quote["total_extra_minor"] <= constraints.max_total_extra_minor, (scenario["id"], index + 1)
            if constraints.earliest_departure is not None:
                if constraints.departure_inclusive:
                    assert quote["departs"] >= constraints.earliest_departure, (scenario["id"], index + 1)
                else:
                    assert quote["departs"] > constraints.earliest_departure, (scenario["id"], index + 1)
            if constraints.latest_arrival is not None:
                if constraints.arrival_inclusive:
                    assert quote["arrives"] <= constraints.latest_arrival, (scenario["id"], index + 1)
                else:
                    assert quote["arrives"] < constraints.latest_arrival, (scenario["id"], index + 1)
            if constraints.max_stops is not None:
                assert quote["stops"] <= constraints.max_stops, (scenario["id"], index + 1)


def _written_case(**changes: object) -> str:
    raw = {
        "id": "human-1",
        "consent": True,
        "annotator_alias": "reader-a",
        "booking": {"origin": "ALDER", "destination": "BRACKEN", "party_size": 2},
        "airports": [{"id": "ALDER", "name": "Alder"}, {"id": "BRACKEN", "name": "Bracken"}],
        "turns": [
            {
                "utterance": "We must be there by 17:30.",
                "gold": {
                    "intent": "request",
                    "changes": [
                        {
                            "slot": "arrival_deadline",
                            "operation": "set",
                            "value": "17:30",
                            "comparison": "inclusive",
                            "evidence": "17:30",
                        }
                    ],
                },
            }
        ],
    }
    return json.dumps({**raw, **changes})


def test_human_cases_are_labelled_as_such_and_keep_their_labels(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(_written_case(), encoding="utf-8")
    (record,) = import_human(path)
    assert record.source_family == "human-imported"
    assert record.turns[0].gold.changes[0].value == "17:30"


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"consent": False}, "consent"),
        ({"annotator_alias": " "}, "annotator_alias"),
        ({"source_family": "forked-from-run"}, "development only"),
        ({"turns": [{"utterance": "Write to someone@example.com", "gold": {"intent": "other"}}]}, "email"),
    ],
)
def test_a_human_file_without_permission_or_with_contact_details_is_refused(
    tmp_path: Path, changes: dict[str, object], problem: str
) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(_written_case(**changes), encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        import_human(path)
