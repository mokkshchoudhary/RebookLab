"""Load independently written dialogue cases and consented human JSONL imports."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from rebooklab.contracts.dialogue import (
    AirportName,
    BookingFacts,
    CandidateKind,
    ChangeSet,
    Decision,
    Evidence,
    HistoryTurn,
    Intent,
    QuoteSummary,
    Role,
    Slot,
    SlotChange,
    SlotOp,
    Speaker,
    TurnInput,
)
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.scenario import (
    CandidateLabel,
    DatasetTurn,
    DialogueRecord,
    ExpectedOutcome,
    GoalStage,
    LatentGoal,
    Split,
    Tag,
)
from rebooklab.contracts.world import Airport, Booking, Leg, LegStatus, WorldSeed
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import assemble
from rebooklab.dialogue.state import apply_changes, initial_state, to_constraints

_ROLE_BY_SLOT = {
    Slot.ORIGIN: Role.ORIGIN,
    Slot.DESTINATION: Role.DESTINATION,
    Slot.PARTY_SIZE: Role.PARTY_SIZE,
    Slot.EARLIEST_DEPARTURE: Role.EARLIEST_DEPARTURE,
    Slot.ARRIVAL_DEADLINE: Role.ARRIVAL_DEADLINE,
    Slot.MAX_EXTRA_MINOR: Role.MAX_EXTRA_MINOR,
    Slot.MAX_STOPS: Role.MAX_STOPS,
}
_EMAIL = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")


def _evidence(utterance: str, data: dict[str, Any]) -> Evidence | None:
    phrase = data.get("evidence")
    if phrase is None:
        return None
    if not isinstance(phrase, str) or not phrase:
        raise ValueError("evidence must be a non-empty substring")
    starts = [match.start() for match in re.finditer(re.escape(phrase), utterance)]
    occurrence = int(data.get("occurrence", 0))
    if occurrence < 0 or occurrence >= len(starts):
        raise ValueError(f"evidence {phrase!r} does not occur at occurrence {occurrence}")
    start = starts[occurrence]
    return Evidence(start=start, end=start + len(phrase), text=phrase)


def _turn_gold(utterance: str, raw: dict[str, Any], turn: TurnInput) -> ChangeSet:
    changes: list[SlotChange] = []
    for item in raw.get("changes", []):
        payload = dict(item)
        phrase = payload.pop("evidence", None)
        occurrence = payload.pop("occurrence", 0)
        evidence_data = {"evidence": phrase, "occurrence": occurrence} if phrase is not None else {}
        slot_change = SlotChange(
            slot=Slot(payload.pop("slot")),
            operation=SlotOp(payload.pop("operation")),
            **payload,
            evidence=_evidence(utterance, evidence_data),
        )
        changes.append(slot_change)
    return assemble(
        turn,
        Intent(raw["intent"]),
        Decision(raw.get("decision", "none")),
        raw.get("option_ref"),
        changes,
    )


def _fingerprint(turns: list[dict[str, Any]]) -> str:
    payload = "\n".join(" ".join(item["utterance"].casefold().split()) for item in turns)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _record(raw: dict[str, Any], *, source_family: str) -> DialogueRecord:
    airports_raw = raw["airports"]
    airports = tuple(AirportName(id=str(a["id"]), name=str(a["name"])) for a in airports_raw)
    booking_raw = raw["booking"]
    facts = BookingFacts(
        origin=str(booking_raw["origin"]),
        destination=str(booking_raw["destination"]),
        party_size=int(booking_raw["party_size"]),
    )
    state = initial_state(facts)
    histories: list[HistoryTurn] = []
    dataset_turns: list[DatasetTurn] = []
    tags = tuple(Tag(item) for item in raw.get("tags", []))
    for index, item in enumerate(raw["turns"]):
        utterance = str(item["utterance"])
        quote_raw = item.get("active_quote")
        quote = QuoteSummary(**quote_raw) if quote_raw is not None else None
        last_question = Slot(item["last_question"]) if item.get("last_question") else None
        turn_input = TurnInput(
            utterance=utterance,
            history=tuple(histories[-6:]),
            last_question=last_question,
            booking=facts,
            active_quote=quote,
            state=state,
            airports=airports,
        )
        gold = _turn_gold(utterance, item["gold"], turn_input)
        candidates = generate_candidates(turn_input)
        role_matches: dict[tuple[int, int], CandidateLabel] = {}
        missing: list[str] = []
        for change in gold.changes:
            if change.operation is not SlotOp.SET or change.evidence is None or change.slot is Slot.NONSTOP:
                continue
            evidence = change.evidence
            matching = [
                candidate
                for candidate in candidates
                if candidate.value == change.value
                and candidate.evidence.start < evidence.end
                and evidence.start < candidate.evidence.end
            ]
            candidate = min(matching, key=lambda item: abs(item.evidence.start - evidence.start)) if matching else None
            if candidate is None:
                missing.append(change.slot.value)
                continue
            role = _ROLE_BY_SLOT.get(change.slot, Role.NONE)
            role_matches[(candidate.evidence.start, candidate.evidence.end)] = CandidateLabel(
                role=role,
                comparison=change.comparison.value if change.comparison else None,
                basis=change.basis.value if change.basis else None,
            )
        if gold.option_ref:
            candidate = next(
                (c for c in candidates if c.kind is CandidateKind.OPTION and str(c.value) == gold.option_ref), None
            )
            if candidate:
                role_matches[(candidate.evidence.start, candidate.evidence.end)] = CandidateLabel(role=Role.OPTION_REF)
        labels = tuple(
            role_matches.get((candidate.evidence.start, candidate.evidence.end), CandidateLabel(role=Role.NONE))
            for candidate in candidates
        )
        state, _ = apply_changes(state, gold, index)
        dataset_turns.append(
            DatasetTurn(
                turn_index=index,
                input=turn_input,
                gold=gold,
                candidate_labels=labels,
                missing_candidates=tuple(missing),
                gold_state_after=state,
            )
        )
        histories.append(HistoryTurn(speaker=Speaker.PASSENGER, text=utterance))
        if item.get("agent_text"):
            histories.append(HistoryTurn(speaker=Speaker.AGENT, text=str(item["agent_text"])))

    outcome_text = str(raw.get("outcome", "book"))
    if outcome_text == "book" and state.withdrawn:
        outcome_text = "abstain_withdrawn"
    if outcome_text == "book" and dataset_turns[-1].gold.decision in (Decision.AMBIGUOUS, Decision.CONDITIONAL):
        outcome_text = "abstain_ambiguous"
    goal_state = state
    if state.unresolved:
        goal_slots = {
            slot: value
            for slot, value in state.slots.items()
            if all(item.slot is not slot for item in state.unresolved)
        }
        for slot, value in initial_state(facts).slots.items():
            goal_slots.setdefault(slot, value)
        goal_state = state.model_copy(update={"slots": goal_slots})
    final_constraints = to_constraints(goal_state)
    seed_id = f"authored-{raw['id']}"
    airports_world = tuple(Airport(id=a.id, name=a.name) for a in airports)
    world = WorldSeed(
        seed_id=seed_id,
        start=480,
        airports=airports_world,
        legs=(
            Leg(
                id=f"{seed_id}-cancelled",
                origin=facts.origin,
                destination=facts.destination,
                departs=500,
                arrives=560,
                fare_extra_minor=0,
                seats=0,
                status=LegStatus.CANCELLED,
            ),
            Leg(
                id=f"{seed_id}-alternative",
                origin=final_constraints.origin,
                destination=final_constraints.destination,
                departs=510,
                arrives=570,
                fare_extra_minor=0,
                seats=facts.party_size,
            ),
        ),
        bookings=(
            Booking(
                id=f"AB-{raw['id']}",
                passengers=tuple(f"Traveller {n + 1}" for n in range(facts.party_size)),
                origin=facts.origin,
                destination=facts.destination,
                original_leg_id=f"{seed_id}-cancelled",
            ),
        ),
    )
    return DialogueRecord(
        id=str(raw["id"]),
        split=Split.TEST_AUTHORED,
        group_id=str(raw["id"]),
        language_family="independent-authored",
        source_family=source_family,
        seed=0,
        generator_version="authored-v1",
        fingerprint=_fingerprint(raw["turns"]),
        tags=tags,
        world=world,
        booking_id=f"AB-{raw['id']}",
        goal=LatentGoal(
            stages=(GoalStage(constraints=Constraints(**final_constraints.model_dump()), trigger="start"),),
            outcome=ExpectedOutcome(outcome_text),
        ),
        turns=tuple(dataset_turns),
    )


def load_authored(path: str | Path) -> tuple[DialogueRecord, ...]:
    """Load a YAML author pack as sealed scripted cases, never as human-authored data."""
    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = loaded["scenarios"] if isinstance(loaded, dict) else loaded
    records = tuple(_record(row, source_family="coding-agent-authored") for row in rows)
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("authored scenario ids must be unique")
    return records


def import_human(path: str | Path) -> tuple[DialogueRecord, ...]:
    """Import consented JSONL cases; see fixtures/authored/README.md for the public format."""
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if raw.get("source_family") == "forked-from-run":
            raise ValueError(f"line {line_number}: a fork of a stored case is for development only")
        if raw.get("consent") is not True:
            raise ValueError(f"line {line_number}: consent must be true")
        if not str(raw.get("annotator_alias", "")).strip():
            raise ValueError(f"line {line_number}: annotator_alias is required")
        searchable = json.dumps(raw.get("turns", []), ensure_ascii=False)
        if _EMAIL.search(searchable) or _PHONE.search(searchable):
            raise ValueError(f"line {line_number}: email addresses and phone numbers are not accepted")
        rows.append(raw)
    records = tuple(_record(row, source_family="human-imported") for row in rows)
    ids = [record.id for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("human scenario ids must be unique")
    return records
