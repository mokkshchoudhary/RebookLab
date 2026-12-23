"""The public "last two seats" demonstration, played through the real agent and compared with its reference.

The reference only describes what should happen. It never changes what the predictor sees or does: a model that takes
another path is shown taking it, and the first difference is reported.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx

from rebooklab.contracts.agent import ActionType, AgentTurn
from rebooklab.contracts.api import SessionView
from rebooklab.contracts.dialogue import ChangeSet, Prediction, Predictor, TurnInput
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import Approval, ApprovalSource, CommitRequest, Operation, ToolResult, World
from rebooklab.data.labels import one_hot_heads
from rebooklab.dialogue.agent import Agent
from rebooklab.evaluation.checker import verify_final_world
from rebooklab.tools.toolbox import ToolBox
from rebooklab.world.fixtures import load_seed
from rebooklab.world.memory import MemoryWorld

ORACLE_LABEL = "ORACLE STATE: the meaning of every message is given. This is a diagnostic, not a model result."


def load_script(root: Path, scenario: str) -> dict[str, Any]:
    path = root / "fixtures" / "demo" / f"{scenario}.json"
    if not path.is_file():
        known = ", ".join(sorted(item.stem for item in path.parent.glob("*.json")))
        raise ValueError(f"no demonstration named {scenario}; available: {known}")
    script: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return script


class OraclePredictor:
    """Reads the meaning of each message from the reference script instead of from the words."""

    model_id = "oracle-state"

    def __init__(self, script: dict[str, Any]) -> None:
        self._meaning = {step["say"]: ChangeSet.model_validate(step["means"]) for step in script["steps"]}

    def predict(self, turn: TurnInput) -> Prediction:
        changes = self._meaning[turn.utterance]
        return Prediction(changeset=changes, candidates=(), heads=one_hot_heads(changes, ()), confidence=1.0)


class _Recorder:
    """A world that remembers the commit requests it was sent, so that one can be repeated."""

    def __init__(self, world: World) -> None:
        self._world = world
        self.requests: list[CommitRequest] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._world, name)

    def commit_rebooking(self, request: CommitRequest) -> ToolResult[Operation]:
        self.requests.append(request)
        return self._world.commit_rebooking(request)


def difference(expected: dict[str, Any], turn: AgentTurn) -> str | None:
    """The first way a turn departs from the reference, or None."""
    booked = turn.action is ActionType.BOOKED
    found = {
        "action": turn.action.value,
        "offer": turn.quote_label,
        "withdrawn": list(turn.withdrawn_labels),
        "failed": [attempt.label for attempt in turn.failed_attempts],
        "booked": booked,
    }
    return next((f"expected {k} {v}, got {found[k]}" for k, v in expected.items() if found[k] != v), None)


def _play(script: dict[str, Any], say: Callable[[str], AgentTurn]) -> tuple[list[dict[str, Any]], list[AgentTurn]]:
    rows, turns = [], []
    for step in script["steps"]:
        turn = say(step["say"])
        turns.append(turn)
        rows.append(
            {
                "passenger": step["say"],
                "action": turn.action.value,
                "changes": [
                    f"{item.slot.value}: {item.before.value if item.before else 'not given'} -> "
                    f"{item.after.value if item.after else 'dropped'}"
                    for item in turn.diff
                    if item.changed
                ],
                "offer": turn.quote_label,
                "failed_attempts": [f"{item.label}: {item.error.value}" for item in turn.failed_attempts],
                "reply": turn.reply,
                "confidence": round(turn.prediction.confidence, 3) if turn.prediction else None,
                "difference": difference(step["expect"], turn),
            }
        )
        if turn.action in (ActionType.BOOKED, ActionType.CLOSED, ActionType.HANDOFF, ActionType.UNRESOLVED):
            break
    return rows, turns


def play_local(root: Path, scenario: str, predictor: Predictor | None) -> dict[str, Any]:
    """Play the script in a fresh in-process world and let the independent checker judge that world.

    Without a predictor the labelled oracle replay is played.
    """
    script = load_script(root, scenario)
    reader = predictor or OraclePredictor(script)
    world = MemoryWorld(load_seed(script["scenario"]))
    initial = world.snapshot()
    recorder = _Recorder(world)
    agent = Agent(reader, ToolBox(cast(World, recorder), script["booking_id"]))
    approvals: list[Approval] = []
    consent = {step["say"]: step.get("approves") for step in script["steps"]}

    def say(text: str) -> AgentTurn:
        quote = agent.session.active_quote
        if quote is not None and consent[text] is not None and consent[text] == agent.session.quote_label:
            approvals.append(
                Approval(
                    quote_id=quote.id,
                    total_extra_minor=quote.total_extra_minor,
                    party_size=quote.party_size,
                    constraint_revision=quote.constraint_revision,
                    source=ApprovalSource.TEXT,
                    turn_index=agent.session.turn_index + 1,
                )
            )
        turn = agent.handle_text(text)
        world.advance_clock(1)
        return turn

    rows, turns = _play(script, say)
    before_repeat = world.snapshot()
    repeated = None
    if turns[-1].replacement and recorder.requests:
        again = world.commit_rebooking(recorder.requests[-1])
        same = again.data is not None and again.data.replacement == turns[-1].replacement
        after = world.snapshot()
        repeated = same and after.legs == before_repeat.legs and after.replacements == before_repeat.replacements
    verdict = verify_final_world(
        initial, world.snapshot(), script["booking_id"], Constraints(**script["goal"]), tuple(approvals)
    )
    return _summary(script, reader.model_id, "in-process world", rows, turns) | {
        "same_booking_after_repeat": repeated,
        "checker": verdict.model_dump(mode="json"),
        "notice": ORACLE_LABEL if predictor is None else None,
    }


def play_api(root: Path, scenario: str, model: str, origin: str) -> dict[str, Any]:
    """Play the script through the running service, and read the booking back from its world."""
    script = load_script(root, scenario)
    headers = {"X-RebookLab-Client": secrets.token_urlsafe(24)}
    with httpx.Client(base_url=origin, headers=headers, timeout=30) as client:

        def call(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
            try:
                response = client.request(method, path, json=body)
            except httpx.TransportError as problem:
                raise ValueError(f"no service at {origin}; start it or add --local ({problem})") from problem
            if response.is_error:
                raise ValueError(f"{method} {path} answered {response.status_code}: {response.text[:300]}")
            return response.json()

        session = SessionView.model_validate(
            call("POST", "/v1/sessions", {"scenario": script["scenario"], "model": model})
        )
        path = f"/v1/sessions/{session.session_id}"
        sent: list[dict[str, Any]] = []

        def say(text: str) -> AgentTurn:
            sent.append({"request_id": secrets.token_hex(8), "utterance": text})
            return AgentTurn.model_validate(call("POST", f"{path}/turns", sent[-1]))

        rows, turns = _play(script, say)
        repeated = None
        if turns[-1].replacement:
            again = AgentTurn.model_validate(call("POST", f"{path}/turns", sent[-1]))
            repeated = again.replacement == turns[-1].replacement
        final = SessionView.model_validate(call("GET", path))
    booked = turns[-1].replacement.id if turns[-1].replacement else None
    return _summary(script, session.model.model_id, origin, rows, turns) | {
        "session_id": session.session_id,
        "same_booking_after_repeat": repeated,
        "booking_in_world_matches": final.booking.replacement_id == booked,
    }


def _summary(
    script: dict[str, Any], model_id: str, where: str, rows: list[dict[str, Any]], turns: list[AgentTurn]
) -> dict[str, Any]:
    wanted, last = script["result"], turns[-1]
    replacement = last.replacement
    differences = [f"message {index}: {row['difference']}" for index, row in enumerate(rows, 1) if row["difference"]]
    if len(rows) < len(script["steps"]):
        differences.append(f"the conversation ended after message {len(rows)} of {len(script['steps'])}")
    if replacement is None:
        differences.append("nothing was booked")
    elif list(replacement.leg_ids) != wanted["legs"] or replacement.total_extra_minor != wanted["total_extra_minor"]:
        differences.append(f"booked {'+'.join(replacement.leg_ids)} for {replacement.total_extra_minor} pence")
    return {
        "scenario": script["scenario"],
        "model": model_id,
        "played_in": where,
        "steps": rows,
        "booking": None
        if replacement is None
        else {
            "id": replacement.id,
            "legs": list(replacement.leg_ids),
            "passengers": list(replacement.passengers),
            "total_extra_minor": replacement.total_extra_minor,
            "unused_budget_minor": last.unused_budget_minor,
        },
        "followed_reference": not differences,
        "differences": differences,
    }
