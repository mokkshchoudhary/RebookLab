"""Regression coverage for reviewed action-loop defects."""

from __future__ import annotations

import random
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_action_loop import change, make_agent, prediction, signature_responses

from rebooklab.contracts.agent import ActionType, GuardCode
from rebooklab.contracts.dialogue import (
    Basis,
    Candidate,
    CandidateHeads,
    CandidateKind,
    ChangeSet,
    Comparison,
    Decision,
    Evidence,
    HeadOutputs,
    Intent,
    Prediction,
    Role,
    Slot,
    SlotOp,
    TurnInput,
)
from rebooklab.contracts.world import Checkpoint, CommitRequest, ErrorCode, Shock, ShockKind, ToolError
from rebooklab.dialogue.agent import Agent
from rebooklab.dialogue.policy import AgentConfig
from rebooklab.tools.toolbox import ToolBox
from rebooklab.world.fixtures import load_seed
from rebooklab.world.memory import MemoryWorld


def test_unknown_commit_after_two_timeouts_is_terminal_unresolved() -> None:
    seed = load_seed("last-two-seats").model_copy(
        update={
            "shocks": tuple(
                Shock(id=f"timeout-{i}", kind=ShockKind.TOOL_TIMEOUT, checkpoint=Checkpoint.BEFORE_COMMIT, occurrence=i)
                for i in (1, 2)
            )
        }
    )
    responses = [prediction(Intent.REQUEST), prediction(Intent.CONFIRM, decision=Decision.APPROVE)]
    agent, world, _ = make_agent(responses, seed=seed)
    agent.handle_text("Find a flight.")
    result = agent.handle_text("Yes, book it.")
    assert result.action is ActionType.UNRESOLVED
    assert result.reason_codes == ("commit_outcome_unknown",)
    assert not any(event.tool.value in {"search_services", "issue_quote"} for event in result.tool_events)
    assert world.snapshot().replacements == ()


def test_the_operation_is_looked_up_until_known_before_any_second_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    lost = Shock(id="lost-response", kind=ShockKind.RESPONSE_LOST, checkpoint=Checkpoint.BEFORE_COMMIT)
    for silent, action in ((1, ActionType.BOOKED), (2, ActionType.UNRESOLVED)):
        seed = load_seed("last-two-seats").model_copy(update={"shocks": (lost,)})
        responses = [prediction(Intent.REQUEST), prediction(Intent.CONFIRM, decision=Decision.APPROVE)]
        agent, world, box = make_agent(responses, seed=seed)
        agent.handle_text("Find a flight.")
        calls: list[str] = []
        commit, find = box.commit_rebooking, box.get_operation

        def committing(request: CommitRequest, commit: Any = commit, calls: list[str] = calls) -> Any:
            calls.append("commit")
            return commit(request)

        def finding(key: str, find: Any = find, calls: list[str] = calls, silent: int = silent) -> Any:
            calls.append("find")
            timeout = ToolError(code=ErrorCode.TIMEOUT, message="No answer.")
            return (
                find(key).model_copy(update={"data": None, "error": timeout}) if len(calls) <= silent + 1 else find(key)
            )

        monkeypatch.setattr(box, "commit_rebooking", committing)
        monkeypatch.setattr(box, "get_operation", finding)
        assert agent.handle_text("Yes, book it.").action is action
        assert calls == ["commit", "find", "find"]
        assert len(world.snapshot().replacements) == 1


def test_a_message_after_the_booking_changes_nothing() -> None:
    responses = [prediction(Intent.REQUEST), prediction(Intent.CONFIRM, decision=Decision.APPROVE)]
    agent, world, _ = make_agent(responses, seed=load_seed("last-two-seats").model_copy(update={"shocks": ()}))
    agent.handle_text("Find a flight.")
    agent.handle_text("Yes, book it.")
    before = world.snapshot().replacements
    later = agent.handle_text("Thanks!")
    assert later.action is ActionType.BOOKED and "already booked" in later.reply
    assert world.snapshot().replacements == before


def test_declined_routes_are_not_reoffered_and_report_all_rejected() -> None:
    agent, _, _ = make_agent(
        [
            prediction(
                Intent.REQUEST,
                (
                    change(Slot.ARRIVAL_DEADLINE, "18:00", comparison=Comparison.INCLUSIVE),
                    change(Slot.MAX_EXTRA_MINOR, 8000, basis=Basis.PARTY),
                    change(Slot.NONSTOP, True, modality="soft"),
                ),
            ),
            prediction(Intent.REJECT, decision=Decision.REJECT),
            prediction(Intent.REJECT, decision=Decision.REJECT),
            prediction(Intent.REJECT, decision=Decision.REJECT),
        ]
    )
    a, b, c, d = (agent.handle_text(text) for text in ("Find.", "No.", "No to that.", "Reject."))
    assert a.quote_label == "D"
    assert b.quote_label != "D" and c.quote_label not in ("D", b.quote_label)
    assert d.action is ActionType.INFEASIBLE
    assert d.reason_codes == ("all_options_rejected",)
    assert "Which limit could move?" in d.reply


def test_failed_attempt_can_reoffer_same_route_with_fresh_quote() -> None:
    seed = load_seed("last-two-seats").model_copy(
        update={
            "shocks": (
                Shock(
                    id="price",
                    kind=ShockKind.PRICE_CHANGE,
                    checkpoint=Checkpoint.BEFORE_COMMIT,
                    leg_id="RL301",
                    delta_minor=100,
                ),
            )
        }
    )
    responses = [prediction(Intent.REQUEST), prediction(Intent.CONFIRM, decision=Decision.APPROVE)]
    agent, _, _ = make_agent(responses, seed=seed)
    first = agent.handle_text("Find a flight.")
    second = agent.handle_text("Yes.")
    assert second.action is ActionType.PROPOSE
    assert second.quote_label == first.quote_label
    assert second.quote is not None and second.quote.id != first.quote.id


def test_question_with_constraint_change_searches_and_question_without_change_preserves_quote() -> None:
    agent, _, _ = make_agent(
        [
            prediction(Intent.REQUEST),
            prediction(Intent.QUESTION),
            prediction(Intent.QUESTION, (change(Slot.ARRIVAL_DEADLINE, "17:30", comparison=Comparison.INCLUSIVE),)),
        ]
    )
    initial = agent.handle_text("Find.")
    answer = agent.handle_text("Can I take it?")
    revised = agent.handle_text("Could I arrive by 5:30?")
    assert answer.action is ActionType.ANSWER and answer.quote == initial.quote
    assert revised.action is ActionType.PROPOSE and revised.quote != initial.quote
    assert revised.quote_label == "D"


def test_last_question_clears_after_every_non_question_turn() -> None:
    agent, _, _ = make_agent([prediction(Intent.REQUEST), prediction(Intent.QUESTION)])
    agent.handle_text("Find.")
    agent.handle_text("Can I take it?")
    assert agent.session.last_question is None


def test_withdraw_folds_state_and_lists_withdrawn_offer() -> None:
    agent, _, _ = make_agent([prediction(Intent.REQUEST), prediction(Intent.WITHDRAW)])
    offer = agent.handle_text("Find.")
    result = agent.handle_text("Stop this request.")
    assert result.action is ActionType.CLOSED and result.state.withdrawn
    assert result.withdrawn_labels == (offer.quote_label,)


def test_low_confidence_selects_least_certain_changed_slot_and_yes_resumes() -> None:
    candidate = Candidate(kind=CandidateKind.TIME, evidence=Evidence(start=0, end=5, text="17:30"), value="17:30")
    heads = HeadOutputs(
        intent={},
        decision={},
        slot_ops={Slot.ARRIVAL_DEADLINE: {SlotOp.SET: 0.6}, Slot.MAX_EXTRA_MINOR: {SlotOp.SET: 0.9}},
        nonstop_modality={},
        candidates=(CandidateHeads(role={Role.ARRIVAL_DEADLINE: 0.5}, comparison={Comparison.INCLUSIVE: 0.4}),),
    )
    value = Prediction(
        changeset=ChangeSet(
            intent=Intent.REQUEST,
            changes=(
                change(Slot.ARRIVAL_DEADLINE, "17:30", comparison=Comparison.INCLUSIVE),
                change(Slot.MAX_EXTRA_MINOR, 8000, basis=Basis.PARTY),
            ),
        ),
        candidates=(candidate,),
        heads=heads,
        confidence=0.1,
    )
    agent, _, _ = make_agent(
        [value, prediction(Intent.CONFIRM, decision=Decision.APPROVE)], config=AgentConfig(clarify_threshold=0.5)
    )
    asked = agent.handle_text("By 5:30 with 80 pounds.")
    assert asked.asked_slot is Slot.ARRIVAL_DEADLINE
    assert "I understood arrival by 17:30" in asked.reply
    yes = agent.handle_text("Yes.")
    assert yes.action is ActionType.PROPOSE
    assert not any(item.code is GuardCode.NO_ACTIVE_QUOTE for item in yes.interventions)


def test_no_without_value_after_low_confidence_question_reasks_for_that_slot() -> None:
    low = prediction(
        Intent.REQUEST,
        (change(Slot.ARRIVAL_DEADLINE, "17:30", comparison=Comparison.INCLUSIVE),),
        confidence=0.1,
    )
    agent, _, _ = make_agent(
        [low, prediction(Intent.CORRECT, decision=Decision.REJECT)], config=AgentConfig(clarify_threshold=0.5)
    )
    first = agent.handle_text("By 5:30.")
    second = agent.handle_text("No.")
    assert first.asked_slot is Slot.ARRIVAL_DEADLINE
    assert second.action is ActionType.CLARIFY
    assert second.asked_slot is Slot.ARRIVAL_DEADLINE


def test_consent_clarifications_have_independent_counter() -> None:
    agent, _, _ = make_agent(
        [
            prediction(Intent.REQUEST),
            prediction(Intent.QUESTION),
            prediction(Intent.AMBIGUOUS),
            prediction(Intent.AMBIGUOUS),
            prediction(Intent.AMBIGUOUS),
        ]
    )
    agent.handle_text("Find.")
    agent.handle_text("Can I take it?")
    assert agent.handle_text("Maybe.").action is ActionType.CLARIFY
    assert agent.handle_text("Maybe.").action is ActionType.CLARIFY
    assert agent.handle_text("Maybe.").action is ActionType.HANDOFF


def test_approving_feasible_inactive_option_quotes_and_asks_again() -> None:
    agent, world, _ = make_agent(
        [
            prediction(
                Intent.REQUEST,
                (
                    change(Slot.ARRIVAL_DEADLINE, "18:00", comparison=Comparison.INCLUSIVE),
                    change(Slot.MAX_EXTRA_MINOR, 8000, basis=Basis.PARTY),
                ),
            ),
            prediction(Intent.CONFIRM, decision=Decision.APPROVE, option_ref="E"),
        ]
    )
    active = agent.handle_text("Find options.")
    changed = agent.handle_text("Book E.")
    assert active.quote_label != "E"
    assert changed.action is ActionType.PROPOSE and changed.quote_label == "E"
    assert changed.withdrawn_labels == (active.quote_label,)
    assert "Please confirm Option E" in changed.reply
    assert world.snapshot().replacements == ()


def test_commit_turn_has_grounded_details_and_no_active_quote_label() -> None:
    agent, _, _ = make_agent(
        [
            prediction(
                Intent.REQUEST,
                (
                    change(Slot.ARRIVAL_DEADLINE, "18:00", comparison=Comparison.INCLUSIVE),
                    change(Slot.MAX_EXTRA_MINOR, 8000, basis=Basis.PARTY),
                ),
            ),
            prediction(Intent.CONFIRM, decision=Decision.APPROVE),
        ]
    )
    agent.handle_text("Find.")
    booked = agent.handle_text("Yes.")
    assert booked.action is ActionType.BOOKED and booked.quote_label is None
    assert booked.predictor_ms > 0
    assert "RL" in booked.reply and "Arrival 17:40" in booked.reply
    assert "2 passengers" in booked.reply and "£40" in booked.reply
    assert "£40 remains unused" in booked.reply


def test_offer_after_failed_attempt_explains_failure_first_and_asks_approval() -> None:
    seed = load_seed("last-two-seats").model_copy(
        update={
            "shocks": (
                Shock(
                    id="lost-seat",
                    kind=ShockKind.LOST_SEATS,
                    checkpoint=Checkpoint.BEFORE_COMMIT,
                    leg_id="RL401",
                    seats=1,
                ),
            )
        }
    )
    agent, _, _ = make_agent(signature_responses()[:3], seed=seed)
    agent.handle_text("By 6 pm, £60 total, prefer direct.")
    agent.handle_text("Actually by 5:30 pm and £80 total.")
    result = agent.handle_text("Yes, book D.")
    assert result.action is ActionType.PROPOSE
    assert result.reply.startswith("Option D was not booked:")
    assert result.reply.endswith("Please confirm Option E at £75.")


def test_budget_exhaustion_preserves_prediction_and_interventions() -> None:
    agent, _, _ = make_agent([prediction(Intent.REQUEST, option_ref="Z")], config=AgentConfig(max_tool_calls=1))
    result = agent.handle_text("Three of us.")
    assert result.action is ActionType.UNRESOLVED
    assert result.prediction is not None and result.interventions


def test_predictor_history_is_bounded_to_contract_limit() -> None:
    agent, _, _ = make_agent([prediction(Intent.REQUEST), *[prediction(Intent.QUESTION) for _ in range(6)]])
    for text in ("Find.", "Can I take it?", "Is it direct?", "When does it leave?"):
        agent.handle_text(text)
        assert len(agent.observe("Next question?").history) <= 6


def test_preferred_connection_explains_why_no_nonstop_option_works() -> None:
    agent, _, _ = make_agent(signature_responses()[:1])
    result = agent.handle_text("By 6 pm, £60 total, prefer direct.")
    assert result.quote_label == "B"
    assert "no nonstop option meets the limits" in result.reply


class RandomScriptedPredictor:
    """Seeded random structured responses, independent of the production model."""

    model_id = "random-scripted-property-test"

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def predict(self, turn: TurnInput) -> Prediction:
        intent = self.rng.choice(tuple(Intent))
        decision = self.rng.choice(tuple(Decision))
        changes = ()
        if self.rng.random() < 0.35:
            deadline = self.rng.choice(("16:00", "17:30", "18:00"))
            changes = (change(Slot.ARRIVAL_DEADLINE, deadline, comparison=Comparison.INCLUSIVE),)
        return prediction(intent, changes, decision, confidence=self.rng.random())


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=2**16))
def test_random_episodes_preserve_action_loop_safety_invariants(seed: int) -> None:
    rng = random.Random(seed)
    base = load_seed("last-two-seats")
    legs = tuple(leg.model_copy(update={"seats": rng.randrange(0, 5)}) for leg in base.legs)
    world = MemoryWorld(base.model_copy(update={"legs": legs}))
    toolbox = ToolBox(world, "BK-1042", max_calls=24)
    agent = Agent(RandomScriptedPredictor(seed), toolbox, AgentConfig(max_turns=12, max_tool_calls=24))
    for _ in range(12):
        turn = agent.handle_text("Randomly scripted passenger turn.")
        if turn.action is ActionType.BOOKED:
            assert turn.prediction is not None
            assert turn.prediction.changeset.decision is Decision.APPROVE
            assert not any(
                item.code
                in {
                    GuardCode.INVALID_REFERENCE,
                    GuardCode.CHANGE_WITH_APPROVAL,
                    GuardCode.STALE_REFERENCE,
                    GuardCode.NO_ACTIVE_QUOTE,
                    GuardCode.CONDITIONAL_APPROVAL,
                }
                for item in turn.interventions
            )
        if turn.action in (ActionType.BOOKED, ActionType.CLOSED, ActionType.HANDOFF, ActionType.UNRESOLVED):
            break
    snapshot = world.snapshot()
    assert len(snapshot.replacements) <= 1
    assert toolbox.call_count <= 24
