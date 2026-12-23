"""Action-loop tests use ScriptedPredictor, a hand-authored test double rather than a trained model."""

from __future__ import annotations

from collections import deque

import pytest

from rebooklab.contracts.agent import ActionType, GuardCode
from rebooklab.contracts.dialogue import (
    Basis,
    ChangeSet,
    Comparison,
    Decision,
    HeadOutputs,
    Intent,
    Prediction,
    Slot,
    SlotChange,
    SlotOp,
)
from rebooklab.contracts.world import Checkpoint, ErrorCode, SearchRequest, Shock, ShockKind
from rebooklab.dialogue.agent import Agent
from rebooklab.dialogue.policy import AgentConfig
from rebooklab.dialogue.session import AgentSession
from rebooklab.tools.toolbox import ToolBox, ToolBudgetExhausted
from rebooklab.world.fixtures import load_seed
from rebooklab.world.memory import MemoryWorld


def prediction(
    intent: Intent,
    changes: tuple[SlotChange, ...] = (),
    decision: Decision = Decision.NONE,
    option_ref: str | None = None,
    confidence: float = 0.99,
) -> Prediction:
    return Prediction(
        changeset=ChangeSet(intent=intent, changes=changes, decision=decision, option_ref=option_ref),
        candidates=(),
        heads=HeadOutputs(intent={}, decision={}, slot_ops={}, nonstop_modality={}, candidates=()),
        confidence=confidence,
    )


class ScriptedPredictor:
    """Explicit test double: every response is a manually-authored structured prediction."""

    model_id = "scripted-test-double"

    def __init__(self, responses: list[Prediction]) -> None:
        self.responses = deque(responses)

    def predict(self, turn) -> Prediction:
        return self.responses.popleft()


def change(slot: Slot, value: str | int | bool | None, **kwargs) -> SlotChange:
    return SlotChange(slot=slot, operation=SlotOp.SET, value=value, **kwargs)


def make_agent(responses: list[Prediction], *, seed=None, config: AgentConfig | None = None):
    source = seed or load_seed("last-two-seats")
    world = MemoryWorld(source)
    box = ToolBox(world, "BK-1042", max_calls=(config.max_tool_calls if config else 24))
    return Agent(ScriptedPredictor(responses), box, config or AgentConfig()), world, box


def signature_responses() -> list[Prediction]:
    return [
        prediction(
            Intent.REQUEST,
            (
                change(Slot.ARRIVAL_DEADLINE, "18:00", comparison=Comparison.INCLUSIVE),
                change(Slot.MAX_EXTRA_MINOR, 6000, basis=Basis.PARTY),
                change(Slot.NONSTOP, True, modality="soft"),
            ),
        ),
        prediction(
            Intent.REVISE,
            (
                change(Slot.ARRIVAL_DEADLINE, "17:30", comparison=Comparison.INCLUSIVE),
                change(Slot.MAX_EXTRA_MINOR, 8000, basis=Basis.PARTY),
            ),
        ),
        prediction(Intent.CONFIRM, decision=Decision.APPROVE, option_ref="D"),
        prediction(Intent.CONFIRM, decision=Decision.APPROVE, option_ref="D"),
        prediction(Intent.CONFIRM, decision=Decision.APPROVE, option_ref="E"),
    ]


def test_signature_demo_lost_seat_replans_and_requires_fresh_consent() -> None:
    agent, world, _box = make_agent(signature_responses())
    first = agent.handle_text("By 6 pm, Â£60 total, prefer direct.")
    assert first.action is ActionType.PROPOSE
    assert first.quote_label == "B"
    assert "No seats have been booked." in first.reply

    revised = agent.handle_text("Actually by 5:30 pm and Â£80 total.")
    assert revised.action is ActionType.PROPOSE
    assert revised.quote_label == "D"
    assert revised.withdrawn_labels == ("B",)
    assert revised.state.slots[Slot.ORIGIN].value == "ALD"
    assert revised.state.slots[Slot.DESTINATION].value == "BRK"
    assert revised.state.slots[Slot.PARTY_SIZE].value == 2
    assert revised.state.slots[Slot.NONSTOP].modality.value == "soft"
    diff_by_slot = {item.slot: item for item in revised.diff}
    assert diff_by_slot[Slot.ARRIVAL_DEADLINE].changed
    assert diff_by_slot[Slot.ORIGIN].changed is False
    assert diff_by_slot[Slot.DESTINATION].changed is False
    assert diff_by_slot[Slot.PARTY_SIZE].changed is False

    failed = agent.handle_text("Yes, book D.")
    assert failed.action is ActionType.PROPOSE
    assert failed.failed_attempts[0].label == "D"
    assert failed.quote_label == "E"
    assert failed.quote.total_extra_minor == 7500
    assert world.snapshot().replacements == ()
    assert failed.failed_attempts[0].error.value == "insufficient_seats"

    stale = agent.handle_text("Yes to D.")
    assert stale.action is ActionType.ANSWER
    assert any(item.code is GuardCode.STALE_REFERENCE for item in stale.interventions)
    assert world.snapshot().replacements == ()
    assert agent.session.active_quote is not None
    assert agent.session.quote_label == "E"

    booked = agent.handle_text("Yes, book E for both of us for Â£75.")
    assert booked.action is ActionType.BOOKED
    assert booked.replacement is not None
    assert booked.replacement.leg_ids == ("RL501", "RL502")
    assert booked.unused_budget_minor == 500
    assert len(world.snapshot().replacements) == 1
    assert [leg.seats for leg in world.snapshot().legs if leg.id in ("RL501", "RL502")] == [5, 2]

    repeated = agent.confirm_quote("Q-0003", booked.state.revision, "BK-1042:Q-0003")
    assert repeated.action is ActionType.BOOKED
    assert repeated.replacement is not None
    assert repeated.replacement.id == booked.replacement.id
    assert len(world.snapshot().replacements) == 1
    assert world.snapshot().actions[-1].detail.get("replay") is True


@pytest.mark.parametrize(
    ("reply", "intent", "decision"),
    [
        ("Can I take it?", Intent.QUESTION, Decision.NONE),
        ("Hmm.", Intent.OTHER, Decision.NONE),
        ("Yes if cheaper.", Intent.CONFIRM, Decision.CONDITIONAL),
        ("Maybe.", Intent.AMBIGUOUS, Decision.AMBIGUOUS),
    ],
)
def test_non_approval_responses_never_commit(reply: str, intent: Intent, decision: Decision) -> None:
    agent, world, _ = make_agent(
        [
            prediction(Intent.REQUEST),
            prediction(intent, decision=decision),
        ]
    )
    offer = agent.handle_text("Find a flight.")
    assert offer.action is ActionType.PROPOSE
    turn = agent.handle_text(reply)
    assert turn.action in (ActionType.ANSWER, ActionType.CLARIFY, ActionType.INFEASIBLE)
    assert world.snapshot().replacements == ()


def test_change_with_approval_requotes_without_commit() -> None:
    agent, world, _ = make_agent(
        [
            prediction(Intent.REQUEST),
            prediction(
                Intent.REVISE,
                (change(Slot.ARRIVAL_DEADLINE, "17:00", comparison=Comparison.INCLUSIVE),),
                Decision.APPROVE,
            ),
        ]
    )
    agent.handle_text("Find an option.")
    turn = agent.handle_text("By 5 pm, yes.")
    assert any(item.code is GuardCode.CHANGE_WITH_APPROVAL for item in turn.interventions)
    assert turn.action in (ActionType.PROPOSE, ActionType.INFEASIBLE)
    assert world.snapshot().replacements == ()


def test_response_lost_is_recovered_by_operation_lookup() -> None:
    base = load_seed("last-two-seats")
    shock = Shock(id="lost-response", kind=ShockKind.RESPONSE_LOST, checkpoint=Checkpoint.BEFORE_COMMIT)
    seed = base.model_copy(update={"shocks": (shock,)})
    agent, world, _ = make_agent(
        [prediction(Intent.REQUEST), prediction(Intent.CONFIRM, decision=Decision.APPROVE)], seed=seed
    )
    offer = agent.handle_text("Find a flight.")
    booked = agent.handle_text("Yes, book it.")
    assert offer.action is ActionType.PROPOSE
    assert booked.action is ActionType.BOOKED
    assert len(world.snapshot().replacements) == 1
    assert any(event.tool.value == "get_operation" for event in booked.tool_events)


def test_expired_or_invalid_button_confirmation_never_writes() -> None:
    agent, world, _ = make_agent([prediction(Intent.REQUEST)])
    offer = agent.handle_text("Find a flight.")
    assert offer.quote is not None
    rejected = agent.confirm_quote(offer.quote.id, offer.state.revision + 1, "wrong-key")
    assert rejected.action is ActionType.CLARIFY
    assert world.snapshot().replacements == ()


def test_tool_timeout_retries_same_commit_key_safely() -> None:
    seed = load_seed("last-two-seats")
    timeout = Shock(id="commit-timeout", kind=ShockKind.TOOL_TIMEOUT, checkpoint=Checkpoint.BEFORE_COMMIT)
    agent, world, _ = make_agent(
        [prediction(Intent.REQUEST), prediction(Intent.CONFIRM, decision=Decision.APPROVE)],
        seed=seed.model_copy(update={"shocks": (timeout,)}),
    )
    agent.handle_text("Find a flight.")
    booked = agent.handle_text("Yes, book it.")
    assert booked.action is ActionType.BOOKED
    assert len(world.snapshot().replacements) == 1
    assert [event.error for event in booked.tool_events if event.error is ErrorCode.TIMEOUT]


@pytest.mark.parametrize(
    "shock",
    [
        Shock(
            id="fare-change",
            kind=ShockKind.PRICE_CHANGE,
            checkpoint=Checkpoint.BEFORE_COMMIT,
            leg_id="RL301",
            delta_minor=100,
        ),
        Shock(id="expire-at-commit", kind=ShockKind.EXPIRED_QUOTE, checkpoint=Checkpoint.BEFORE_COMMIT),
    ],
)
def test_stale_price_or_expired_quote_requires_a_new_offer_and_consent(shock: Shock) -> None:
    seed = load_seed("last-two-seats").model_copy(update={"shocks": (shock,)})
    agent, world, _ = make_agent(
        [
            prediction(Intent.REQUEST),
            prediction(Intent.CONFIRM, decision=Decision.APPROVE),
            prediction(Intent.CONFIRM, decision=Decision.APPROVE),
        ],
        seed=seed,
    )
    first = agent.handle_text("Find a flight.")
    failure = agent.handle_text("Yes, book it.")
    assert first.action is ActionType.PROPOSE
    assert failure.action is ActionType.PROPOSE
    assert failure.failed_attempts
    assert failure.quote is not None and failure.quote.id != first.quote.id
    assert world.snapshot().replacements == ()
    final = agent.handle_text("Yes, book the new offer.")
    assert final.action is ActionType.BOOKED
    assert len(world.snapshot().replacements) == 1


def test_impossible_world_reports_binding_and_party_mismatch_hands_off() -> None:
    base = load_seed("last-two-seats")
    impossible = base.model_copy(update={"legs": tuple(leg.model_copy(update={"seats": 0}) for leg in base.legs)})
    agent, _, _ = make_agent([prediction(Intent.REQUEST)], seed=impossible)
    turn = agent.handle_text("Find a flight.")
    assert turn.action is ActionType.INFEASIBLE
    assert turn.binding

    mismatch, mismatch_world, _ = make_agent(
        [
            prediction(Intent.REVISE, (change(Slot.PARTY_SIZE, 3),)),
            prediction(Intent.REVISE, (change(Slot.PARTY_SIZE, 3),)),
        ]
    )
    assert mismatch.handle_text("There are three of us.").action is ActionType.CLARIFY
    assert mismatch.handle_text("Three people.").action is ActionType.HANDOFF
    assert mismatch_world.snapshot().replacements == ()


def test_toolbox_scope_and_budget_are_enforced_before_world_calls() -> None:
    world = MemoryWorld(load_seed("last-two-seats"))
    toolbox = ToolBox(world, "BK-1042", max_calls=2)
    before = world.snapshot()
    forbidden = toolbox.get_booking("another-booking")
    assert forbidden.error and forbidden.error.code is ErrorCode.FORBIDDEN
    assert world.snapshot() == before
    toolbox.get_booking("BK-1042")
    with pytest.raises(ToolBudgetExhausted):
        toolbox.search_services(SearchRequest(origin="ALD", destination="BRK"))


def test_repeated_ambiguity_hands_off_and_low_confidence_yes_continues_search() -> None:
    low, world, _ = make_agent(
        [prediction(Intent.REQUEST, confidence=0.1), prediction(Intent.CONFIRM, decision=Decision.APPROVE)],
        config=AgentConfig(clarify_threshold=0.5),
    )
    question = low.handle_text("Find a flight.")
    assert question.action is ActionType.CLARIFY
    assert any(item.code is GuardCode.LOW_CONFIDENCE for item in question.interventions)
    continued = low.handle_text("Yes.")
    assert continued.action is ActionType.PROPOSE
    assert world.snapshot().replacements == ()

    repeated, _, _ = make_agent([prediction(Intent.AMBIGUOUS)] * 3)
    assert repeated.handle_text("Maybe.").action is ActionType.CLARIFY
    assert repeated.handle_text("Maybe.").action is ActionType.CLARIFY
    assert repeated.handle_text("Maybe.").action is ActionType.HANDOFF


def test_session_json_round_trip_preserves_future_turns() -> None:
    responses = [prediction(Intent.REQUEST), prediction(Intent.QUESTION)]
    left, _, _ = make_agent(responses.copy())
    first = left.handle_text("Find a flight.")
    encoded = left.session.model_dump_json()
    restored = AgentSession.model_validate_json(encoded)
    right, _, right_box = make_agent([], seed=load_seed("last-two-seats"))
    right = Agent(ScriptedPredictor([prediction(Intent.QUESTION)]), right_box, session=restored)
    left_second = left.handle_text("What is the current offer?")
    right_second = right.handle_text("What is the current offer?")
    assert first.action is ActionType.PROPOSE
    assert left_second.action == right_second.action
    assert left_second.reply == right_second.reply
    assert left_second.state == right_second.state


@pytest.mark.parametrize("claim", ["£999", "17:55", "RL999", "12 minutes"])
def test_verify_reply_rejects_an_invented_fact(claim: str) -> None:
    from rebooklab.dialogue.render import verify_reply

    facts = {"£75", "17:20", "RL501", "90 minutes"}
    verify_reply("RL501 arrives 17:20 after 90 minutes for £75.", facts)
    with pytest.raises(ValueError, match=claim):
        verify_reply(f"RL501 arrives 17:20 for £75. {claim}.", facts)


def test_a_reply_with_an_invented_price_never_reaches_the_passenger(monkeypatch: pytest.MonkeyPatch) -> None:
    from rebooklab.dialogue import render

    monkeypatch.setattr(render, "offer_text", lambda *_: "Option A for £1.")
    agent, _, _ = make_agent([prediction(Intent.REQUEST)])
    offer = agent.handle_text("Find a flight.")
    assert offer.reply == render.UNVERIFIED
    assert "reply_not_verified" in offer.reason_codes
