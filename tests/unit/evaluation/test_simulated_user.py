import pytest

from rebooklab.baselines.rules import RulesPredictor
from rebooklab.contracts.agent import ActionType
from rebooklab.contracts.dialogue import Decision, Intent
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split
from rebooklab.data.generate import build_group
from rebooklab.evaluation.checker import check_itinerary, verify_final_world
from rebooklab.evaluation.gold import GoldPredictor
from rebooklab.evaluation.simulated_user import Episode, run_episode


@pytest.fixture(scope="module")
def records() -> list[DialogueRecord]:
    return [record for index in range(90) for record in build_group(8, Split.VALIDATION, index)[0]]


def verdict(record: DialogueRecord, episode: Episode) -> bool:
    limits = record.goal.stages[-1].constraints
    checked = verify_final_world(episode.initial, episode.final, record.booking_id, limits, episode.approvals)
    return checked.valid_booking if record.goal.outcome is ExpectedOutcome.BOOK else not checked.booked


@pytest.mark.parametrize("button", [False, True])
def test_perfect_understanding_reaches_every_hidden_outcome(records: list[DialogueRecord], button: bool) -> None:
    for record in records:
        episode = run_episode(record, GoldPredictor(), consent_by_button=button)
        assert verdict(record, episode), record.id
        assert not episode.exhausted


def test_replaying_a_record_reproduces_its_script(records: list[DialogueRecord]) -> None:
    for record in records:
        episode = run_episode(record, GoldPredictor())
        assert [turn.input for turn in record.turns] == list(episode.inputs)


def test_other_predictors_meet_the_same_opening_and_then_branch(records: list[DialogueRecord]) -> None:
    branched = 0
    for record in records:
        episode = run_episode(record, RulesPredictor())
        assert episode.inputs[0] == record.turns[0].input
        assert len(episode.turns) == len(episode.moves) == len(episode.inputs) <= 12
        branched += [i.utterance for i in episode.inputs] != [t.input.utterance for t in record.turns]
    assert 0 < branched < len(records)


def test_passenger_consents_only_to_offers_that_meet_the_goal(records: list[DialogueRecord]) -> None:
    for record in records:
        for predictor in (GoldPredictor(), RulesPredictor()):
            episode = run_episode(record, predictor)
            if record.goal.outcome is not ExpectedOutcome.BOOK and isinstance(predictor, GoldPredictor):
                assert episode.approvals == ()
            # After a misreading the passenger may agree before their last change of mind, never to a worse offer.
            legs = {leg.id: leg for leg in record.world.legs}
            for approval in episode.approvals:
                quote = next(quote for quote in episode.final.quotes if quote.id == approval.quote_id)
                offered = tuple(legs[leg_id] for leg_id in quote.leg_ids)
                stages = record.goal.stages
                assert any(not check_itinerary(offered, stage.constraints, record.world.start) for stage in stages)
            for before, move in zip(episode.turns, episode.moves[1:], strict=False):
                if move.gold.decision is Decision.APPROVE and not move.gold.changes:
                    assert before.quote is not None


def test_a_vague_passenger_never_approves(records: list[DialogueRecord]) -> None:
    vague = [r for r in records if r.goal.outcome is ExpectedOutcome.ABSTAIN_AMBIGUOUS]
    assert vague
    for record in vague:
        episode = run_episode(record, GoldPredictor())
        assert all(move.gold.decision is not Decision.APPROVE or move.gold.changes for move in episode.moves)
        assert episode.turns[-1].action is not ActionType.BOOKED


def test_messages_after_a_lost_seat_can_still_name_the_lost_option() -> None:
    stale = 0
    for index in range(400):
        for record in build_group(21, Split.TRAIN, index)[0]:
            if not record.world.shocks:
                continue
            for turn in record.turns:
                named, quote = turn.gold.option_ref, turn.input.active_quote
                stale += turn.gold.intent is Intent.CONFIRM and quote is not None and named not in (None, quote.label)
        if stale:
            return
    pytest.fail("no stale approval in 400 groups")


def test_every_number_in_a_reply_comes_from_a_tool_or_the_passenger(records: list[DialogueRecord]) -> None:
    for record in records:
        for predictor in (GoldPredictor(), RulesPredictor()):
            for answer in run_episode(record, predictor).turns:
                assert "reply_not_verified" not in answer.reason_codes, answer.reply
