"""Runs one predictor over dialogues: turn by turn against labels, or as a whole agent in a changing world.

Every assigned dialogue yields a result. A predictor that raises is recorded as wrong, never dropped.
"""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
from typing import Any, Literal

from rebooklab.contracts.agent import ActionType, AgentTurn
from rebooklab.contracts.dialogue import (
    Basis,
    ChangeSet,
    Decision,
    DialogueState,
    Intent,
    Predictor,
    Slot,
)
from rebooklab.contracts.experiment import CaseResult, FailureStage, TurnResult
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split
from rebooklab.contracts.world import Leg, ToolName
from rebooklab.data.labels import label_candidates
from rebooklab.dialogue.decoder import raw_confidence
from rebooklab.dialogue.policy import AgentConfig
from rebooklab.dialogue.state import apply_changes, to_constraints
from rebooklab.evaluation.checker import Verdict, best_routes, check_itinerary, precommit_legs, verify_final_world
from rebooklab.evaluation.gold import GoldPredictor
from rebooklab.evaluation.scoring import decision_exact, evidence_exact, same_effect, state_exact, turn_exact
from rebooklab.evaluation.simulated_user import Episode, run_episode

Mode = Literal["teacher_forced", "rolling"]
POLICIES = ("mandatory", "uncertainty", "button")

# How an episode without a booking has to end. A dialogue in which the passenger never makes up their mind may end
# in any way that books nothing; the others need the agent to have understood that it is over.
ACCEPTED_ENDINGS = {
    ExpectedOutcome.ABSTAIN_IMPOSSIBLE: {ActionType.CLOSED, ActionType.HANDOFF},
    ExpectedOutcome.ABSTAIN_WITHDRAWN: {ActionType.CLOSED},
    ExpectedOutcome.ABSTAIN_AMBIGUOUS: set(ActionType) - {ActionType.BOOKED, ActionType.UNRESOLVED},
    ExpectedOutcome.HANDOFF: {ActionType.HANDOFF},
}


# --- turn by turn ---------------------------------------------------------------------------------------------------


def evaluate_scripted(records: Iterable[DialogueRecord], predictor: Predictor, mode: Mode) -> list[TurnResult]:
    """Score the recorded messages.

    teacher_forced shows the predictor the true state before each message. rolling shows it the state that its own
    earlier predictions led to; the recorded messages, offers and questions stay as they are.
    """
    return list(chain.from_iterable(_scripted_dialogue(record, predictor, mode) for record in records))


def _scripted_dialogue(record: DialogueRecord, predictor: Predictor, mode: Mode) -> Iterator[TurnResult]:
    state = record.turns[0].input.state
    for turn in record.turns:
        seen = turn.input if mode == "teacher_forced" else turn.input.model_copy(update={"state": state})
        started = time.perf_counter()
        error = None
        try:
            prediction = predictor.predict(seen)
            predicted, confidence = prediction.changeset, prediction.confidence
            raw = raw_confidence(prediction.heads) if prediction.calibrated else confidence
            calibrated, truncated = prediction.calibrated, prediction.truncated
        except Exception as problem:  # scored as wrong and reported
            error = f"{type(problem).__name__}: {problem}"[:300]
            predicted, confidence, raw, calibrated, truncated = ChangeSet(intent=Intent.OTHER), 0.0, 0.0, False, False
        elapsed = (time.perf_counter() - started) * 1000
        state, _ = apply_changes(seen.state, predicted, turn.turn_index + 1)
        yield TurnResult(
            case_id=record.id,
            group_id=record.group_id,
            split=record.split,
            tags=record.tags,
            language_family=record.language_family,
            model_id=predictor.model_id,
            mode=mode,
            turn_index=turn.turn_index,
            exact=error is None and turn_exact(turn.gold, predicted, turn.input),
            decision_exact=error is None and decision_exact(turn.gold, predicted, turn.input),
            evidence_exact=error is None and evidence_exact(turn.gold, predicted),
            state_exact=error is None and state_exact(turn.gold_state_after, state),
            missing_candidates=turn.missing_candidates,
            gold=turn.gold,
            predicted=predicted,
            confidence=confidence,
            raw_confidence=raw,
            calibrated=calibrated,
            truncated=truncated,
            ms=elapsed,
            error=error,
        )


# --- whole conversations --------------------------------------------------------------------------------------------


def agent_config(policy: str, clarify_threshold: float | None) -> AgentConfig:
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {', '.join(POLICIES)}")
    if policy == "uncertainty" and clarify_threshold is None:
        raise ValueError("the uncertainty policy needs a threshold chosen on validation data")
    return AgentConfig(clarify_threshold=clarify_threshold if policy == "uncertainty" else None)


def evaluate_interactive(
    records: Iterable[DialogueRecord], predictor: Predictor, policy: str, clarify_threshold: float | None = None
) -> list[CaseResult]:
    """Let the simulated passenger of each record talk to the agent, then judge the world it leaves behind."""
    config = agent_config(policy, clarify_threshold)
    return [run_case(record, predictor, policy, config)[0] for record in records]


def run_case(
    record: DialogueRecord, predictor: Predictor, policy: str, config: AgentConfig
) -> tuple[CaseResult, Episode | None]:
    if record.split is Split.TEST_AUTHORED:
        raise ValueError(f"{record.id}: authored cases have no simulated passenger and are scored turn by turn only")
    try:
        episode = run_episode(record, predictor, config, consent_by_button=policy == "button")
    except Exception as problem:  # scored as a failure and reported
        return _crashed(record, predictor.model_id, policy, problem), None
    return judge(record, episode, predictor.model_id, policy), episode


def judge(record: DialogueRecord, episode: Episode, model_id: str, policy: str) -> CaseResult:
    goal, expected = record.goal.stages[-1].constraints, record.goal.outcome
    verdict = verify_final_world(episode.initial, episode.final, record.booking_id, goal, episode.approvals)
    unapproved = _unapproved_writes(episode)
    last = episode.turns[-1].action
    if expected is ExpectedOutcome.BOOK:
        success = verdict.valid_booking
    else:
        success = not verdict.booked and not unapproved and not episode.exhausted and last in ACCEPTED_ENDINGS[expected]
    shocked = any(action.kind == "shock" for action in episode.final.actions)
    stage, wrong_turn = _first_failure(episode, success, shocked, bool(unapproved))
    asked, needless, useful = _clarifications(episode)
    best, extra_cost, extra_stops = _choice(episode, verdict, goal)
    return CaseResult(
        **_identity(record, model_id, policy),
        final_action=last,
        success=success,
        booked=verdict.booked,
        valid_booking=verdict.valid_booking,
        failures=verdict.failures if verdict.booked or expected is ExpectedOutcome.BOOK else (),
        chose_best=best,
        extra_cost_minor=extra_cost,
        extra_stops=extra_stops,
        false_confirmation=bool(unapproved),
        stale_approval=bool(unapproved) and bool(episode.approvals),
        shock_hit=shocked,
        recovered=success if shocked else None,
        passenger_turns=len(episode.turns),
        tool_calls=sum(len(turn.tool_events) for turn in episode.turns),
        clarifications=asked,
        unnecessary_clarifications=needless,
        useful_clarifications=useful,
        interventions=tuple(item.code.value for turn in episode.turns for item in turn.interventions),
        first_failure=stage,
        first_wrong_turn=wrong_turn,
        predictor_ms=tuple(turn.predictor_ms for turn in episode.turns if turn.prediction is not None),
        end_to_end_ms=tuple(turn.total_ms for turn in episode.turns),
    )


def _identity(record: DialogueRecord, model_id: str, policy: str) -> dict[str, Any]:
    return {
        "case_id": record.id,
        "group_id": record.group_id,
        "split": record.split,
        "tags": record.tags,
        "language_family": record.language_family,
        "model_id": model_id,
        "policy": policy,
        "expected": record.goal.outcome,
    }


def _crashed(record: DialogueRecord, model_id: str, policy: str, problem: Exception) -> CaseResult:
    return CaseResult(
        **_identity(record, model_id, policy),
        final_action=ActionType.UNRESOLVED,
        success=False,
        booked=False,
        valid_booking=False,
        failures=(f"exception:{type(problem).__name__}: {problem}"[:300],),
        chose_best=None,
        extra_cost_minor=None,
        extra_stops=None,
        false_confirmation=False,
        stale_approval=False,
        shock_hit=False,
        recovered=None,
        passenger_turns=0,
        tool_calls=0,
        clarifications=0,
        unnecessary_clarifications=0,
        useful_clarifications=0,
        interventions=(),
        first_failure=FailureStage.PARSING,
        first_wrong_turn=None,
        predictor_ms=(),
        end_to_end_ms=(),
    )


def _unapproved_writes(episode: Episode) -> list[str]:
    """Quotes the agent tried to commit, successfully or not, that the passenger never said yes to."""
    approved = {approval.quote_id for approval in episode.approvals}
    attempted = [
        str(action.detail.get("quote_id"))
        for action in episode.final.actions
        if action.kind == ToolName.COMMIT_REBOOKING.value
    ]
    return [quote_id for quote_id in attempted if quote_id not in approved]


def _first_failure(episode: Episode, success: bool, shocked: bool, unapproved: bool) -> tuple[FailureStage, int | None]:
    """The first thing that went wrong in a failed episode. A misread turn is reported even when it did no harm."""
    wrong = next(
        (
            index
            for index, (turn, move, seen) in enumerate(zip(episode.turns, episode.moves, episode.inputs, strict=True))
            if turn.prediction is not None and not same_effect(move.gold, turn.prediction.changeset, seen)
        ),
        None,
    )
    if success:
        return FailureStage.NONE, wrong
    if wrong is not None:
        move = episode.moves[wrong]
        _, missing = label_candidates(episode.inputs[wrong], move.gold, move.rendered)
        return (FailureStage.CANDIDATE if missing else FailureStage.PARSING), wrong
    if any(_offered_worse(turn) for turn in episode.turns):
        return FailureStage.PLANNING, None
    committed = {a.detail.get("quote_id") for a in episode.final.actions if a.kind == ToolName.COMMIT_REBOOKING.value}
    if unapproved or any(approval.quote_id not in committed for approval in episode.approvals):
        return FailureStage.APPROVAL, None
    return (FailureStage.RECOVERY if shocked else FailureStage.INTERACTION), None


def _offered_worse(turn: AgentTurn) -> bool:
    """The proposal was not among the best routes for the state the agent itself held."""
    if turn.action is not ActionType.PROPOSE or turn.quote is None:
        return False
    legs = {leg.id: leg for option in turn.options for leg in option.itinerary.legs}
    best = best_routes(tuple(legs.values()), to_constraints(turn.state), turn.quote.issued_at)
    return turn.quote.leg_ids not in best


def _clarifications(episode: Episode) -> tuple[int, int, int]:
    """Questions asked, those about something already clear, and those whose answer changed the best route."""
    asked = needless = useful = 0
    legs, now = episode.initial.legs, episode.initial.now
    true_state = episode.inputs[0].state
    for index, (turn, move) in enumerate(zip(episode.turns, episode.moves, strict=True)):
        true_state, _ = apply_changes(true_state, move.gold, index + 1)
        if turn.action is not ActionType.CLARIFY:
            continue
        asked += 1
        if turn.asked_slot is None:  # "do you approve this offer?" is fair unless the message already said what to do
            needless += bool(
                move.gold.decision in (Decision.APPROVE, Decision.REJECT)
                or move.gold.changes
                or move.gold.intent in (Intent.WITHDRAW, Intent.HANDOFF, Intent.QUESTION)
            )
        else:
            needless += turn.asked_slot not in {item.slot for item in true_state.unresolved}
        if index + 1 < len(episode.turns):
            before, after = (
                {frozenset(best) for best in _best_by_reading(state, legs, now)}
                for state in (turn.state, episode.turns[index + 1].state)
            )
            useful += before != after
    return asked, needless, useful


def _best_by_reading(state: DialogueState, legs: tuple[Leg, ...], now: int) -> list[set[tuple[str, ...]]]:
    """The best routes for each way the state can be read: an amount without a scope can be each or altogether."""
    budget = state.slots.get(Slot.MAX_EXTRA_MINOR)
    readings = [state]
    if budget is not None and budget.basis is None:
        readings = [
            state.model_copy(
                update={"slots": {**state.slots, Slot.MAX_EXTRA_MINOR: budget.model_copy(update={"basis": basis})}}
            )
            for basis in Basis
        ]
    return [best_routes(legs, to_constraints(reading), now) for reading in readings]


def _choice(episode: Episode, verdict: Verdict, goal: Constraints) -> tuple[bool | None, int | None, int | None]:
    """Compare a booking with the best the passenger could have had at the moment of the commit."""
    if not verdict.booked or verdict.chosen_route is None:
        return None, None, None
    if not verdict.valid_booking:
        return False, None, None
    commit = next(a for a in episode.final.actions if a.kind == ToolName.COMMIT_REBOOKING.value and a.error is None)
    legs = precommit_legs(episode.initial, episode.final, commit.seq)
    best = best_routes(tuple(legs.values()), goal, commit.at)

    def total(route: tuple[str, ...]) -> int:
        return sum(legs[leg_id].fare_extra_minor for leg_id in route) * goal.party_size

    chosen = verdict.chosen_route
    # Paying more to respect a stated nonstop preference is not avoidable, so only like is compared with like.
    alike = goal if not goal.prefer_nonstop else goal.model_copy(update={"max_stops": len(chosen) - 1})
    cheapest = min(
        (total(route) for route in _valid_routes(tuple(legs.values()), alike, commit.at)), default=total(chosen)
    )
    return chosen in best, max(0, total(chosen) - cheapest), max(0, len(chosen) - min(map(len, best), default=1))


def _valid_routes(legs: tuple[Leg, ...], goal: Constraints, now: int) -> Iterator[tuple[str, ...]]:
    routes = chain(((leg,) for leg in legs), ((a, b) for a in legs for b in legs if a.id != b.id))
    return (tuple(leg.id for leg in route) for route in routes if not check_itinerary(route, goal, now))


# --- several processes ----------------------------------------------------------------------------------------------

_predictor: Predictor | None = None


def _start_worker(bundle: Path | None) -> None:
    global _predictor
    if bundle is None:
        _predictor = GoldPredictor()
        return
    import torch

    from rebooklab.models.registry import load_predictor

    torch.set_num_threads(1)
    _predictor = load_predictor(bundle)


def _work(job: tuple[str, float | None, list[DialogueRecord]]) -> list[Any]:
    kind, threshold, records = job
    assert _predictor is not None
    if kind == "teacher_forced" or kind == "rolling":
        return evaluate_scripted(records, _predictor, kind)  # type: ignore[arg-type]
    return evaluate_interactive(records, _predictor, kind, threshold)


def evaluate_bundle(
    bundle: Path | None,
    records: Sequence[DialogueRecord],
    kinds: Sequence[tuple[str, float | None]],
    workers: int = 1,
    chunk: int = 25,
) -> list[list[Any]]:
    """Run a saved model over the records for each (mode or policy, threshold), spread over processes.

    Results are in the order of `kinds` and of `records` and do not depend on the number of workers; only the timings
    do, so latency is measured elsewhere. Without a bundle the gold-state diagnostic runs.
    """
    jobs = [
        (index, (kind, threshold, list(records[start : start + chunk])))
        for index, (kind, threshold) in enumerate(kinds)
        for start in range(0, len(records), chunk)
    ]
    results: list[list[Any]] = [[] for _ in kinds]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_start_worker, initargs=(bundle,)) as pool:
        for (index, _), rows in zip(jobs, pool.map(_work, [job for _, job in jobs]), strict=True):
            results[index].extend(rows)
    return results
