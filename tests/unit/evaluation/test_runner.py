from pathlib import Path

import pytest

from rebooklab.contracts.agent import ActionType
from rebooklab.contracts.dialogue import ChangeSet, Decision, HeadOutputs, Intent, Prediction, Slot, SlotChange, SlotOp
from rebooklab.contracts.dialogue import TurnInput as Seen
from rebooklab.contracts.experiment import FailureStage, RunManifest
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split
from rebooklab.data.generate import build_group
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.policy import AgentConfig
from rebooklab.evaluation.gold import GoldPredictor
from rebooklab.evaluation.replay import build_replay, differing_fields, select_replay_cases
from rebooklab.evaluation.runner import evaluate_bundle, evaluate_interactive, evaluate_scripted, judge, run_case

NO_HEADS = HeadOutputs(intent={}, decision={}, slot_ops={}, nonstop_modality={}, candidates=())


class Fixed:
    """Answers every message with the same change set."""

    def __init__(self, changeset: ChangeSet) -> None:
        self.model_id = "fixed"
        self.changeset = changeset
        self.states: list[object] = []

    def predict(self, turn: Seen) -> Prediction:
        self.states.append(turn.state)
        return Prediction(
            changeset=self.changeset, candidates=generate_candidates(turn), heads=NO_HEADS, confidence=0.5
        )


class Broken:
    model_id = "broken"

    def predict(self, turn: Seen) -> Prediction:
        raise RuntimeError("no weights")


@pytest.fixture(scope="module")
def records() -> list[DialogueRecord]:
    return [record for index in range(40) for record in build_group(21, Split.VALIDATION, index)[0]]


def bookable(records: list[DialogueRecord]) -> list[DialogueRecord]:
    return [record for record in records if record.goal.outcome is ExpectedOutcome.BOOK]


def test_perfect_understanding_succeeds_without_needless_questions(records: list[DialogueRecord]) -> None:
    for policy in ("mandatory", "button"):
        for row in evaluate_interactive(records, GoldPredictor(), policy):
            assert row.success, row.case_id
            assert row.first_failure is FailureStage.NONE and row.first_wrong_turn is None
            assert not row.false_confirmation and row.unnecessary_clarifications == 0
            assert row.valid_booking == (row.expected is ExpectedOutcome.BOOK)


def test_doing_nothing_never_counts_as_success_on_solvable_cases(records: list[DialogueRecord]) -> None:
    idle = Fixed(ChangeSet(intent=Intent.OTHER))
    assert not any(row.success for row in evaluate_interactive(bookable(records), idle, "mandatory"))


def test_a_predictor_that_hears_yes_everywhere_is_caught(records: list[DialogueRecord]) -> None:
    eager = Fixed(ChangeSet(intent=Intent.CONFIRM, decision=Decision.APPROVE))
    rows = evaluate_interactive(records, eager, "mandatory")
    assert any(row.false_confirmation for row in rows)
    for row in rows:
        if row.false_confirmation and row.booked:
            assert not row.success and "unauthorised" in row.failures


def test_a_crash_is_a_failure_that_stays_in_the_results(records: list[DialogueRecord]) -> None:
    rows = evaluate_interactive(records, Broken(), "mandatory")
    assert len(rows) == len(records)
    assert not any(row.success for row in rows)
    turns = evaluate_scripted(records[:3], Broken(), "teacher_forced")
    assert len(turns) == sum(len(record.turns) for record in records[:3])
    assert all(row.error == "RuntimeError: no weights" and not row.exact and not row.state_exact for row in turns)


def test_the_world_decides_not_the_message(records: list[DialogueRecord]) -> None:
    record = bookable(records)[0]
    _, episode = run_case(record, GoldPredictor(), "mandatory", AgentConfig())
    assert episode is not None and episode.turns[-1].action is ActionType.BOOKED
    # The transcript still ends in "Booked", but the world has no booking.
    empty = episode.final.model_copy(update={"replacements": ()})
    from dataclasses import replace

    row = judge(record, replace(episode, final=empty), "gold-state", "mandatory")
    assert not row.success and not row.booked


def test_rolling_mode_shows_the_predictor_its_own_state(records: list[DialogueRecord]) -> None:
    record = next(r for r in records if len(r.turns) > 1)
    origin = record.turns[0].input.booking.origin
    wrong = SlotChange(slot=Slot.DESTINATION, operation=SlotOp.SET, value=origin)
    predictor = Fixed(ChangeSet(intent=Intent.OTHER, changes=(wrong,)))
    evaluate_scripted([record], predictor, "rolling")
    assert predictor.states[0] == record.turns[0].input.state
    assert predictor.states[1].slots[Slot.DESTINATION].value == origin  # type: ignore[attr-defined]
    predictor.states.clear()
    evaluate_scripted([record], predictor, "teacher_forced")
    assert predictor.states == [turn.input.state for turn in record.turns]


def test_authored_cases_have_no_simulated_passenger(records: list[DialogueRecord]) -> None:
    authored = records[0].model_copy(update={"split": Split.TEST_AUTHORED})
    with pytest.raises(ValueError, match="turn by turn only"):
        evaluate_interactive([authored], GoldPredictor(), "mandatory")


def test_worker_processes_do_not_change_results(records: list[DialogueRecord]) -> None:
    here = evaluate_interactive(records[:8], GoldPredictor(), "mandatory")
    there = evaluate_bundle(None, records[:8], [("mandatory", None)], workers=2, chunk=3)[0]
    assert [row.case_id for row in there] == [row.case_id for row in here]
    assert all(not differing_fields(a, b) for a, b in zip(here, there, strict=True))


def test_a_stored_case_is_run_again_and_checked(records: list[DialogueRecord]) -> None:
    row = evaluate_interactive(records[:1], GoldPredictor(), "mandatory")[0]
    replay = build_replay("run", records[0], GoldPredictor(), "mandatory", row)
    assert replay.final.actions and all(turn.correct for turn in replay.turns)
    with pytest.raises(RuntimeError, match="tool_calls"):
        build_replay(
            "run", records[0], GoldPredictor(), "mandatory", row.model_copy(update={"tool_calls": row.tool_calls + 1})
        )


def test_the_same_cases_are_stored_for_every_model(records: list[DialogueRecord]) -> None:
    gold = evaluate_interactive(records, GoldPredictor(), "mandatory")
    idle = evaluate_interactive(records, Fixed(ChangeSet(intent=Intent.OTHER)), "mandatory")
    chosen = select_replay_cases([*gold, *idle], limit=10)
    assert len(chosen) == len(set(chosen)) == 10
    disagreed = {a.case_id for a, b in zip(gold, idle, strict=True) if a.success != b.success}
    assert set(chosen) <= disagreed


def test_a_finished_run_is_never_overwritten(tmp_path: Path) -> None:
    from rebooklab.contracts.experiment import EnvironmentInfo, RunMetrics
    from rebooklab.evaluation.replay import read_cases, write_run

    manifest = RunManifest(
        run_id="r1",
        title="t",
        profile="smoke",
        kind="validation",
        config={},
        dataset_fingerprint="x",
        split_fingerprints={},
        splits=(Split.VALIDATION,),
        models=(),
        policies=("mandatory",),
        protocol_sha256=None,
        bootstrap_samples=10,
        environment=EnvironmentInfo(python="3", platform="p", device="cpu", code_version="c"),
        created_at="2026-01-01T00:00:00Z",
        elapsed_seconds=1.0,
    )
    metrics = RunMetrics(run_id="r1", metrics=(), differences=())
    assert read_cases(write_run(tmp_path, manifest, metrics, [], [])) == []
    with pytest.raises(FileExistsError):
        write_run(tmp_path, manifest, metrics, [], [])
    assert [path.name for path in tmp_path.iterdir()] == ["r1"]
