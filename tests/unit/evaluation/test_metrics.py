import random

import pytest

from rebooklab.contracts.agent import ActionType
from rebooklab.contracts.dialogue import ChangeSet, Decision, Intent
from rebooklab.contracts.experiment import CaseResult, FailureStage, MetricValue, TurnResult
from rebooklab.contracts.scenario import ExpectedOutcome, Split, Tag
from rebooklab.evaluation.bootstrap import GroupBootstrap
from rebooklab.evaluation.metrics import (
    Arm,
    Bootstraps,
    compute_metrics,
    confusion_matrices,
    latency_percentiles,
    macro_f1,
    paired_differences,
    reliability_tables,
)


def case(case_id: str, success: bool, model: str = "a", **changes: object) -> CaseResult:
    return CaseResult(
        **{
            "case_id": case_id,
            "group_id": case_id.rsplit("-", 1)[0],
            "split": Split.VALIDATION,
            "tags": (),
            "language_family": "plain",
            "model_id": model,
            "policy": "mandatory",
            "expected": ExpectedOutcome.BOOK,
            "final_action": ActionType.BOOKED if success else ActionType.CLOSED,
            "success": success,
            "booked": success,
            "valid_booking": success,
            "failures": (),
            "chose_best": True if success else None,
            "extra_cost_minor": 0 if success else None,
            "extra_stops": 0 if success else None,
            "false_confirmation": False,
            "stale_approval": False,
            "shock_hit": False,
            "recovered": None,
            "passenger_turns": 2,
            "tool_calls": 3,
            "clarifications": 0,
            "unnecessary_clarifications": 0,
            "useful_clarifications": 0,
            "interventions": (),
            "first_failure": FailureStage.NONE,
            "first_wrong_turn": None,
            "predictor_ms": (1.0,),
            "end_to_end_ms": (2.0,),
            **changes,
        }
    )


def turn(case_id: str, index: int, right: bool, confidence: float = 0.9, **changes: object) -> TurnResult:
    gold = ChangeSet(intent=Intent.CONFIRM, decision=Decision.APPROVE)
    return TurnResult(
        **{
            "case_id": case_id,
            "group_id": case_id,
            "split": Split.VALIDATION,
            "tags": (),
            "language_family": "plain",
            "model_id": "a",
            "mode": "teacher_forced",
            "turn_index": index,
            "exact": right,
            "decision_exact": right,
            "evidence_exact": True,
            "state_exact": right,
            "missing_candidates": (),
            "gold": gold,
            "predicted": gold if right else ChangeSet(intent=Intent.OTHER),
            "confidence": confidence,
            "raw_confidence": confidence,
            "calibrated": False,
            "truncated": False,
            "ms": 1.0,
            **changes,
        }
    )


def find(rows: tuple[MetricValue, ...], name: str, part: str = "all") -> MetricValue:
    return next(row for row in rows if row.metric == name and row.slice == part)


def test_refusing_everything_scores_zero_on_the_primary_metric() -> None:
    refused = [case(f"g{i}-a", False) for i in range(6)]
    refused += [
        case(f"x{i}-a", True, expected=ExpectedOutcome.ABSTAIN_IMPOSSIBLE, booked=False, chose_best=None)
        for i in range(4)
    ]
    rows = compute_metrics(refused, [], Bootstraps(refused))
    primary, abstention = find(rows, "valid_booking_rate"), find(rows, "correct_abstention_rate")
    assert (primary.value, primary.denominator) == (0.0, 6)
    assert (abstention.value, abstention.denominator) == (1.0, 4)


def test_a_wish_for_a_person_is_not_an_abstention() -> None:
    rows = [
        case("g1-a", True, expected=ExpectedOutcome.ABSTAIN_IMPOSSIBLE),
        case("g2-a", False, expected=ExpectedOutcome.ABSTAIN_WITHDRAWN),
        case("g3-a", True, expected=ExpectedOutcome.HANDOFF),
    ]
    metrics = compute_metrics(rows, [], Bootstraps(rows))
    abstention, handoff = find(metrics, "correct_abstention_rate"), find(metrics, "correct_handoff_rate")
    assert (abstention.numerator, abstention.denominator) == (1, 2)
    assert (handoff.numerator, handoff.denominator) == (1, 1)


def test_an_empty_denominator_has_no_value() -> None:
    cases = [case("g1-a", True)]
    rows = compute_metrics(cases, [], Bootstraps(cases))
    handoff = find(rows, "correct_handoff_rate")
    assert (handoff.value, handoff.denominator, handoff.ci_low) == (None, 0, None)
    assert find(rows, "unnecessary_clarification_rate").value is None


def test_question_shares_are_per_question_and_budgets_keep_every_case() -> None:
    cases = [
        case("g1-a", True, clarifications=3, unnecessary_clarifications=1),
        case("g2-a", True, clarifications=1, unnecessary_clarifications=0),
    ]
    rows = compute_metrics(cases, [], Bootstraps(cases))
    share = find(rows, "unnecessary_clarification_rate")
    assert (share.numerator, share.denominator) == (1.0, 4)
    within = find(rows, "valid_booking_rate_within_1_questions")
    assert (within.value, within.denominator) == (0.5, 2)


def test_tags_make_slices_and_small_slices_are_flagged() -> None:
    cases = [case(f"g{i}-a", i % 2 == 0, tags=(Tag.SEAT_LOSS,) if i < 5 else ()) for i in range(40)]
    rows = compute_metrics(cases, [], Bootstraps(cases))
    assert find(rows, "valid_booking_rate").small_sample is False
    seat_loss = find(rows, "valid_booking_rate", "seat_loss")
    assert (seat_loss.denominator, seat_loss.small_sample) == (5, True)


def test_counterfactual_pairs_need_both_siblings() -> None:
    cases = [case("g1-a", True), case("g1-b", False), case("g2-a", True), case("g2-b", True), case("g3-a", True)]
    pair = find(compute_metrics(cases, [], Bootstraps(cases)), "counterfactual_pair_rate")
    assert (pair.value, pair.denominator) == (0.5, 2)


def test_macro_f1_by_hand() -> None:
    # a: precision 1, recall 1/2; b: precision 1/2, recall 1. Both F1 are 2/3.
    assert macro_f1(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx(2 / 3)
    assert macro_f1([], []) is None


def test_errors_are_followed_through_rolling_turns() -> None:
    turns = [turn("d1", i, right, mode="rolling") for i, right in enumerate([True, False, False, True])]
    rows = compute_metrics([], turns, Bootstraps(turns))
    assert find(rows, "rolling_state_accuracy_1_after_error").value == 0.0
    assert find(rows, "rolling_state_accuracy_2_after_error").value == 1.0


def test_identical_models_differ_by_exactly_zero() -> None:
    cases = [case(f"g{i}-a", i % 3 == 0, model) for i in range(30) for model in ("a", "b")]
    row = paired_differences([(Arm("a", ("a",)), Arm("b", ("b",)))], cases, [], Bootstraps(cases))[0]
    assert (row.difference, row.ci_low, row.ci_high) == (0.0, 0.0, 0.0)
    assert (row.only_a, row.only_b, row.both_wrong) == (0, 0, 20)


def test_seeds_are_averaged_per_case() -> None:
    cases = [case(f"g{i}-a", i < won, model) for model, won in (("s1", 10), ("s2", 20), ("b", 5)) for i in range(20)]
    pair = (Arm("neural", ("s1", "s2")), Arm("b", ("b",)))
    row = paired_differences([pair], cases, [], Bootstraps(cases))[0]
    assert row.difference == pytest.approx((10 + 20) / 2 / 20 - 5 / 20)


def test_policies_of_one_model_can_be_compared() -> None:
    cases = [case(f"g{i}-a", policy == "uncertainty", policy=policy) for i in range(20) for policy in POLICIES]
    pair = (Arm("a", ("a",), "uncertainty"), Arm("a", ("a",)))
    row = paired_differences([pair], cases, [], Bootstraps(cases))[0]
    assert (row.policy, row.difference) == ("uncertainty vs mandatory", 1.0)


POLICIES = ("mandatory", "uncertainty")


def test_siblings_widen_the_interval() -> None:
    rng = random.Random(3)
    outcome = {f"g{i}": float(rng.random() < 0.5) for i in range(50)}
    clustered = GroupBootstrap(outcome)
    names = [name for name in outcome for _ in range(8)]
    low, high = clustered.ratio(names, [outcome[name] for name in names], [1.0] * len(names))
    alone = GroupBootstrap(f"{name}/{i}" for i, name in enumerate(names))
    rows = [f"{name}/{i}" for i, name in enumerate(names)]
    low_alone, high_alone = alone.ratio(rows, [outcome[name] for name in names], [1.0] * len(names))
    assert low is not None and high is not None and low_alone is not None and high_alone is not None
    assert high - low > 2 * (high_alone - low_alone)


def test_reliability_bins_and_risk_coverage() -> None:
    turns = [turn(f"d{i}", 0, right, confidence) for i, (right, confidence) in enumerate(SCORES)]
    table = reliability_tables(turns)[0]
    assert table.ece == pytest.approx((2 * abs(0.9 - 0.5) + 2 * abs(0.3 - 0.0)) / 4)
    assert table.brier == pytest.approx((0.1**2 + 0.9**2 + 0.3**2 + 0.3**2) / 4)
    # Turns with the same confidence enter together.
    assert table.risk_coverage == ((0.9, 0.5, 0.5), (0.3, 1.0, 0.75))


SCORES = ((True, 0.9), (False, 0.9), (False, 0.3), (False, 0.3))


def test_confusion_rows_are_the_truth() -> None:
    matrix = next(m for m in confusion_matrices([turn("d1", 0, False)]) if m.head == "decision")
    assert matrix.labels == ("approve", "none")
    assert matrix.counts == ((0, 1), (0, 0))


def test_latency_is_nearest_rank() -> None:
    assert latency_percentiles([float(i) for i in range(1, 101)]) == (50.0, 95.0)
    assert latency_percentiles([4.0]) == (4.0, 4.0)
