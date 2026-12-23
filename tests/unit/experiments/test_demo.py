"""The public demonstration, played by the rules and by the labelled oracle, and what happens when a model fails it."""

from __future__ import annotations

from pathlib import Path

from rebooklab.baselines.rules import RulesPredictor
from rebooklab.contracts.dialogue import Prediction, TurnInput
from rebooklab.experiments.demo import play_local
from rebooklab.experiments.verify import corrupted_worlds

ROOT = Path(__file__).resolve().parents[3]


def test_oracle_replay_follows_the_reference_and_is_labelled() -> None:
    result = play_local(ROOT, "last-two-seats", None)
    assert result["followed_reference"], result["differences"]
    assert [row["offer"] for row in result["steps"]] == ["B", "D", "E", "E", "E", None]
    assert result["steps"][2]["failed_attempts"] == ["D: insufficient_seats"]
    assert result["booking"]["total_extra_minor"] == 7500
    assert result["booking"]["unused_budget_minor"] == 500
    assert result["checker"]["valid_booking"] is True
    assert result["same_booking_after_repeat"] is True
    assert result["notice"].startswith("ORACLE STATE")


def test_rules_follow_the_reference_through_the_normal_interfaces() -> None:
    result = play_local(ROOT, "last-two-seats", RulesPredictor())
    assert result["followed_reference"], result["differences"]
    assert result["checker"]["valid_booking"] is True
    assert result["notice"] is None


class _Forgetful:
    """Reads everything correctly except that it never notices the new budget."""

    model_id = "forgetful"

    def predict(self, turn: TurnInput) -> Prediction:
        prediction = RulesPredictor().predict(turn)
        changes = tuple(c for c in prediction.changeset.changes if c.value != 8000)
        return prediction.model_copy(update={"changeset": prediction.changeset.model_copy(update={"changes": changes})})


def test_a_model_that_misreads_the_passenger_is_shown_doing_so() -> None:
    result = play_local(ROOT, "last-two-seats", _Forgetful())
    assert not result["followed_reference"]
    assert result["differences"][0].startswith("message 2:")


def test_checker_notices_each_deliberately_corrupted_world() -> None:
    checks = corrupted_worlds(ROOT)
    assert len(checks) == 7
    assert [row for row in checks if row["status"] != "PASS"] == []
