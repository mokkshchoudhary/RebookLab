"""The gold-state diagnostic: it is told what the passenger meant. Evaluation only, never served."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rebooklab.contracts.dialogue import Prediction, TurnInput
from rebooklab.data.labels import label_candidates, one_hot_heads
from rebooklab.dialogue.candidates import generate_candidates

if TYPE_CHECKING:
    from rebooklab.evaluation.simulated_user import UserMove


class GoldPredictor:
    """Shows what the policy, planner and tools achieve when language understanding is perfect."""

    model_id = "gold-state"

    def __init__(self) -> None:
        self._move: UserMove | None = None

    def set_move(self, move: UserMove) -> None:
        self._move = move

    def predict(self, turn: TurnInput) -> Prediction:
        if self._move is None or self._move.text != turn.utterance:
            raise RuntimeError("the gold predictor needs the harness to announce this passenger message")
        gold = self._move.gold
        labels, _ = label_candidates(turn, gold, self._move.rendered)
        return Prediction(
            changeset=gold,
            candidates=generate_candidates(turn),
            heads=one_hot_heads(gold, labels),
            confidence=1.0,
            calibrated=True,
        )
