"""The deployment choice, made from validation results by the rule declared in docs/evaluation-plan.md."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

MAX_FALSE_CONFIRMATION = 0.01
MAX_P95_MS = 150.0
TIE = 0.01


@dataclass(frozen=True)
class Candidate:
    model_id: str
    kind: str
    valid_booking_rate: float
    false_confirmation_rate: float
    clarifications: float  # questions per dialogue
    p95_ms: float  # predictor only, one CPU thread
    size_bytes: int

    def problem(self) -> str | None:
        if self.false_confirmation_rate > MAX_FALSE_CONFIRMATION:
            return f"false confirmation rate {self.false_confirmation_rate:.2%} is above {MAX_FALSE_CONFIRMATION:.0%}"
        if self.p95_ms > MAX_P95_MS:
            return f"p95 latency {self.p95_ms:.0f} ms is above {MAX_P95_MS:.0f} ms"
        return None


def choose(candidates: Sequence[Candidate]) -> dict[str, Any]:
    """Highest valid booking rate among the eligible; within one point: fewer questions, then the smaller bundle.

    When nobody is eligible the candidate with the fewest false confirmations stands in, so that the experiment can
    finish, and the record says that it must not be deployed.
    """
    listed = [{**asdict(row), "excluded": row.problem()} for row in candidates]
    eligible = [row for row in candidates if row.problem() is None]
    if not eligible:
        safest = min(candidates, key=lambda row: (row.false_confirmation_rate, -row.valid_booking_rate, row.model_id))
        return {
            "model_id": safest.model_id,
            "eligible": False,
            "reason": "no candidate meets the false confirmation and latency limits; "
            "this one has the fewest false confirmations and is not recommended for deployment",
            "tied": [safest.model_id],
            "candidates": listed,
        }
    best = max(row.valid_booking_rate for row in eligible)
    tied = [row for row in eligible if best - row.valid_booking_rate <= TIE]
    winner = min(tied, key=lambda row: (round(row.clarifications, 6), row.size_bytes, row.model_id))
    reason = (
        "highest validation valid booking rate"
        if len(tied) == 1
        else f"{len(tied)} candidates within one point of {best:.1%}; fewest questions, then smallest bundle"
    )
    return {
        "model_id": winner.model_id,
        "eligible": True,
        "reason": reason,
        "tied": sorted(row.model_id for row in tied),
        "candidates": listed,
    }


def choose_threshold(table: Sequence[dict[str, float]]) -> float:
    """The clarification threshold with the best valid booking rate; ties go to fewer questions, then the lower one."""
    best = min(table, key=lambda row: (-row["valid_booking_rate"], row["clarifications"], row["threshold"]))
    return best["threshold"]
