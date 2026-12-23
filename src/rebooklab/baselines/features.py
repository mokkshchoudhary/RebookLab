"""Training records and observable feature construction for the linear baseline."""

from __future__ import annotations

from dataclasses import dataclass

from rebooklab.contracts.dialogue import (
    Basis,
    Candidate,
    ChangeSet,
    Comparison,
    Role,
    TurnInput,
)


@dataclass(frozen=True)
class TrainingExample:
    """One turn and its gold labels; candidate labels follow generated candidate order."""

    turn: TurnInput
    gold: ChangeSet
    candidate_roles: tuple[Role, ...] = ()
    candidate_comparisons: tuple[Comparison | None, ...] = ()
    candidate_bases: tuple[Basis | None, ...] = ()


@dataclass(frozen=True)
class LinearConfig:
    """Bounded model-selection settings. Class weights are passed to sklearn unchanged."""

    c_values: tuple[float, ...] = (0.1, 1.0, 10.0)
    class_weight: str | dict[str, float] | None = "balanced"
    max_iter: int = 300
    random_state: int = 17


def typed_text(turn: TurnInput, candidates: tuple[Candidate, ...]) -> str:
    """The message twice: as written, and with every time, amount and place replaced by its type."""
    rendered = turn.utterance
    for item in sorted(candidates, key=lambda found: found.evidence.start, reverse=True):
        rendered = f"{rendered[: item.evidence.start]} {item.kind.value.upper()}_VALUE {rendered[item.evidence.end :]}"
    return f"{turn.utterance} {rendered}"


def last_words(turn: TurnInput, speaker: str) -> str:
    return next((item.text for item in reversed(turn.history) if item.speaker.value == speaker), "")


def turn_flags(turn: TurnInput, *, include_history: bool = True) -> dict[str, str]:
    """Categorical one-hot inputs for dialogue context and public state."""
    values = {
        f"question={turn.last_question.value if turn.last_question else 'none'}": "1",
        f"quote_active={'yes' if turn.active_quote else 'no'}": "1",
        f"quote_party={turn.active_quote.party_size if turn.active_quote else 0}": "1",
        f"booking_party={turn.booking.party_size}": "1",
    }
    for slot in turn.state.slots:
        values[f"state_set={slot.value}"] = "1"
    if include_history:
        for item in turn.history[-6:]:
            values[f"history_speaker={item.speaker.value}"] = "1"
    return values
