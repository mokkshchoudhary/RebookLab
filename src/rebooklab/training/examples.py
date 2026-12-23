"""Convert privileged dialogue records into model examples (training boundary only)."""

from __future__ import annotations

from dataclasses import dataclass

from rebooklab.contracts.dialogue import Candidate, ChangeSet, TurnInput
from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.dialogue.candidates import generate_candidates


@dataclass(frozen=True)
class TrainingExample:
    turn: TurnInput
    gold: ChangeSet
    roles: tuple[str, ...]
    comparisons: tuple[str | None, ...]
    bases: tuple[str | None, ...]
    candidates: tuple[Candidate, ...]


def examples(records: list[DialogueRecord] | tuple[DialogueRecord, ...]) -> list[TrainingExample]:
    result: list[TrainingExample] = []
    for record in records:
        for item in record.turns:
            candidates = generate_candidates(item.input)
            labels = item.candidate_labels
            roles: list[str] = []
            comparisons: list[str | None] = []
            bases: list[str | None] = []
            for candidate_index, _candidate in enumerate(candidates):
                # Dataset labels are parallel to the shared candidate list; absent labels are NONE.
                span_label = labels[candidate_index] if candidate_index < len(labels) else None
                roles.append(span_label.role.value if span_label else "none")
                comparisons.append(span_label.comparison if span_label else None)
                bases.append(span_label.basis if span_label else None)
            result.append(
                TrainingExample(item.input, item.gold, tuple(roles), tuple(comparisons), tuple(bases), candidates)
            )
    return result
