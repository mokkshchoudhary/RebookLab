"""Validated latent passenger acts used by the synthetic utterance renderer."""

from __future__ import annotations

from dataclasses import dataclass, replace

from rebooklab.contracts.dialogue import Basis, Comparison, Decision, Intent, Modality, Slot, SlotChange, SlotOp


@dataclass(frozen=True, slots=True)
class Act:
    """A semantic passenger act before wording and evidence spans are assigned."""

    intent: Intent
    decision: Decision = Decision.NONE
    option_ref: str | None = None
    changes: tuple[SlotChange, ...] = ()
    corrected: tuple[tuple[Slot, str | int | bool], ...] = ()
    distractors: bool = False
    is_opening: bool = False
    brief_answer: bool = False
    consent_style: str = "explicit"  # explicit, indirect, option

    def __post_init__(self) -> None:
        if any(change.evidence is not None for change in self.changes):
            raise ValueError("latent changes must not contain evidence")
        if len({change.slot for change in self.changes}) != len(self.changes):
            raise ValueError("an act may change a slot only once")
        if any(change.operation is SlotOp.KEEP for change in self.changes):
            raise ValueError("keep is implicit and cannot be an act change")
        if len({slot for slot, _ in self.corrected}) != len(self.corrected):
            raise ValueError("a corrected slot may appear only once")
        if self.corrected and self.intent is not Intent.CORRECT:
            raise ValueError("negated old values are only valid for corrections")
        if self.intent is Intent.CORRECT and (not self.corrected or not self.changes):
            raise ValueError("corrections must name the negated value and its replacement")
        if self.corrected and not {slot for slot, _ in self.corrected}.issubset(
            {change.slot for change in self.changes}
        ):
            raise ValueError("each negated value needs a replacement change for the same slot")
        if self.intent is Intent.CONFIRM and self.decision not in (Decision.APPROVE, Decision.CONDITIONAL):
            raise ValueError("confirmation acts must approve or conditionally approve")
        if self.intent is Intent.REJECT and self.decision is not Decision.REJECT:
            raise ValueError("rejection acts need a reject decision")
        if self.intent in (Intent.QUESTION, Intent.AMBIGUOUS) and self.decision not in (
            Decision.NONE,
            Decision.AMBIGUOUS,
        ):
            raise ValueError("questions and ambiguous acts cannot approve or reject")
        if (
            self.intent not in (Intent.CONFIRM, Intent.REJECT, Intent.QUESTION, Intent.AMBIGUOUS)
            and self.decision is not Decision.NONE
        ):
            raise ValueError("this intent cannot carry an offer decision")
        if self.intent in (Intent.WITHDRAW, Intent.HANDOFF, Intent.OTHER) and self.changes:
            raise ValueError("withdrawal, handoff and small talk do not change constraints")
        if self.intent in (Intent.REJECT, Intent.QUESTION, Intent.AMBIGUOUS) and self.changes:
            raise ValueError("offer replies do not revise travel constraints in the same act")
        if self.intent is Intent.WITHDRAW and self.decision is not Decision.NONE:
            raise ValueError("withdrawal has no offer decision")
        if self.option_ref is not None and (len(self.option_ref) != 1 or not self.option_ref.isalpha()):
            raise ValueError("option_ref must be one letter")
        if self.option_ref is not None and self.intent not in (Intent.CONFIRM, Intent.REJECT, Intent.QUESTION):
            raise ValueError("only an offer reply or question may name an option")
        if self.intent is Intent.CONFIRM and self.is_opening:
            raise ValueError("an opening cannot confirm an offer")
        if self.is_opening and self.intent is not Intent.REQUEST:
            raise ValueError("only a request can be an opening act")
        if self.brief_answer and (
            len(self.changes) > 1
            or any(
                change.slot not in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE, Slot.MAX_EXTRA_MINOR)
                for change in self.changes
            )
        ):
            raise ValueError("a brief answer names at most one time or budget slot")
        if self.consent_style not in {"explicit", "indirect", "option"}:
            raise ValueError("consent_style must be explicit, indirect or option")


def twin(act: Act, slot: Slot) -> Act:
    """Return a counterfactual act with exactly one semantic feature flipped."""
    changes = list(act.changes)
    for index, change in enumerate(changes):
        if change.slot is not slot or change.operation is not SlotOp.SET:
            continue
        update: dict[str, object] = {}
        if slot is Slot.MAX_EXTRA_MINOR and change.basis in (Basis.PERSON, Basis.PARTY):
            update["basis"] = Basis.PARTY if change.basis is Basis.PERSON else Basis.PERSON
        elif slot is Slot.NONSTOP and change.modality in (Modality.HARD, Modality.SOFT):
            update["modality"] = Modality.SOFT if change.modality is Modality.HARD else Modality.HARD
        elif slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE) and change.comparison in (
            Comparison.INCLUSIVE,
            Comparison.EXCLUSIVE,
        ):
            update["comparison"] = (
                Comparison.EXCLUSIVE if change.comparison is Comparison.INCLUSIVE else Comparison.INCLUSIVE
            )
        else:
            raise ValueError(f"slot {slot.value} has no supported counterfactual meaning to flip")
        changes[index] = change.model_copy(update=update)
        return replace(act, changes=tuple(changes))
    raise ValueError(f"act has no set change for {slot.value}")


def without_evidence(change: SlotChange) -> SlotChange:
    """Return a latent copy of a contract change."""
    return change.model_copy(update={"evidence": None})


def change_map(changes: tuple[SlotChange, ...]) -> dict[Slot, SlotChange]:
    """Convenience map preserving contract slot identity."""
    return {change.slot: change for change in changes}
