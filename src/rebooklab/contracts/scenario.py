"""Privileged evaluation data: hidden goals, labels, splits. The serving graph must never import this module."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from rebooklab.contracts.base import Contract
from rebooklab.contracts.dialogue import ChangeSet, DialogueState, Role, TurnInput
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import WorldSeed


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"  # checkpoint selection and tuning
    CALIBRATION = "calibration"  # carved out of the validation dialogues, by group
    TEST_ID = "test_id"
    TEST_CHALLENGE = "test_challenge"
    TEST_AUTHORED = "test_authored"  # written by a coding agent, independent of the renderer
    DEVELOPMENT = "development"  # public demos; never scored


class Tag(StrEnum):
    """Slices for reporting. A dialogue may have several."""

    REVISION = "revision"
    CORRECTION = "correction"
    NEGATION = "negation"
    STRICT_DEADLINE = "strict_deadline"
    PRICE_CHANGE = "price_change"
    SEAT_LOSS = "seat_loss"
    CANCELLED_CONNECTION = "cancelled_connection"
    EXPIRED_QUOTE = "expired_quote"
    TOOL_TIMEOUT = "tool_timeout"
    RESPONSE_LOST = "response_lost"
    AMBIGUOUS_REPLY = "ambiguous_reply"
    CONDITIONAL_CONSENT = "conditional_consent"
    INDIRECT_CONFIRMATION = "indirect_confirmation"
    PER_PERSON_BUDGET = "per_person_budget"
    IRRELEVANT_NUMBER = "irrelevant_number"
    TYPO = "typo"
    IMPOSSIBLE = "impossible"
    WITHDRAWN = "withdrawn"
    COUNTERFACTUAL = "counterfactual"
    HANDOFF = "handoff"


class CandidateLabel(Contract):
    """Gold role for one shared candidate, matched by exact character span."""

    role: Role
    comparison: str | None = None
    basis: str | None = None  # "person", "party" or None when not stated


class DatasetTurn(Contract):
    turn_index: int
    input: TurnInput  # teacher-forced: prior state is the gold state
    gold: ChangeSet
    candidate_labels: tuple[CandidateLabel, ...]  # parallel to generate_candidates(input)
    missing_candidates: tuple[str, ...] = ()  # slots whose gold value the candidate generator did not find
    gold_state_after: DialogueState


class ExpectedOutcome(StrEnum):
    BOOK = "book"  # solvable and the passenger will consent to a valid offer
    ABSTAIN_IMPOSSIBLE = "abstain_impossible"
    ABSTAIN_WITHDRAWN = "abstain_withdrawn"
    ABSTAIN_AMBIGUOUS = "abstain_ambiguous"  # the passenger never gives usable consent
    HANDOFF = "handoff"


class GoalStage(Contract):
    """The passenger's true constraints at one point. A later stage begins when its trigger happens."""

    constraints: Constraints
    trigger: str = Field(pattern="^(start|first_offer|second_offer)$")
    basis: str = Field(default="party", pattern="^(party|person)$")  # how the passenger talks about the budget


class LatentGoal(Contract):
    stages: tuple[GoalStage, ...] = Field(min_length=1)
    outcome: ExpectedOutcome


class DialogueRecord(Contract):
    """One dialogue: scripted turns with labels plus the hidden scenario for interactive evaluation."""

    id: str
    split: Split
    group_id: str  # paraphrases, counterfactual siblings and world variants share a group and therefore a split
    language_family: str
    source_family: str
    seed: int
    generator_version: str
    fingerprint: str  # sha256 over normalised utterances plus observable context
    tags: tuple[Tag, ...] = ()
    world: WorldSeed
    booking_id: str
    goal: LatentGoal
    turns: tuple[DatasetTurn, ...] = Field(min_length=1)
