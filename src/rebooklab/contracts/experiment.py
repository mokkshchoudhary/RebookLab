"""Records written by training and evaluation, and read by the report and the dashboard.

Layout:
    artifacts/models/<model_id>/   manifest.json + weights (safetensors or joblib) + curves.json
    artifacts/runs/<run_id>/       manifest.json, metrics.json, cases.jsonl, predictions.jsonl, replays/<case>.json,
                                   metrics.csv, report.html
Runs are immutable: a run directory with a manifest is never written again.
"""

from __future__ import annotations

from enum import StrEnum

from rebooklab.contracts.agent import ActionType, AgentTurn
from rebooklab.contracts.base import Contract
from rebooklab.contracts.dialogue import ChangeSet, TurnInput
from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.scenario import ExpectedOutcome, Split, Tag
from rebooklab.contracts.world import WorldSnapshot


class EnvironmentInfo(Contract):
    python: str
    platform: str
    torch: str | None = None
    sklearn: str | None = None
    device: str
    gpu: str | None = None
    code_version: str  # sha256 over src/rebooklab sources, plus the git commit when there is one


class CurvePoint(Contract):
    epoch: int
    step: int
    train_loss: float
    head_losses: dict[str, float]
    validation_metric: float
    learning_rate: float
    seconds: float


class ModelManifest(Contract):
    model_id: str
    kind: str  # rules, linear, neural or pretrained
    profile: str  # smoke or full
    variant: str = "main"  # or an ablation name such as no_history, no_counterfactual
    seed: int
    architecture: dict[str, str | int | float | bool | None]
    parameters: int
    size_bytes: int
    files: dict[str, str]  # file name -> sha256
    dataset_fingerprint: str
    split_fingerprints: dict[str, str]
    train_examples: int
    selection_metric: str
    best_validation: float | None
    thresholds: dict[str, float] = {}
    label_maps: dict[str, tuple[str, ...]]
    environment: EnvironmentInfo
    train_seconds: float
    peak_memory_bytes: int | None = None
    truncated_contexts: int = 0
    notes: tuple[str, ...] = ()


class FailureStage(StrEnum):
    """The first thing that went wrong in an episode."""

    NONE = "none"
    CANDIDATE = "candidate"  # the right value was never proposed
    PARSING = "parsing"  # a wrong change set
    PLANNING = "planning"  # right constraints, wrong option
    APPROVAL = "approval"  # wrote without usable consent, or missed real consent
    TOOL = "tool"
    RECOVERY = "recovery"  # failed to continue after a shock
    INTERACTION = "interaction"  # ran out of turns, needless clarification or handoff


class CaseResult(Contract):
    """One episode of one model in the interactive sandbox."""

    case_id: str
    group_id: str
    split: Split
    tags: tuple[Tag, ...]
    language_family: str
    model_id: str
    policy: str  # "mandatory", "uncertainty" or "button"
    expected: ExpectedOutcome
    final_action: ActionType
    success: bool  # valid booking when expected is book, otherwise correct abstention
    booked: bool
    valid_booking: bool
    failures: tuple[str, ...]  # checker codes
    chose_best: bool | None  # None when nothing was booked
    extra_cost_minor: int | None  # above the cheapest preference-equivalent route
    extra_stops: int | None
    false_confirmation: bool  # a write attempted on a quote the passenger never approved
    stale_approval: bool  # the same, when they had approved an earlier quote
    shock_hit: bool  # a scheduled shock fired
    recovered: bool | None  # None when no shock hit
    passenger_turns: int
    tool_calls: int
    clarifications: int
    unnecessary_clarifications: int
    useful_clarifications: int  # the answer changed the chosen option
    interventions: tuple[str, ...]
    first_failure: FailureStage
    first_wrong_turn: int | None
    predictor_ms: tuple[float, ...]
    end_to_end_ms: tuple[float, ...]


class TurnResult(Contract):
    """One scripted turn of one model."""

    case_id: str
    group_id: str
    split: Split
    tags: tuple[Tag, ...]
    language_family: str
    model_id: str
    mode: str  # "teacher_forced" or "rolling"
    turn_index: int
    exact: bool  # evaluation.scoring.turn_exact
    decision_exact: bool
    evidence_exact: bool
    state_exact: bool
    missing_candidates: tuple[str, ...]
    gold: ChangeSet
    predicted: ChangeSet
    confidence: float
    raw_confidence: float  # before calibration; equal to confidence when there is no calibrator
    calibrated: bool
    truncated: bool
    ms: float
    error: str | None = None  # the predictor raised; the turn counts as wrong


class MetricValue(Contract):
    metric: str
    model_id: str
    split: Split
    policy: str = "mandatory"
    slice: str = "all"  # "all", a Tag value or "family:<id>"
    value: float | None  # None when the denominator is zero
    numerator: float
    denominator: int
    groups: int  # independent groups behind the number
    ci_low: float | None = None
    ci_high: float | None = None
    small_sample: bool = False  # too few groups for a credible conclusion


class PairedDifference(Contract):
    metric: str
    split: Split
    policy: str = "mandatory"
    slice: str = "all"
    model_a: str
    model_b: str
    difference: float | None  # a - b
    ci_low: float | None
    ci_high: float | None
    cases: int
    groups: int
    only_a: int  # cases only a got right
    only_b: int
    both_wrong: int
    small_sample: bool = False


class ReliabilityBin(Contract):
    low: float
    high: float
    count: int
    mean_confidence: float | None
    accuracy: float | None


class Reliability(Contract):
    model_id: str
    split: Split
    calibrated: bool
    ece: float | None
    brier: float | None
    bins: tuple[ReliabilityBin, ...]
    risk_coverage: tuple[tuple[float, float, float], ...]  # (threshold, coverage, error rate)


class ConfusionMatrix(Contract):
    model_id: str
    split: Split
    head: str
    labels: tuple[str, ...]
    counts: tuple[tuple[int, ...], ...]  # rows are gold


class CostRow(Contract):
    model_id: str
    size_bytes: int
    parameters: int
    train_seconds: float
    peak_memory_bytes: int | None
    cold_start_ms: float
    p50_ms: float
    p95_ms: float
    end_to_end_p50_ms: float
    end_to_end_p95_ms: float
    turns_per_second: float
    device: str


class RunManifest(Contract):
    run_id: str
    title: str
    profile: str  # smoke or full
    kind: str  # "validation" or "locked"
    config: dict[str, str | int | float | bool | None]
    dataset_fingerprint: str
    split_fingerprints: dict[str, str]
    splits: tuple[Split, ...]
    models: tuple[ModelManifest, ...]
    policies: tuple[str, ...]
    protocol_sha256: str | None  # docs/evaluation-plan.md at the time of a locked run
    bootstrap_samples: int
    environment: EnvironmentInfo
    created_at: str
    elapsed_seconds: float
    notes: tuple[str, ...] = ()


class RunMetrics(Contract):
    run_id: str
    metrics: tuple[MetricValue, ...]
    differences: tuple[PairedDifference, ...]
    reliability: tuple[Reliability, ...] = ()
    confusion: tuple[ConfusionMatrix, ...] = ()
    costs: tuple[CostRow, ...] = ()


class ReplayTurn(Contract):
    turn: AgentTurn
    gold: ChangeSet | None = None  # present for closed replays only
    gold_input: TurnInput | None = None
    correct: bool | None = None


class CaseReplay(Contract):
    """A closed episode with labels. Served only from completed runs."""

    run_id: str
    case_id: str
    result: CaseResult
    goal_stages: tuple[Constraints, ...]
    turns: tuple[ReplayTurn, ...]
    initial: WorldSnapshot
    final: WorldSnapshot
    seed: int
    scenario_fingerprint: str
