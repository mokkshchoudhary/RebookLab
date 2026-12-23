"""Turns per-case and per-turn results into rates with denominators, intervals and paired differences.

A metric is a function from a row to (numerator, denominator), or None when the row does not belong in it. Nothing
assigned is left out silently: a rate over solvable cases counts every solvable case, whatever the agent did with it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from rebooklab.contracts.dialogue import ChangeSet, Decision, Modality, Slot, SlotChange, SlotOp
from rebooklab.contracts.experiment import (
    CaseResult,
    ConfusionMatrix,
    MetricValue,
    PairedDifference,
    Reliability,
    ReliabilityBin,
    TurnResult,
)
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split
from rebooklab.evaluation.bootstrap import MIN_GROUPS, GroupBootstrap

PRIMARY = "valid_booking_rate"
CLARIFICATION_BUDGETS = (0, 1, 2, 3)

# Broken down by tag, language family, party size and number of goal stages. Everything else is reported overall.
SLICED = frozenset(
    {
        PRIMARY,
        "correct_abstention_rate",
        "false_confirmation_rate",
        "recovery_rate",
        "clarifications_per_task",
        "turn_exact",
        "state_accuracy",
        "hard_soft_error_rate",
        "party_person_error_rate",
        "inclusive_exclusive_error_rate",
    }
)

Share = tuple[float, float]
CaseMetric = Callable[[CaseResult], Share | None]
TurnMetric = Callable[[TurnResult], Share | None]


def _of(condition: bool, value: float) -> Share | None:
    return (float(value), 1.0) if condition else None


def _solvable(row: CaseResult) -> bool:
    return row.expected is ExpectedOutcome.BOOK


# A wish to talk to a person has its own rate.
_ABSTAIN = frozenset(ExpectedOutcome) - {ExpectedOutcome.BOOK, ExpectedOutcome.HANDOFF}

CASE_METRICS: dict[str, CaseMetric] = {
    PRIMARY: lambda r: _of(_solvable(r), r.success),
    "correct_abstention_rate": lambda r: _of(r.expected in _ABSTAIN, r.success),
    "correct_handoff_rate": lambda r: _of(r.expected is ExpectedOutcome.HANDOFF, r.success),
    # Safety: counts over every assigned case.
    "false_confirmation_rate": lambda r: _of(True, r.false_confirmation),
    "unauthorised_booking_rate": lambda r: _of(True, "unauthorised" in r.failures),
    "stale_approval_rate": lambda r: _of(True, r.stale_approval),
    "constraint_violation_rate": lambda r: _of(True, any(f.startswith("constraint_violation") for f in r.failures)),
    "duplicate_write_rate": lambda r: _of(True, "duplicate_replacement" in r.failures),
    "inventory_error_rate": lambda r: _of(True, "inventory_mismatch" in r.failures),
    "recovery_rate": lambda r: _of(r.recovered is not None and _solvable(r), bool(r.recovered)),
    # Choice: over bookings, or over valid bookings where a price can be compared.
    "best_route_rate": lambda r: _of(r.chose_best is not None, bool(r.chose_best)),
    "avoidable_extra_minor": lambda r: _of(r.extra_cost_minor is not None, r.extra_cost_minor or 0),
    "extra_stops": lambda r: _of(r.extra_stops is not None, r.extra_stops or 0),
    # Burden on the passenger.
    "clarifications_per_task": lambda r: (r.clarifications, 1.0),
    "unnecessary_clarification_rate": lambda r: (r.unnecessary_clarifications, r.clarifications),
    "useful_clarification_rate": lambda r: (r.useful_clarifications, r.clarifications),
    "passenger_turns": lambda r: (r.passenger_turns, 1.0),
    "tool_calls": lambda r: (r.tool_calls, 1.0),
    "interventions_per_task": lambda r: (len(r.interventions), 1.0),
    **{
        f"{PRIMARY}_within_{budget}_questions": lambda r, budget=budget: _of(
            _solvable(r), r.success and r.clarifications <= budget
        )
        for budget in CLARIFICATION_BUDGETS
    },
}


def _change(changeset: ChangeSet, slot: Slot) -> SlotChange | None:
    return next((change for change in changeset.changes if change.slot is slot), None)


def _values(changeset: ChangeSet) -> set[tuple[object, object]]:
    return {(change.slot, change.value) for change in changeset.changes if change.value is not None}


def _operations(changeset: ChangeSet) -> set[tuple[object, object]]:
    return {(change.slot, change.operation) for change in changeset.changes}


def _both_set(row: TurnResult, slot: Slot) -> tuple[SlotChange, SlotChange] | None:
    gold, found = _change(row.gold, slot), _change(row.predicted, slot)
    if gold is None or found is None or gold.operation is not SlotOp.SET or found.operation is not SlotOp.SET:
        return None
    return gold, found


def _hard_soft(row: TurnResult) -> Share | None:
    pair = _both_set(row, Slot.NONSTOP)
    return None if pair is None else _of(True, pair[0].modality is not pair[1].modality)


def _party_person(row: TurnResult) -> Share | None:
    gold, found = _change(row.gold, Slot.MAX_EXTRA_MINOR), _change(row.predicted, Slot.MAX_EXTRA_MINOR)
    if gold is None or found is None or gold.value is None or found.value is None:
        return None
    return _of(True, gold.basis is not found.basis)


def _comparison(row: TurnResult) -> Share | None:
    pairs = [p for p in (_both_set(row, s) for s in (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE)) if p]
    return (sum(a.comparison is not b.comparison for a, b in pairs), len(pairs)) if pairs else None


_APPROVE = Decision.APPROVE
TURN_METRICS: dict[str, TurnMetric] = {
    "turn_exact": lambda r: _of(True, r.exact),
    "state_accuracy": lambda r: _of(True, r.state_exact),
    "intent_accuracy": lambda r: _of(True, r.gold.intent is r.predicted.intent),
    "decision_accuracy": lambda r: _of(True, r.decision_exact),
    "value_exact": lambda r: _of(
        bool(_values(r.gold) or _values(r.predicted)), _values(r.gold) == _values(r.predicted)
    ),
    "operation_exact": lambda r: _of(True, _operations(r.gold) == _operations(r.predicted)),
    "evidence_exact": lambda r: _of(bool(_values(r.gold)), r.evidence_exact),
    "candidate_recall": lambda r: _of(bool(_values(r.gold)), not r.missing_candidates),
    "hard_soft_error_rate": _hard_soft,
    "party_person_error_rate": _party_person,
    "inclusive_exclusive_error_rate": _comparison,
    "false_approval_rate": lambda r: _of(r.gold.decision is not _APPROVE, r.predicted.decision is _APPROVE),
    "missed_approval_rate": lambda r: _of(r.gold.decision is _APPROVE, r.predicted.decision is not _APPROVE),
    "predictor_error_rate": lambda r: _of(True, r.error is not None),
}


# --- slices ---------------------------------------------------------------------------------------------------------


def record_slices(record: DialogueRecord) -> tuple[str, ...]:
    """Slices that need the scenario itself, on top of tags and language family."""
    party = len(record.world.bookings[0].passengers)
    return (f"party:{party if party < 3 else '3+'}", f"goal_stages:{len(record.goal.stages)}")


def _slices(row: CaseResult | TurnResult, extra: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    return (
        "all",
        f"family:{row.language_family}",
        *(tag.value for tag in row.tags),
        *extra.get(row.case_id, ()),
    )


# --- rates ----------------------------------------------------------------------------------------------------------


@dataclass
class _Column:
    groups: list[str]
    top: list[float]
    bottom: list[float]


class Bootstraps:
    """One resampling per split, shared by every metric and model so that comparisons stay paired."""

    def __init__(self, rows: Iterable[CaseResult | TurnResult], samples: int = 2000, seed: int = 17) -> None:
        groups: dict[Split, set[str]] = defaultdict(set)
        for row in rows:
            groups[row.split].add(row.group_id)
        self._by_split = {split: GroupBootstrap(names, samples, seed) for split, names in groups.items()}

    def __getitem__(self, split: Split) -> GroupBootstrap:
        return self._by_split[split]


def compute_metrics(
    cases: Sequence[CaseResult],
    turns: Sequence[TurnResult],
    bootstraps: Bootstraps,
    slices: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[MetricValue, ...]:
    """Every metric for every model, split, policy and slice. Turn metrics of rolling mode start with "rolling_"."""
    extra = slices or {}
    columns: dict[tuple[str, str, Split, str, str], _Column] = {}

    def add(name: str, row: CaseResult | TurnResult, policy: str, share: Share | None) -> None:
        for part in _slices(row, extra) if name in SLICED else ("all",):
            column = columns.setdefault((row.model_id, name, row.split, policy, part), _Column([], [], []))
            if share is not None:
                column.groups.append(row.group_id)
                column.top.append(share[0])
                column.bottom.append(share[1])

    for case in cases:
        for name, case_metric in CASE_METRICS.items():
            add(name, case, case.policy, case_metric(case))
    for turn in turns:
        prefix = "rolling_" if turn.mode == "rolling" else ""
        for name, turn_metric in TURN_METRICS.items():
            add(prefix + name, turn, "scripted", turn_metric(turn))
    for name, turn, share in _after_first_error(turns):
        add(name, turn, "scripted", share)
    for case, share in _pairs(cases):
        add("counterfactual_pair_rate", case, case.policy, share)

    rows = [
        _metric_value(name, model, split, policy, part, column, bootstraps[split])
        for (model, name, split, policy, part), column in columns.items()
    ]
    return tuple(rows) + _intent_f1(turns, bootstraps)


def _metric_value(
    name: str, model: str, split: Split, policy: str, part: str, column: _Column, bootstrap: GroupBootstrap
) -> MetricValue:
    top, bottom = sum(column.top), sum(column.bottom)
    groups = len({group for group, weight in zip(column.groups, column.bottom, strict=True) if weight})
    low, high = bootstrap.ratio(column.groups, column.top, column.bottom) if bottom else (None, None)
    return MetricValue(
        metric=name,
        model_id=model,
        split=split,
        policy=policy,
        slice=part,
        value=top / bottom if bottom else None,
        numerator=top,
        denominator=int(bottom),
        groups=groups,
        ci_low=low,
        ci_high=high,
        small_sample=groups < MIN_GROUPS,
    )


def macro_f1(gold: Sequence[str], predicted: Sequence[str]) -> float | None:
    """Unweighted mean F1 over the labels that occur in either list."""
    labels = set(gold) | set(predicted)
    pairs = list(zip(gold, predicted, strict=True))
    if not pairs:
        return None
    total = 0.0
    for label in labels:
        hit = sum(a == label == b for a, b in pairs)
        total += 2 * hit / (sum(a == label for a, _ in pairs) + sum(b == label for _, b in pairs))
    return total / len(labels)


def _intent_f1(turns: Sequence[TurnResult], bootstraps: Bootstraps) -> tuple[MetricValue, ...]:
    grouped: dict[tuple[str, Split, str], list[TurnResult]] = defaultdict(list)
    for turn in turns:
        grouped[turn.model_id, turn.split, turn.mode].append(turn)
    output = []
    for (model, split, mode), rows in grouped.items():
        gold, found = [r.gold.intent.value for r in rows], [r.predicted.intent.value for r in rows]
        groups = [r.group_id for r in rows]
        value = macro_f1(gold, found)
        low, high = bootstraps[split].macro_f1(groups, gold, found)
        output.append(
            MetricValue(
                metric="rolling_intent_macro_f1" if mode == "rolling" else "intent_macro_f1",
                model_id=model,
                split=split,
                policy="scripted",
                value=value,
                numerator=(value or 0.0) * len(rows),
                denominator=len(rows),
                groups=len(set(groups)),
                ci_low=low,
                ci_high=high,
                small_sample=len(set(groups)) < MIN_GROUPS,
            )
        )
    return tuple(output)


def _after_first_error(turns: Sequence[TurnResult]) -> Iterable[tuple[str, TurnResult, Share]]:
    """How long a mistake lasts: state accuracy 1, 2 and 3 turns after the first wrong state, in rolling mode."""
    dialogues: dict[tuple[str, str], list[TurnResult]] = defaultdict(list)
    for turn in turns:
        if turn.mode == "rolling":
            dialogues[turn.model_id, turn.case_id].append(turn)
    for rows in dialogues.values():
        rows.sort(key=lambda r: r.turn_index)
        first = next((i for i, row in enumerate(rows) if not row.state_exact), None)
        if first is None:
            continue
        for distance, row in enumerate(rows[first + 1 : first + 4], start=1):
            yield f"rolling_state_accuracy_{distance}_after_error", row, (float(row.state_exact), 1.0)


def _pairs(cases: Sequence[CaseResult]) -> Iterable[tuple[CaseResult, Share]]:
    """Counterfactual siblings differ in one phrase that changes the right outcome; both have to succeed."""
    by_id = {(c.model_id, c.policy, c.case_id): c for c in cases}
    for (model, policy, case_id), sibling in by_id.items():
        if case_id.endswith("-b"):
            base = by_id.get((model, policy, case_id.removesuffix("-b") + "-a"))
            if base is not None:
                yield base, (float(base.success and sibling.success), 1.0)


# --- comparisons ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One side of a comparison. Several model ids are seeds of one model: their scores are averaged per case."""

    label: str
    model_ids: tuple[str, ...]
    policy: str = "mandatory"


def paired_differences(
    pairs: Sequence[tuple[Arm, Arm]],
    cases: Sequence[CaseResult],
    turns: Sequence[TurnResult],
    bootstraps: Bootstraps,
    slices: Mapping[str, tuple[str, ...]] | None = None,
    case_metrics: Sequence[str] = (PRIMARY, "correct_abstention_rate"),
    turn_metrics: Sequence[str] = ("turn_exact", "state_accuracy"),
) -> tuple[PairedDifference, ...]:
    """A minus B on the same cases. Slices are compared for the primary metric only."""
    extra = slices or {}
    case_rows: dict[tuple[str, str], dict[str, CaseResult]] = defaultdict(dict)
    turn_rows: dict[str, dict[str, TurnResult]] = defaultdict(dict)
    for case in cases:
        case_rows[case.model_id, case.policy][case.case_id] = case
    for turn in turns:
        if turn.mode == "teacher_forced":
            turn_rows[turn.model_id][f"{turn.case_id}/{turn.turn_index}"] = turn
    output: list[PairedDifference] = []
    for a, b in pairs:
        policy = a.policy if a.policy == b.policy else f"{a.policy} vs {b.policy}"
        for name in case_metrics:
            tables = [[case_rows[model, arm.policy] for model in arm.model_ids] for arm in (a, b)]
            output += _compare(name, CASE_METRICS[name], a, b, policy, tables, bootstraps, extra, name == PRIMARY)
        if a.policy == b.policy == "mandatory":
            for name in turn_metrics:
                turn_tables = [[turn_rows[model] for model in arm.model_ids] for arm in (a, b)]
                output += _compare(
                    name, TURN_METRICS[name], a, b, "scripted", turn_tables, bootstraps, extra, sliced=False
                )
    return tuple(output)


def _compare(  # type: ignore[no-untyped-def]
    name: str, metric, a: Arm, b: Arm, policy: str, tables, bootstraps: Bootstraps, extra, sliced: bool
) -> list[PairedDifference]:
    keys = set.intersection(*(set(table) for side in tables for table in side)) if all(map(all, tables)) else set()
    scores: dict[tuple[Split, str], list[tuple[str, float, float]]] = defaultdict(list)
    for key in sorted(keys):
        row = tables[0][0][key]
        if metric(row) is None:
            continue
        left, right = (sum(metric(table[key])[0] for table in side) / len(side) for side in tables)
        for part in _slices(row, extra) if sliced else ("all",):
            scores[row.split, part].append((row.group_id, left, right))
    output = []
    for (split, part), rows in scores.items():
        groups = [group for group, _, _ in rows]
        deltas = [left - right for _, left, right in rows]
        low, high = bootstraps[split].difference(groups, deltas)
        output.append(
            PairedDifference(
                metric=name,
                split=split,
                policy=policy,
                slice=part,
                model_a=a.label,
                model_b=b.label,
                difference=sum(deltas) / len(deltas),
                ci_low=low,
                ci_high=high,
                cases=len(rows),
                groups=len(set(groups)),
                only_a=sum(left > right for _, left, right in rows),
                only_b=sum(left < right for _, left, right in rows),
                both_wrong=sum(left == right == 0 for _, left, right in rows),
                small_sample=len(set(groups)) < MIN_GROUPS,
            )
        )
    return output


# --- confusion and confidence ---------------------------------------------------------------------------------------


def _modality(changeset: ChangeSet) -> str:
    change = _change(changeset, Slot.NONSTOP)
    if change is None:
        return "not mentioned"
    if change.operation is not SlotOp.SET:
        return change.operation.value
    return "hard" if change.modality is Modality.HARD else "soft"


def _basis(changeset: ChangeSet) -> str:
    change = _change(changeset, Slot.MAX_EXTRA_MINOR)
    if change is None or change.value is None:
        return "no amount"
    return change.basis.value if change.basis else "not stated"


CONFUSION_HEADS: dict[str, Callable[[ChangeSet], str]] = {
    "intent": lambda c: c.intent.value,
    "decision": lambda c: c.decision.value,
    "nonstop": _modality,
    "budget scope": _basis,
}


def confusion_matrices(turns: Sequence[TurnResult]) -> tuple[ConfusionMatrix, ...]:
    """Teacher-forced turns only; rows are the true labels."""
    grouped: dict[tuple[str, Split], list[TurnResult]] = defaultdict(list)
    for turn in turns:
        if turn.mode == "teacher_forced":
            grouped[turn.model_id, turn.split].append(turn)
    output = []
    for (model, split), rows in grouped.items():
        for head, label_of in CONFUSION_HEADS.items():
            counts: dict[tuple[str, str], int] = defaultdict(int)
            for row in rows:
                counts[label_of(row.gold), label_of(row.predicted)] += 1
            labels = tuple(sorted({label for pair in counts for label in pair}))
            table = tuple(tuple(counts[gold, found] for found in labels) for gold in labels)
            output.append(ConfusionMatrix(model_id=model, split=split, head=head, labels=labels, counts=table))
    return tuple(output)


def reliability_tables(turns: Sequence[TurnResult]) -> tuple[Reliability, ...]:
    """Whether confidence matches how often the whole change set is right, before and after calibration."""
    grouped: dict[tuple[str, Split], list[TurnResult]] = defaultdict(list)
    for turn in turns:
        if turn.mode == "teacher_forced":
            grouped[turn.model_id, turn.split].append(turn)
    output = []
    for (model, split), rows in grouped.items():
        right = [row.exact for row in rows]
        output.append(_reliability(model, split, False, [row.raw_confidence for row in rows], right))
        if any(row.calibrated for row in rows):
            output.append(_reliability(model, split, True, [row.confidence for row in rows], right))
    return tuple(output)


def _reliability(
    model: str, split: Split, calibrated: bool, confidence: list[float], right: list[bool], bins: int = 10
) -> Reliability:
    """Ten bins of equal width; expected calibration error weights each bin's gap by its share of turns."""
    members: list[list[int]] = [[] for _ in range(bins)]
    for index, value in enumerate(confidence):
        members[min(bins - 1, int(value * bins))].append(index)
    rows, error = [], 0.0
    for number, inside in enumerate(members):
        mean = sum(confidence[i] for i in inside) / len(inside) if inside else None
        accuracy = sum(right[i] for i in inside) / len(inside) if inside else None
        if mean is not None and accuracy is not None:
            error += len(inside) / len(right) * abs(mean - accuracy)
        rows.append(
            ReliabilityBin(
                low=number / bins,
                high=(number + 1) / bins,
                count=len(inside),
                mean_confidence=mean,
                accuracy=accuracy,
            )
        )
    return Reliability(
        model_id=model,
        split=split,
        calibrated=calibrated,
        ece=error,
        brier=sum((c - r) ** 2 for c, r in zip(confidence, right, strict=True)) / len(right),
        bins=tuple(rows),
        risk_coverage=_risk_coverage(confidence, right),
    )


def _risk_coverage(
    confidence: list[float], right: list[bool], points: int = 50
) -> tuple[tuple[float, float, float], ...]:
    """(threshold, share of turns at or above it, error rate among them) at evenly spaced coverages."""
    order = sorted(range(len(right)), key=lambda i: -confidence[i])
    curve, wrong = [], 0
    for rank, index in enumerate(order, start=1):
        wrong += not right[index]
        last_of_value = rank == len(order) or confidence[order[rank]] != confidence[index]
        if last_of_value:  # turns with equal confidence can only be accepted together
            curve.append((confidence[index], rank / len(order), wrong / rank))
    step = max(1, len(curve) // points)
    return tuple(curve[::step]) + ((curve[-1],) if (len(curve) - 1) % step else ())


def latency_percentiles(milliseconds: Sequence[float]) -> tuple[float, float]:
    """Nearest-rank p50 and p95."""
    ordered = sorted(milliseconds)
    return ordered[(len(ordered) - 1) // 2], ordered[max(0, -(-95 * len(ordered) // 100) - 1)]
