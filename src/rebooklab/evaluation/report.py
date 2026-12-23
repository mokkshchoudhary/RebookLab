"""Turns a stored run into one self-contained HTML page and a CSV. Reads nothing outside the run directory."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined

from rebooklab.contracts.base import pounds
from rebooklab.contracts.dialogue import ChangeSet
from rebooklab.contracts.experiment import (
    CaseReplay,
    CaseResult,
    FailureStage,
    MetricValue,
    Reliability,
    RunManifest,
    RunMetrics,
)
from rebooklab.contracts.scenario import Split
from rebooklab.evaluation import charts
from rebooklab.evaluation.metrics import CLARIFICATION_BUDGETS, PRIMARY
from rebooklab.evaluation.replay import read_cases, read_manifest, read_metrics

MAX_EMBEDDED = 60
GOLD = "gold-state"
SPLIT_NAMES = {
    Split.TRAIN: "Training",
    Split.VALIDATION: "Validation (used for tuning)",
    Split.CALIBRATION: "Calibration",
    Split.TEST_ID: "Test, familiar wording",
    Split.TEST_CHALLENGE: "Test, unseen wording and routes",
    Split.TEST_AUTHORED: "Test, written by a coding agent (not human data)",
    Split.DEVELOPMENT: "Development",
}
# (metric, heading, form). Things that should never happen are shown as counts, not as rates.
TABLES = {
    "Does it understand passengers?": (
        ("turn_exact", "Whole turn right", "share"),
        ("state_accuracy", "State right", "share"),
        ("rolling_state_accuracy", "State right, own history", "share"),
        ("intent_macro_f1", "Intent macro F1", "number"),
        ("value_exact", "Values right", "share"),
        ("operation_exact", "Operations right", "share"),
        ("candidate_recall", "Candidate recall", "share"),
        ("hard_soft_error_rate", "Hard/soft confused", "count"),
        ("party_person_error_rate", "Each/altogether confused", "count"),
        ("inclusive_exclusive_error_rate", "By/before confused", "count"),
        ("false_approval_rate", "Heard a yes that was not there", "count"),
        ("missed_approval_rate", "Missed a yes", "count"),
    ),
    "Does it act correctly, and choose well?": (
        ("correct_abstention_rate", "Right not to book", "share"),
        ("recovery_rate", "Recovered after a shock", "share"),
        ("counterfactual_pair_rate", "Both siblings right", "share"),
        ("best_route_rate", "Chose a best route", "share"),
        ("avoidable_extra_minor", "Avoidable extra per booking", "money"),
        ("extra_stops", "Extra stops per booking", "number"),
        ("false_confirmation_rate", "Wrote without a yes", "count"),
        ("unauthorised_booking_rate", "Booked without a yes", "count"),
        ("constraint_violation_rate", "Broke a limit", "count"),
        ("duplicate_write_rate", "Booked twice", "count"),
    ),
    "What does it ask of the passenger?": (
        ("clarifications_per_task", "Questions per task", "number"),
        ("unnecessary_clarification_rate", "Needless questions", "share"),
        ("useful_clarification_rate", "Answers that changed the best route", "share"),
        ("passenger_turns", "Passenger messages", "number"),
        ("tool_calls", "Tool calls", "number"),
        *((f"{PRIMARY}_within_{n}_questions", f"Valid, at most {n} questions", "share") for n in CLARIFICATION_BUDGETS),
    ),
}

Overall = dict[tuple[str, str, Split, str], MetricValue]


def render_report(run_dir: Path) -> Path:
    """Write report.html and metrics.csv into the run directory."""
    manifest, metrics, cases = read_manifest(run_dir), read_metrics(run_dir), read_cases(run_dir)
    environment = Environment(
        loader=PackageLoader("rebooklab.evaluation"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.globals |= {
        "interval_chart": charts.interval_chart,
        "reliability_chart": charts.reliability_chart,
        "risk_chart": charts.risk_chart,
        "curve_chart": charts.curve_chart,
        "percent": charts.percent,
        "points": charts.points,
        "interval": charts.interval,
        "said": _said,
    }
    page = environment.get_template("report.html.j2").render(_context(run_dir, manifest, metrics, cases))
    path = run_dir / "report.html"
    path.write_text(page, encoding="utf-8", newline="\n")
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(MetricValue.model_fields))
        writer.writeheader()
        writer.writerows(row.model_dump(mode="json") for row in metrics.metrics)
    return path


def _context(run_dir: Path, manifest: RunManifest, metrics: RunMetrics, cases: list[CaseResult]) -> dict[str, Any]:
    overall: Overall = {(m.metric, m.model_id, m.split, m.policy): m for m in metrics.metrics if m.slice == "all"}
    models = list(dict.fromkeys(m.model_id for m in metrics.metrics))
    policies = [policy for policy in manifest.policies if any(case.policy == policy for case in cases)]
    reliability: dict[str, list[Reliability]] = defaultdict(list)
    for table in metrics.reliability:
        reliability[f"{table.model_id}, {SPLIT_NAMES[table.split]}"].append(table)
    return {
        "run": manifest,
        "models": models,
        "sections": [_section(split, metrics, cases, overall, models, policies) for split in manifest.splits],
        "tables": [
            _table(title, columns, manifest.splits, overall, models, policies) for title, columns in TABLES.items()
        ],
        "costs": metrics.costs,
        "reliability": list(reliability.items()),
        "confusion": [(f"{m.model_id}, {SPLIT_NAMES[m.split]}, {m.head}", m) for m in metrics.confusion],
        "curves": _curves(run_dir),
        "stages": [stage.value for stage in FailureStage if stage is not FailureStage.NONE],
        "failures": _failures(cases),
        "replays": _replays(run_dir),
    }


def _section(
    split: Split,
    metrics: RunMetrics,
    cases: list[CaseResult],
    overall: Overall,
    models: list[str],
    policies: list[str],
) -> dict[str, Any]:
    rows = [case for case in cases if case.split is split and case.policy == "mandatory"]
    differences = [d for d in metrics.differences if d.split is split and d.slice == "all"]
    compared = [case for case in rows if case.model_id != GOLD]
    winners: dict[str, list[str]] = {case.case_id: [] for case in compared}
    for case in compared:
        if case.success:
            winners[case.case_id].append(case.model_id)
    alone: dict[str, list[str]] = defaultdict(list)
    for case_id, names in winners.items():
        if len(names) == 1:
            alone[names[0]].append(case_id)
    return {
        "split": split,
        "name": SPLIT_NAMES[split],
        "cases": len({case.case_id for case in rows}),
        "groups": len({case.group_id for case in rows}),
        "primary": [
            (policy, [overall[key] for model in models if (key := (PRIMARY, model, split, policy)) in overall])
            for policy in policies
        ],
        "differences": [d for d in differences if d.metric == PRIMARY],
        "other_differences": [d for d in differences if d.metric != PRIMARY],
        "slices": _slices(metrics, split, models),
        "only": dict(alone) if len({case.model_id for case in compared}) > 1 else {},
        "missed": sorted(case_id for case_id, names in winners.items() if not names),
    }


def _slices(metrics: RunMetrics, split: Split, models: list[str]) -> list[tuple[str, int, int, list[str]]]:
    """The primary metric for each kind of case: name, cases, groups and one cell per model."""
    cells = {
        (m.slice, m.model_id): m
        for m in metrics.metrics
        if m.metric == PRIMARY and m.split is split and m.policy == "mandatory" and m.slice != "all" and m.denominator
    }
    rows = []
    for name in sorted({name for name, _ in cells}):
        first = next(cells[name, model] for model in models if (name, model) in cells)
        shown = [show(cells.get((name, model)), "share") for model in models]
        rows.append((name, first.denominator, first.groups, shown))
    return rows


def _table(
    title: str,
    columns: Sequence[tuple[str, str, str]],
    splits: Sequence[Split],
    overall: Overall,
    models: list[str],
    policies: list[str],
) -> dict[str, Any]:
    parts = []
    for split in splits:
        for policy in ("scripted", *policies):
            measured = [m for m in models if any((metric, m, split, policy) in overall for metric, _, _ in columns)]
            if measured:
                caption = SPLIT_NAMES[split] + ("" if policy == "scripted" else f", {policy} policy")
                rows = [
                    (model, [show(overall.get((metric, model, split, policy)), form) for metric, _, form in columns])
                    for model in measured
                ]
                parts.append({"caption": caption, "rows": rows})
    return {"title": title, "headings": [heading for _, heading, _ in columns], "parts": parts}


def show(row: MetricValue | None, form: str) -> str:
    if row is None:
        return "not run"
    if row.value is None:
        return "no cases"
    if form == "share":
        return charts.percent(row.value)
    if form == "count":
        return f"{row.numerator:.0f} of {row.denominator}"
    return pounds(round(row.value)) if form == "money" else f"{row.value:.2f}"


def _said(changeset: ChangeSet) -> str:
    """A change set in one readable line."""
    parts = [changeset.intent.value]
    if changeset.decision.value != "none":
        parts.append(f"{changeset.decision.value} {changeset.option_ref or ''}".strip())
    for change in changeset.changes:
        words = [change.slot.value, change.operation.value]
        words += [str(change.value)] if change.value is not None else []
        words += [item.value for item in (change.comparison, change.basis, change.modality) if item is not None]
        parts.append(" ".join(words))
    parts += [f"open: {item.slot.value if item.slot else 'consent'}" for item in changeset.unresolved]
    return "; ".join(parts)


def _failures(cases: list[CaseResult]) -> list[tuple[str, str, dict[str, int]]]:
    counts: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for case in cases:
        if case.policy == "mandatory" and not case.success:
            counts[case.split.value, case.model_id][case.first_failure.value] += 1
    return [(split, model, stages) for (split, model), stages in sorted(counts.items())]


def _curves(run_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    paths = sorted((run_dir / "curves").glob("*.json"))
    return [(path.stem, json.loads(path.read_text(encoding="utf-8"))["epochs"]) for path in paths]


def _replays(run_dir: Path) -> dict[str, Any]:
    """Failed transcripts to show in the page, the same number per model; the others stay on disk."""
    by_model: dict[str, list[Path]] = defaultdict(list)
    for path in sorted((run_dir / "replays").glob("*/mandatory/*.json")):
        by_model[path.parts[-3]].append(path)
    embedded: list[CaseReplay] = []
    for paths in by_model.values():
        wanted = MAX_EMBEDDED // len(by_model)
        for path in paths:
            if wanted == 0:
                break
            replay = CaseReplay.model_validate_json(path.read_bytes())
            if not replay.result.success:
                embedded.append(replay)
                wanted -= 1
    return {"embedded": embedded, "others": sum(map(len, by_model.values())) - len(embedded)}
