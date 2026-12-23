"""Stored runs: written once and complete, and able to prove that a stored case can be reproduced."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rebooklab.contracts.base import Contract
from rebooklab.contracts.dialogue import Predictor
from rebooklab.contracts.experiment import CaseReplay, CaseResult, ReplayTurn, RunManifest, RunMetrics, TurnResult
from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.data.io import canonical_json
from rebooklab.evaluation.runner import agent_config, run_case
from rebooklab.evaluation.scoring import turn_exact

_TIMINGS = {"predictor_ms", "end_to_end_ms", "total_ms"}


class ReproductionError(RuntimeError):
    """The same case, model and policy gave a different result."""


def select_replay_cases(results: Sequence[CaseResult], limit: int = 200) -> tuple[str, ...]:
    """The same cases for every model: first those the models disagree on, then those all missed, then others.

    Taken in turn from each split and ordered by a hash of the case id, so the choice does not favour a model.
    """
    outcomes: dict[str, set[bool]] = defaultdict(set)
    split_of: dict[str, str] = {}
    for row in results:
        outcomes[row.case_id].add(row.success)
        split_of[row.case_id] = row.split.value

    def order(case_id: str) -> tuple[int, str]:
        kind = 0 if len(outcomes[case_id]) == 2 else 1 if outcomes[case_id] == {False} else 2
        return kind, hashlib.sha256(case_id.encode()).hexdigest()

    queues: dict[str, list[str]] = defaultdict(list)
    for case_id in sorted(outcomes, key=order):
        queues[split_of[case_id]].append(case_id)
    share = max(1, limit // max(1, len(queues)))
    return tuple(case_id for split in sorted(queues) for case_id in queues[split][:share])


def build_replay(
    run_id: str,
    record: DialogueRecord,
    predictor: Predictor,
    policy: str,
    expected: CaseResult,
    clarify_threshold: float | None = None,
) -> CaseReplay:
    """Run a finished case again, insist on the same result, and keep the transcript with its labels."""
    result, episode = run_case(record, predictor, policy, agent_config(policy, clarify_threshold))
    different = differing_fields(expected, result)
    if different:
        raise ReproductionError(f"{record.id} with {expected.model_id}/{policy} differs in {', '.join(different)}")
    if episode is None:
        raise ReproductionError(f"{record.id}: the predictor failed, there is no conversation to store")
    return CaseReplay(
        run_id=run_id,
        case_id=record.id,
        result=expected,
        goal_stages=tuple(stage.constraints for stage in record.goal.stages),
        turns=tuple(
            ReplayTurn(
                turn=turn,
                gold=move.gold,
                gold_input=seen,
                correct=None if turn.prediction is None else turn_exact(move.gold, turn.prediction.changeset, seen),
            )
            for turn, move, seen in zip(episode.turns, episode.moves, episode.inputs, strict=True)
        ),
        initial=episode.initial,
        final=episode.final,
        seed=record.seed,
        scenario_fingerprint=record.fingerprint,
    )


def differing_fields(stored: Contract, again: Contract) -> list[str]:
    """Names of top-level fields that differ, ignoring measured times."""
    before, after = (_without_timings(item.model_dump(mode="json")) for item in (stored, again))
    return [name for name in before if before[name] != after.get(name)]


def _without_timings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_timings(item) for key, item in value.items() if key not in _TIMINGS}
    return [_without_timings(item) for item in value] if isinstance(value, list) else value


def replay_path(run_dir: Path, model_id: str, policy: str, case_id: str) -> Path:
    return run_dir / "replays" / model_id / policy / f"{case_id}.json"


def write_run(
    root: Path,
    manifest: RunManifest,
    metrics: RunMetrics,
    cases: Iterable[CaseResult],
    predictions: Iterable[TurnResult],
    replays: Iterable[CaseReplay] = (),
    curves: Mapping[str, Any] | None = None,
) -> Path:
    """Write a run under a temporary name and rename it when it is complete. An existing run is never touched."""
    target = root / manifest.run_id
    if target.exists():
        raise FileExistsError(f"run {manifest.run_id} exists already; runs are never overwritten")
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{manifest.run_id}.", dir=root))
    try:
        _write_json(stage / "manifest.json", manifest)
        _write_json(stage / "metrics.json", metrics)
        for name, rows in (("cases.jsonl", cases), ("predictions.jsonl", predictions)):
            with (stage / name).open("w", encoding="utf-8", newline="\n") as stream:
                stream.writelines(canonical_json(row.model_dump(mode="json")) + "\n" for row in rows)
        for replay in replays:
            path = replay_path(stage, replay.result.model_id, replay.result.policy, replay.case_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(path, replay)
        for model_id, curve in (curves or {}).items():  # training curves, so that the report needs nothing else
            (stage / "curves").mkdir(exist_ok=True)
            (stage / "curves" / f"{model_id}.json").write_text(canonical_json(curve) + "\n", encoding="utf-8")
        os.replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return target


def _write_json(path: Path, value: Contract) -> None:
    path.write_text(canonical_json(value.model_dump(mode="json")) + "\n", encoding="utf-8", newline="\n")


def read_manifest(run_dir: Path) -> RunManifest:
    return RunManifest.model_validate_json((run_dir / "manifest.json").read_bytes())


def read_metrics(run_dir: Path) -> RunMetrics:
    return RunMetrics.model_validate_json((run_dir / "metrics.json").read_bytes())


def read_cases(run_dir: Path) -> list[CaseResult]:
    with (run_dir / "cases.jsonl").open(encoding="utf-8") as stream:
        return [CaseResult.model_validate_json(line) for line in stream]


def read_predictions(run_dir: Path) -> Iterable[TurnResult]:
    with (run_dir / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield TurnResult.model_validate_json(line)


def reproduce(
    run_dir: Path, record: DialogueRecord, predictor: Predictor, policy: str, clarify_threshold: float | None = None
) -> list[str]:
    """Run a stored case again from its seed and name the parts of the replay that differ; empty means identical."""
    path = replay_path(run_dir, predictor.model_id, policy, record.id)
    stored = CaseReplay.model_validate_json(path.read_bytes())
    try:
        again = build_replay(stored.run_id, record, predictor, policy, stored.result, clarify_threshold)
    except ReproductionError as problem:
        return [str(problem)]
    return differing_fields(stored, again)
