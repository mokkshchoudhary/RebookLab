"""The whole experiment: data, models, calibration, validation, selection, one locked evaluation, reports.

Every step is keyed by a hash of its inputs. Finished steps are reused, so an interrupted experiment continues where
it stopped, and a changed step runs again without overwriting what was there.
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rebooklab.contracts.experiment import (
    CaseResult,
    CostRow,
    EnvironmentInfo,
    RunManifest,
    RunMetrics,
    TurnResult,
)
from rebooklab.contracts.scenario import DialogueRecord, ExpectedOutcome, Split
from rebooklab.data.authored import load_authored
from rebooklab.data.generate import build_dataset
from rebooklab.data.io import open_test_split, read_split
from rebooklab.evaluation.metrics import (
    PRIMARY,
    Arm,
    Bootstraps,
    compute_metrics,
    confusion_matrices,
    paired_differences,
    record_slices,
    reliability_tables,
)
from rebooklab.evaluation.replay import build_replay, select_replay_cases, write_run
from rebooklab.evaluation.report import render_report
from rebooklab.evaluation.runner import evaluate_bundle
from rebooklab.experiments.fingerprint import code_hash, fingerprint
from rebooklab.experiments.lock import acquire, protocol_hash
from rebooklab.experiments.models import ABLATIONS, Blocked, Job, calibrate, check_encoder, fit, read_manifest
from rebooklab.experiments.selection import Candidate, choose, choose_threshold

GOLD = "gold-state"
SCRIPTED = ("teacher_forced", "rolling")
Kind = tuple[str, float | None]
# Everything that can change a score. Report drawing is left out: a new layout must not reopen held-out data.
_EVALUATION_CODE = (
    "dialogue",
    "planning",
    "tools",
    "world",
    *(f"contracts/{name}.py" for name in ("agent", "base", "dialogue", "experiment", "planning", "scenario", "world")),
    *(
        f"evaluation/{name}.py"
        for name in ("bootstrap", "checker", "cost", "gold", "metrics", "replay", "runner", "scoring", "simulated_user")
    ),
)
_CHOSEN_PER_JOB = {"profile", "seed", "variant", "device", "resume"}


def log(message: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


@dataclass(frozen=True)
class Config:
    profile: str
    training: dict[str, Any]
    data_seed: int = 42
    models: tuple[str, ...] = ("rules", "linear", "neural")
    neural_seeds: tuple[int, ...] = (17,)
    ablations: tuple[str, ...] = ()
    linear: dict[str, Any] = field(default_factory=dict)
    pretrained: dict[str, Any] = field(default_factory=dict)
    thresholds: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    threshold_dialogues: int = 400
    cost_dialogues: int = 40
    replays_per_model: int = 200
    bootstrap_samples: int = 2000
    workers: int = 2
    data_workers: int | None = None
    device: str = "auto"

    @classmethod
    def load(cls, path: Path) -> Config:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path.name} has unknown settings: {', '.join(sorted(unknown))}")
        settings: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
        for name in ("training", "pretrained"):  # named files, relative to the folder that holds configs/
            if name in settings:
                body = yaml.safe_load((path.resolve().parents[1] / settings[name]).read_text(encoding="utf-8"))
                settings[name] = {k: v for k, v in body.items() if k not in _CHOSEN_PER_JOB}
        config = cls(**settings)
        wrong = set(config.models) - {"rules", "linear", "neural", "pretrained"} | set(config.ablations) - set(
            ABLATIONS
        )
        if wrong:
            raise ValueError(f"{path.name} names unknown models or ablations: {', '.join(sorted(wrong))}")
        return config

    def jobs(self) -> list[Job]:
        jobs = [Job("rules")] if "rules" in self.models else []
        jobs += [Job("linear", self.neural_seeds[0])] if "linear" in self.models else []
        if "neural" in self.models:
            jobs += [Job("neural", seed) for seed in self.neural_seeds]
            jobs += [Job("neural", self.neural_seeds[0], variant) for variant in self.ablations]
        return jobs + ([Job("pretrained", self.neural_seeds[0])] if "pretrained" in self.models else [])

    def settings(self, kind: str) -> dict[str, Any]:
        return {"neural": self.training, "linear": self.linear, "pretrained": self.pretrained}.get(kind, {})


def data_directory(root: Path, profile: str, seed: int = 42) -> Path:
    return root / "artifacts" / "data" / f"{profile}-{seed}"


@dataclass
class Experiment:
    root: Path
    config: Config

    def __post_init__(self) -> None:
        self.data = data_directory(self.root, self.config.profile, self.config.data_seed)
        self.notes: list[str] = []
        self.bundles: dict[str, Path] = {}
        # Taken once: editing the evaluation code during a long run must not mix two versions silently.
        self.evaluation_code = code_hash(_EVALUATION_CODE)

    # --- Steps ----------------------------------------------------------------------------------------------------

    def prepare(self) -> None:
        """Data, models and calibration."""
        if not (self.data / "manifest.json").exists():
            log(f"build data {self.data.name}")
            build_dataset(self.config.profile, self.config.data_seed, self.data, self.config.data_workers)
        for job in self.config.jobs():
            model_id = job.model_id(self.config.profile)
            try:
                if job.kind == "pretrained":
                    check_encoder()
                settings = self.config.settings(job.kind)
                bundle = fit(self.root, self.data, self.config.profile, job, settings, self.config.device, log)
            except Blocked as problem:
                self.notes.append(f"{model_id} was not run. Blocked: {problem}")
                log(self.notes[-1])
                continue
            calibrate(bundle, self.data, log)
            self.bundles[model_id] = bundle

    def validate(self) -> tuple[Path, dict[str, Any]]:
        """Score every model on validation data, choose thresholds and the deployment model, and store the run."""
        started = time.perf_counter()
        records = {Split.VALIDATION: list(read_split(self.data, Split.VALIDATION))}
        few = records[Split.VALIDATION][: self.config.threshold_dialogues]
        thresholds: dict[str, float] = {}
        tables: dict[str, list[dict[str, float]]] = {}
        for model_id in self._main():
            if read_manifest(self.bundles[model_id]).kind == "rules":
                continue
            kinds: list[Kind] = [("uncertainty", value) for value in self.config.thresholds]
            rows = self._evaluate(model_id, "threshold search", few, kinds)
            tables[model_id] = [
                {"threshold": value, **_summary(cases)} for (_, value), cases in zip(kinds, rows, strict=True) if value
            ]
            thresholds[model_id] = choose_threshold(tables[model_id])
        cases, turns = self._score(records, thresholds)
        costs = self._costs(records[Split.VALIDATION])
        chosen = choose([self._candidate(model_id, cases, costs) for model_id in self._main()])
        selection = {**chosen, "thresholds": thresholds, "threshold_tables": tables, "data": "validation only"}
        selected = str(chosen["model_id"])
        log(f"selected {selected}: {chosen['reason']}")
        if not chosen["eligible"]:
            self.notes.append(f"{selected}: {chosen['reason']}.")
        button = self._evaluate(selected, "validation button", records[Split.VALIDATION], [("button", None)])[0]
        run_dir = self._store("validation", records, [*cases, *button], turns, costs, thresholds, selected, started)
        text = json.dumps(selection, indent=2) + "\n"
        for path in (run_dir / "selection.json", self._folder() / "selection.json"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return run_dir, selection

    def lock(self, selection: dict[str, Any], reopen: str | None = None) -> Path:
        """Open the held-out splits once, under the frozen protocol, and store the run."""
        started = time.perf_counter()
        protocol = protocol_hash(self.root / "docs" / "evaluation-plan.md")
        dataset = self._fingerprint()
        steps = {model_id: self._step(bundle) for model_id, bundle in self.bundles.items()}
        run_id = self._run_id(
            "locked", protocol, dataset, steps, selection["model_id"], selection["thresholds"], reopen
        )
        entry = acquire(
            self.root / "artifacts" / "locks" / f"{dataset}.json",
            dataset=dataset,
            models=list(self.bundles),
            protocol=protocol,
            run_id=run_id,
            reopen=reopen,
        )
        if entry["reopened"]:
            self.notes.append(f"Reopened test data: {entry['reopen_reason']}. Earlier runs are kept.")
        reason = f"locked run {run_id}, protocol {protocol[:12]}"
        records: dict[Split, list[DialogueRecord]] = {
            split: list(open_test_split(self.data, split, reason)) for split in (Split.TEST_ID, Split.TEST_CHALLENGE)
        }
        pack = self.root / "fixtures" / "authored" / "pack.yaml"
        if pack.exists():
            records[Split.TEST_AUTHORED] = list(load_authored(pack))
        cases, turns = self._score(records, selection["thresholds"])
        for split, rows in records.items():
            if split is not Split.TEST_AUTHORED:
                cases += self._evaluate(selection["model_id"], f"{split.value} button", rows, [("button", None)])[0]
        costs = self._costs(list(read_split(self.data, Split.VALIDATION)))
        return self._store(
            "locked", records, cases, turns, costs, selection["thresholds"], selection["model_id"], started, run_id
        )

    # --- Parts ------------------------------------------------------------------------------------------------------

    def _main(self) -> list[str]:
        return [model_id for model_id, bundle in self.bundles.items() if read_manifest(bundle).variant == "main"]

    def _folder(self) -> Path:
        return self.root / "artifacts" / "experiments" / self.config.profile

    def _fingerprint(self) -> str:
        return str(json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))["fingerprint"])

    @staticmethod
    def _step(bundle: Path) -> str:
        return str(json.loads((bundle / "step.json").read_text(encoding="utf-8"))["fingerprint"])

    def _run_id(self, kind: str, *inputs: Any) -> str:
        return f"{self.config.profile}-{kind}-{fingerprint(inputs=inputs, code=self.evaluation_code)[:8]}"

    def _score(
        self, records: dict[Split, list[DialogueRecord]], thresholds: dict[str, float]
    ) -> tuple[list[CaseResult], list[TurnResult]]:
        """Scripted and interactive results of every model, and the interactive gold-state diagnostic."""
        cases: list[CaseResult] = []
        turns: list[TurnResult] = []
        for split, rows in records.items():
            for model_id in [*self.bundles, GOLD]:
                kinds: list[Kind] = [] if model_id == GOLD else [(mode, None) for mode in SCRIPTED]
                if split is not Split.TEST_AUTHORED:  # the authored pack is a script; it has no simulated passenger
                    kinds.append(("mandatory", None))
                    if model_id in thresholds:
                        kinds.append(("uncertainty", thresholds[model_id]))
                if not kinds:
                    continue
                for (kind, _), found in zip(kinds, self._evaluate(model_id, split.value, rows, kinds), strict=True):
                    (turns if kind in SCRIPTED else cases).extend(found)
        return cases, turns

    def _evaluate(
        self, model_id: str, what: str, records: Sequence[DialogueRecord], kinds: Sequence[Kind]
    ) -> list[list[Any]]:
        """evaluate_bundle with its results kept on disk, so an interrupted experiment does not repeat them."""
        bundle = self.bundles.get(model_id)
        key = fingerprint(
            model=self._step(bundle) if bundle else model_id,
            code=self.evaluation_code,
            records=[record.fingerprint for record in records],
            kinds=kinds,
        )
        folder = self.root / "artifacts" / "experiments" / "steps" / "evaluate" / f"{model_id}-{key[:16]}"
        if not (folder / "done").exists():
            began = time.perf_counter()
            results = evaluate_bundle(bundle, records, kinds, workers=self.config.workers)
            folder.mkdir(parents=True, exist_ok=True)
            for index, rows in enumerate(results):
                lines = "".join(row.model_dump_json() + "\n" for row in rows)
                (folder / f"{index}.jsonl").write_text(lines, encoding="utf-8")
            (folder / "done").write_text("", encoding="utf-8")
            log(f"evaluated {model_id} on {what}: {len(records)} dialogues, {time.perf_counter() - began:.0f} s")
        return [
            [
                (TurnResult if kind in SCRIPTED else CaseResult).model_validate_json(line)
                for line in (folder / f"{index}.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            for index, (kind, _) in enumerate(kinds)
        ]

    def _costs(self, records: Sequence[DialogueRecord]) -> list[CostRow]:
        """Latency of each main model, measured once, alone, on fixed validation dialogues."""
        from rebooklab.evaluation.cost import measure_cost

        rows = []
        for model_id in self._main():
            bundle = self.bundles[model_id]
            key = fingerprint(model=self._step(bundle), code=self.evaluation_code, dialogues=self.config.cost_dialogues)
            path = self.root / "artifacts" / "experiments" / "steps" / "cost" / f"{model_id}-{key[:16]}.json"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                row = measure_cost(bundle, records[: self.config.cost_dialogues])
                path.write_text(row.model_dump_json(indent=2) + "\n", encoding="utf-8")
                log(f"measured {model_id}: p95 {row.p95_ms:.1f} ms")
            rows.append(CostRow.model_validate_json(path.read_bytes()))
        return rows

    def _candidate(self, model_id: str, cases: Sequence[CaseResult], costs: Sequence[CostRow]) -> Candidate:
        rows = [row for row in cases if row.model_id == model_id and row.policy == "mandatory"]
        manifest = read_manifest(self.bundles[model_id])
        return Candidate(
            model_id=model_id,
            kind=manifest.kind,
            false_confirmation_rate=sum(row.false_confirmation for row in rows) / len(rows),
            p95_ms=next(row.p95_ms for row in costs if row.model_id == model_id),
            size_bytes=manifest.size_bytes,
            **_summary(rows),
        )

    def comparisons(self, selected: str) -> list[tuple[Arm, Arm]]:
        """The comparison pairs in the order of the evaluation plan. The first one is the primary comparison."""
        profile, first = self.config.profile, self.config.neural_seeds[0]
        ids = {kind: tuple(i for i in self._main() if read_manifest(self.bundles[i]).kind == kind) for kind in
               ("rules", "linear", "neural", "pretrained")}  # fmt: skip
        arms = {kind: Arm(kind, found) for kind, found in ids.items() if found}
        one = f"neural-{profile}-main-s{first}"
        single = Arm(f"neural seed {first}", (one,)) if one in self.bundles else None
        ablated = {v: Arm(v, (i,)) for v in ABLATIONS if (i := f"neural-{profile}-{v}-s{first}") in self.bundles}
        wanted = [
            (arms.get("neural"), arms.get("rules")),
            (arms.get("neural"), arms.get("linear")),
            (arms.get("linear"), arms.get("rules")),
            (arms.get("pretrained"), arms.get("neural")),
            (arms.get("pretrained"), arms.get("rules")),
            (Arm(f"{selected} asking when unsure", (selected,), "uncertainty"), Arm(selected, (selected,)))
            if selected != "rules"
            else (None, None),
            (single, ablated.get("no_history")),
            (single, ablated.get("no_counterfactual")),
            (ablated.get("size_matched"), ablated.get("no_counterfactual")),
        ]
        return [(a, b) for a, b in wanted if a is not None and b is not None]

    def _replays(
        self,
        run_id: str,
        records: dict[Split, list[DialogueRecord]],
        cases: Sequence[CaseResult],
        thresholds: dict[str, float],
        selected: str,
    ) -> list[Any]:
        """Transcripts of the same cases for one model of each kind, and for the selected model's other policies."""
        from rebooklab.models.registry import load_predictor

        shown: dict[str, list[str]] = {selected: ["mandatory", "button"]}
        if selected in thresholds:
            shown[selected].append("uncertainty")
        kinds = {read_manifest(self.bundles[selected]).kind}
        for model_id in self._main():
            kind = read_manifest(self.bundles[model_id]).kind
            if kind not in kinds:
                kinds.add(kind)
                shown[model_id] = ["mandatory"]
        rows = {(row.model_id, row.policy, row.case_id): row for row in cases}
        judged = [row for row in cases if row.policy == "mandatory" and row.model_id in shown]
        wanted = select_replay_cases(judged, self.config.replays_per_model)
        by_id = {record.id: record for found in records.values() for record in found}
        replays = []
        for model_id, policies in shown.items():
            predictor = load_predictor(self.bundles[model_id])
            for policy in policies:
                threshold = thresholds.get(model_id) if policy == "uncertainty" else None
                for case_id in wanted:
                    expected = rows[model_id, policy, case_id]
                    replays.append(build_replay(run_id, by_id[case_id], predictor, policy, expected, threshold))
        return replays

    def _store(
        self,
        kind: str,
        records: dict[Split, list[DialogueRecord]],
        cases: list[CaseResult],
        turns: list[TurnResult],
        costs: list[CostRow],
        thresholds: dict[str, float],
        selected: str,
        started: float,
        run_id: str | None = None,
    ) -> Path:
        steps = {model_id: self._step(bundle) for model_id, bundle in self.bundles.items()}
        run_id = run_id or self._run_id(kind, self._fingerprint(), steps, selected, thresholds)
        folder = self.root / "artifacts" / "runs" / run_id
        if (folder / "manifest.json").exists():
            log(f"reuse run {run_id}")
            return folder
        log(f"summarise {run_id}")
        slices = {record.id: record_slices(record) for rows in records.values() for record in rows}
        boot = Bootstraps([*cases, *turns], self.config.bootstrap_samples)
        metrics = RunMetrics(
            run_id=run_id,
            metrics=compute_metrics(cases, turns, boot, slices),
            differences=paired_differences(self.comparisons(selected), cases, turns, boot, slices),
            reliability=reliability_tables(turns),
            confusion=confusion_matrices(turns),
            costs=tuple(costs),
        )
        data = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        curves = {
            model_id: json.loads((bundle / "curves.json").read_text(encoding="utf-8"))
            for model_id, bundle in self.bundles.items()
            if (bundle / "curves.json").exists()
        }
        plan = self.root / "docs" / "evaluation-plan.md"
        manifest = RunManifest(
            run_id=run_id,
            title=f"{self.config.profile.capitalize()} profile, {kind} evaluation",
            profile=self.config.profile,
            kind=kind,
            config={
                "selected_model": selected,
                "data_seed": self.config.data_seed,
                "workers": self.config.workers,
                "threshold_dialogues": self.config.threshold_dialogues,
                **{f"clarify_threshold:{model_id}": value for model_id, value in thresholds.items()},
            },
            dataset_fingerprint=data["fingerprint"],
            split_fingerprints={
                split.value: data["split_sha256"].get(split.value) or fingerprint(records=[r.fingerprint for r in rows])
                for split, rows in records.items()
            },
            splits=tuple(records),
            models=tuple(read_manifest(bundle) for bundle in self.bundles.values()),
            policies=tuple(dict.fromkeys(row.policy for row in cases)),
            protocol_sha256=protocol_hash(plan) if kind == "locked" else None,
            bootstrap_samples=self.config.bootstrap_samples,
            environment=environment(self.evaluation_code),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            elapsed_seconds=round(time.perf_counter() - started, 1),
            notes=tuple(self.notes),
        )
        replays = self._replays(run_id, records, cases, thresholds, selected)
        write_run(self.root / "artifacts" / "runs", manifest, metrics, cases, turns, replays, curves)
        render_report(folder)
        log(f"wrote {folder / 'report.html'}")
        return folder


def _summary(cases: Sequence[CaseResult]) -> dict[str, float]:
    wanted = [row for row in cases if row.expected is ExpectedOutcome.BOOK]
    return {
        PRIMARY: sum(row.valid_booking for row in wanted) / max(1, len(wanted)),
        "clarifications": sum(row.clarifications for row in cases) / max(1, len(cases)),
    }


def environment(code_version: str) -> EnvironmentInfo:
    import sklearn
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return EnvironmentInfo(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        sklearn=sklearn.__version__,
        device="evaluation on cpu; training device in each model manifest",
        gpu=gpu,
        code_version=code_version,
    )


def run_experiment(
    root: Path, config: Config, *, reopen: str | None = None, validation_only: bool = False
) -> dict[str, Any]:
    """Run or continue an experiment and return where its results are."""
    started = time.perf_counter()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    experiment = Experiment(root, config)
    experiment.prepare()
    validation, selection = experiment.validate()
    locked = None if validation_only else experiment.lock(selection, reopen)
    return {
        "profile": config.profile,
        "selected_model": selection["model_id"],
        "reason": selection["reason"],
        "validation_report": str(validation / "report.html"),
        "locked_report": str(locked / "report.html") if locked else None,
        "notes": list(experiment.notes),
        "seconds": round(time.perf_counter() - started, 1),
    }
