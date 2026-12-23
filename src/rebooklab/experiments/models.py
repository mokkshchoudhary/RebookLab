"""Fit, reuse and calibrate the model bundles of an experiment."""

from __future__ import annotations

import json
import os
import random
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rebooklab.contracts.experiment import ModelManifest
from rebooklab.contracts.scenario import DialogueRecord, Split
from rebooklab.data.io import read_split
from rebooklab.experiments.fingerprint import code_hash, fingerprint

ABLATIONS = ("no_history", "no_counterfactual", "size_matched")
# The code each kind of model depends on. Nothing else may be listed: a match reuses a bundle, a difference retrains it.
_SHARED = (
    "contracts/base.py",
    "contracts/dialogue.py",
    "dialogue/candidates.py",
    "dialogue/decoder.py",
    "dialogue/state.py",
)
_FITTED = (*_SHARED, "data/labels.py", "evaluation/scoring.py", "training/examples.py")
_NETWORK = (*_FITTED, "models/encoding.py", "models/network.py", "training/loop.py")
_CODE = {
    "rules": (*_SHARED, "baselines/rules.py"),
    "linear": (*_FITTED, "baselines/features.py", "baselines/linear.py", "training/fit_linear.py"),
    "neural": (*_NETWORK, "models/neural.py"),
    "pretrained": (*_NETWORK, "models/pretrained.py", "training/pretrained.py"),
}
Log = Callable[[str], None]


class Blocked(RuntimeError):
    """A comparison that cannot run here, with the reason. It is reported, never replaced."""


@dataclass(frozen=True)
class Job:
    kind: str
    seed: int = 0
    variant: str = "main"

    def model_id(self, profile: str) -> str:
        return "rules" if self.kind == "rules" else f"{self.kind}-{profile}-{self.variant}-s{self.seed}"


def read_manifest(bundle: Path) -> ModelManifest:
    return ModelManifest.model_validate_json((bundle / "manifest.json").read_bytes())


def training_records(records: Sequence[DialogueRecord], variant: str) -> list[DialogueRecord]:
    """The training dialogues of a variant.

    no_counterfactual drops the second half of every counterfactual pair; size_matched drops as many dialogues that
    belong to no pair. Both keep the same number, so their difference is the effect of the pairs alone.
    """
    if variant not in ("no_counterfactual", "size_matched"):
        return list(records)
    siblings = {record.id for record in records if record.id.endswith("-b")}
    if variant == "no_counterfactual":
        return [record for record in records if record.id not in siblings]
    paired = {record.group_id for record in records if record.id in siblings}
    loose = sorted(record.id for record in records if record.group_id not in paired)
    if len(loose) < len(siblings):
        raise ValueError("not enough unpaired dialogues to match the size of the no_counterfactual variant")
    dropped = set(random.Random(17).sample(loose, len(siblings)))
    return [record for record in records if record.id not in dropped]


def fit(
    root: Path, data: Path, profile: str, job: Job, settings: dict[str, Any], device: str = "auto", log: Log = print
) -> Path:
    """Return the finished bundle for a job, training it unless one with the same inputs exists.

    A bundle made from other inputs is moved to artifacts/models-archive, not overwritten. Training happens in a
    directory named after its inputs and continues there after an interruption.
    """
    model_id = job.model_id(profile)
    data_print = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["fingerprint"]
    if job.kind == "rules":  # the same rules serve every profile; they learn nothing from data
        profile, data_print = "any", "none"
    target = root / "artifacts" / "models" / model_id
    inputs = fingerprint(
        job=job.__dict__, profile=profile, data=data_print, settings=settings, code=code_hash(_CODE[job.kind])
    )
    if (target / "manifest.json").exists():
        step = target / "step.json"
        previous = json.loads(step.read_text(encoding="utf-8"))["fingerprint"] if step.exists() else "unknown"
        if previous == inputs:
            log(f"reuse {model_id}")
            return target
        archive = root / "artifacts" / "models-archive" / f"{model_id}-{previous[:8]}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            shutil.rmtree(target)
        else:
            os.replace(target, archive)
        log(f"{model_id} was made from other inputs; kept as {archive.name}")
    stage = root / "artifacts" / "experiments" / "partial" / f"{model_id}-{inputs[:8]}"
    stage.mkdir(parents=True, exist_ok=True)
    log(f"train {model_id}")
    _train(job, profile, data, settings, device, stage)
    (stage / "step.json").write_text(json.dumps({"fingerprint": inputs}) + "\n", encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, target)
    log(f"trained {model_id}: validation exact {read_manifest(target).best_validation}")
    return target


def _train(job: Job, profile: str, data: Path, settings: dict[str, Any], device: str, stage: Path) -> None:
    if job.kind == "rules":
        from rebooklab.training.fit_rules import write_rules_manifest

        write_rules_manifest(profile, stage)
        return
    train = training_records(read_split(data, Split.TRAIN), job.variant)
    validation = list(read_split(data, Split.VALIDATION))
    if job.kind == "linear":
        from rebooklab.baselines.features import LinearConfig
        from rebooklab.training.fit_linear import fit_linear

        config = LinearConfig(random_state=job.seed, **settings)
        fit_linear(train, validation, config, stage, profile=profile, variant=job.variant, seed=job.seed)
    elif job.kind == "neural":
        from rebooklab.training.loop import TrainConfig
        from rebooklab.training.loop import train as train_neural

        chosen = {**settings, "profile": profile, "variant": job.variant, "seed": job.seed, "device": device}
        train_neural(TrainConfig(**chosen, resume=True), train, validation, stage)
    elif job.kind == "pretrained":
        from rebooklab.training.pretrained import PretrainedConfig, train_pretrained

        chosen = {**settings, "profile": profile, "seed": job.seed, "device": device}
        train_pretrained(PretrainedConfig(**chosen, resume=True), train, validation, stage)
    else:
        raise ValueError(f"unknown model kind {job.kind}")


def check_encoder() -> None:
    """Raise Blocked when the pinned public encoder is not in the local cache."""
    try:
        from rebooklab.models.pretrained import encoder_directory, verify_encoder

        verify_encoder(encoder_directory())
    except Exception as problem:
        raise Blocked(f"pretrained encoder unavailable: {problem}") from problem


def calibrate(bundle: Path, data: Path, log: Log = print) -> None:
    """Fit the confidence calibrator on the calibration split, with the recorded context, once per bundle."""
    from rebooklab.evaluation.scoring import turn_exact
    from rebooklab.models.calibration import fit_and_save
    from rebooklab.models.registry import load_predictor

    if read_manifest(bundle).kind == "rules" or (bundle / "calibration.json").exists():
        return  # the rules have one-hot scores, which carry nothing to calibrate
    predictor = load_predictor(bundle)
    pairs = []
    for record in read_split(data, Split.CALIBRATION):
        for turn in record.turns:
            prediction = predictor.predict(turn.input)
            pairs.append((prediction, turn_exact(turn.gold, prediction.changeset, turn.input)))
    fit_and_save(predictor, pairs, bundle)
    log(f"calibrated {bundle.name} on {len(pairs)} turns")
