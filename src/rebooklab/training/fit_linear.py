"""Fit the shared linear baseline and write the standard model bundle."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import sklearn
import torch

from rebooklab.baselines.features import LinearConfig
from rebooklab.baselines.features import TrainingExample as LinearExample
from rebooklab.baselines.linear import LinearPredictor
from rebooklab.contracts.experiment import EnvironmentInfo, ModelManifest
from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.evaluation.scoring import turn_exact
from rebooklab.training.examples import examples
from rebooklab.training.loop import _code_version, _record_hash


def fit_linear(
    train: list[DialogueRecord],
    validation: list[DialogueRecord],
    config: LinearConfig,
    out_dir: str | Path,
    *,
    profile: str = "smoke",
    variant: str = "main",
    seed: int | None = None,
) -> ModelManifest:
    started = time.perf_counter()
    seed = config.random_state if seed is None else seed
    model_id = f"linear-{profile}-{variant}-s{seed}"

    def convert(item: Any) -> LinearExample:
        return LinearExample(item.turn, item.gold, item.roles, item.comparisons, item.bases)

    train_items = [convert(item) for item in examples(train)]
    validation_items = [convert(item) for item in examples(validation)]
    predictor = LinearPredictor().fit(
        train_items,
        validation_items,
        config,
        model_id=model_id,
        predict_without_history=variant == "no_history",
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    predictor.save(out)
    checkpoint_dir = out / "checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save({"kind": "linear", "model_id": model_id, "complete": True}, checkpoint_dir / "resume.pt")
    predictions = predictor.predict_many([item.turn for item in validation_items])
    correct = sum(
        turn_exact(item.gold, prediction.changeset, item.turn)
        for prediction, item in zip(predictions, validation_items, strict=True)
    )
    best_validation = correct / len(validation_items) if validation_items else None
    elapsed = time.perf_counter() - started
    files = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in out.iterdir()
        if path.is_file() and path.name != "manifest.json" and path.name != "curves.json"
    }
    split_hashes = {"train": _record_hash(train), "validation": _record_hash(validation)}
    parameter_count = sum(
        int(head.estimator.coef_.size + head.estimator.intercept_.size)
        for head in predictor.heads.values()
        if head.estimator is not None
    )
    manifest = ModelManifest(
        model_id=model_id,
        kind="linear",
        profile=profile,
        variant=variant,
        seed=seed,
        architecture={"family": "tfidf-logistic", "history": variant != "no_history"},
        parameters=parameter_count,
        size_bytes=sum((out / name).stat().st_size for name in files),
        files=files,
        dataset_fingerprint=hashlib.sha256((split_hashes["train"] + split_hashes["validation"]).encode()).hexdigest(),
        split_fingerprints=split_hashes,
        train_examples=len(train_items),
        selection_metric="whole_change_set_exact_match",
        best_validation=best_validation,
        label_maps={name: tuple(str(value) for value in head.labels) for name, head in predictor.heads.items()},
        environment=EnvironmentInfo(
            python=platform.python_version(),
            platform=platform.platform(),
            sklearn=sklearn.__version__,
            device="cpu",
            code_version=_code_version(),
        ),
        train_seconds=elapsed,
    )
    (out / "curves.json").write_text(json.dumps({"epochs": [], "train_seconds": elapsed}), encoding="utf-8")
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
