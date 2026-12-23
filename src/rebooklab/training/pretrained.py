"""Two-stage, offline fine-tuning of the pinned MiniLM encoder."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from rebooklab.contracts.dialogue import Decision, Intent, Role, SlotOp
from rebooklab.contracts.experiment import EnvironmentInfo, ModelManifest
from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.dialogue.decoder import decode
from rebooklab.evaluation.scoring import turn_exact
from rebooklab.models.pretrained import (
    ENCODER_LICENSE,
    ENCODER_REPOSITORY,
    ENCODER_REVISION,
    ENCODER_SHA256,
    PretrainedNet,
    PretrainedPredictor,
    load_local_encoder,
)
from rebooklab.training.examples import TrainingExample, examples
from rebooklab.training.loop import (
    _code_version,
    _losses,
    _numpy_rng_restore,
    _numpy_rng_state,
    _peak_memory_bytes,
    _python_rng_state,
    _record_hash,
    _seed,
)


@dataclass(frozen=True)
class PretrainedConfig:
    profile: str = "smoke"
    seed: int = 17
    epochs_stage1: int = 4
    epochs_stage2: int = 4
    batch_size: int = 32
    heads_learning_rate: float = 1e-3
    encoder_learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    patience: int = 2
    max_tokens: int = 256
    unfreeze_layers: int = 2
    dropout: float = 0.1
    device: str = "auto"
    resume: bool = False
    encoder_dir: str | None = None


def load_config(path: str | Path = "configs/train/pretrained.yaml", **overrides: Any) -> PretrainedConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = (set(raw) | set(overrides)) - set(PretrainedConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown pretrained config keys: {', '.join(sorted(unknown))}")
    raw.update(overrides)
    return PretrainedConfig(**raw)


def train_pretrained(
    config: PretrainedConfig,
    train: list[DialogueRecord] | tuple[DialogueRecord, ...],
    validation: list[DialogueRecord] | tuple[DialogueRecord, ...],
    out_dir: str | Path,
) -> ModelManifest:
    if not train or not validation:
        raise ValueError("training and validation records must both be non-empty")
    if config.device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    device_name = (
        "cuda"
        if config.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if config.device == "auto"
        else config.device
    )
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    device = torch.device(device_name)
    _seed(config.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    encoder, tokenizer = load_local_encoder(config.encoder_dir)
    hidden_size = int(cast(Any, encoder).config.hidden_size)
    model = PretrainedNet(encoder, hidden_size, config.dropout).to(device)
    training, valid = examples(train), examples(validation)
    predictor = PretrainedPredictor(
        model, tokenizer, str(device), f"pretrained-{config.profile}-main-s{config.seed}", config.max_tokens
    )
    encoded_train: list[tuple[dict[str, Any], TrainingExample]] = [
        (predictor._encode(item.turn, item.candidates), item) for item in training
    ]
    encoded_valid: list[tuple[dict[str, Any], TrainingExample]] = [
        (predictor._encode(item.turn, item.candidates), item) for item in valid
    ]
    truncated = sum(bool(item[0]["truncated"]) for item in encoded_train)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out / "checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint = checkpoint_dir / "resume.pt"
    config_hash = _hash({k: v for k, v in config.__dict__.items() if k != "resume"})
    data_hash = hashlib.sha256((_record_hash(train) + _record_hash(validation)).encode()).hexdigest()
    curves: list[dict[str, Any]] = []
    best_all = -1.0
    best_stage: dict[int, float] = {1: -1.0, 2: -1.0}
    best_all_state: dict[str, Tensor] | None = None
    best_stage1_state: dict[str, Tensor] | None = None
    stage_start, epoch_start = 1, 0
    resume_stale = 0
    resume_state: dict[str, Any] | None = None
    if config.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("config_hash") != config_hash or state.get("data_hash") != data_hash:
            raise ValueError("resume refused: training config or data differ from checkpoint")
        model.load_state_dict(state["model"])
        curves = state["curves"]
        best_stage = {int(k): float(v) for k, v in state["best_stage"].items()}
        best_all = float(state["best_all"])
        best_all_state = state["best_all_state"]
        best_stage1_state = state["best_stage1_state"]
        stage_start, epoch_start = int(state["stage"]), int(state["epoch"]) + 1
        resume_stale = int(state["stale"])
        _restore_rng(state)
        resume_state = state
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for stage in (1, 2):
        if stage < stage_start:
            continue
        if stage == 2:
            if best_stage1_state is None:
                break
            if resume_state is None or stage != stage_start:
                model.load_state_dict(best_stage1_state)
            _set_stage_trainable(model, config.unfreeze_layers)
        else:
            for parameter in model.encoder.parameters():
                parameter.requires_grad_(False)
            model.encoder.eval()
        model.encoder.eval() if stage == 1 else None
        groups: list[dict[str, Any]] = [
            {
                "params": [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad],
                "lr": config.heads_learning_rate,
            }
        ]
        if stage == 2:
            groups.append(
                {
                    "params": [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad],
                    "lr": config.encoder_learning_rate,
                }
            )
        optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
        epochs = config.epochs_stage1 if stage == 1 else config.epochs_stage2
        total_steps = max(1, epochs * ((len(training) + config.batch_size - 1) // config.batch_size))
        warmup_steps = int(total_steps * config.warmup_fraction)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(total_steps, warmup_steps))
        if resume_state is not None and stage == stage_start:
            optimizer.load_state_dict(resume_state["optimizer"])
            scheduler.load_state_dict(resume_state["scheduler"])
            scaler.load_state_dict(resume_state["scaler"])
        stale = resume_stale if resume_state is not None and stage == stage_start else 0
        start_epoch = epoch_start if stage == stage_start else 0
        for epoch in range(start_epoch, epochs):
            epoch_started = time.perf_counter()
            model.train()
            model.encoder.eval()
            if stage == 2:
                encoder_stack = cast(Any, model.encoder).encoder.layer
                for layer in list(encoder_stack)[-config.unfreeze_layers :]:
                    layer.train()
            order = sorted(range(len(training)), key=lambda i: len(encoded_train[i][0]["ids"]))
            buckets = [order[i : i + config.batch_size * 8] for i in range(0, len(order), config.batch_size * 8)]
            rng = random.Random(config.seed + stage * 1000 + epoch)
            rng.shuffle(buckets)
            batches = [
                bucket[i : i + config.batch_size]
                for bucket in buckets
                for i in range(0, len(bucket), config.batch_size)
            ]
            rng.shuffle(batches)
            totals: dict[str, float] = {}
            seen = 0
            optimizer.zero_grad(set_to_none=True)
            for indices in batches:
                batch = [training[i] for i in indices]
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    output = predictor._forward([encoded_train[i][0] for i in indices])
                    losses = _losses(output, batch, device)
                    loss = torch.stack(list(losses.values())).sum()
                torch.autograd.backward(cast(Any, scaler).scale(loss))
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                seen += len(batch)
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + float(value.detach()) * len(batch)
            metric = _exact_validation(model, encoded_valid, predictor, valid)
            point = {
                "epoch": epoch + 1,
                "stage": stage,
                "step": len(curves) + 1,
                "train_loss": sum(totals.values()) / max(1, seen),
                "head_losses": {k: v / max(1, seen) for k, v in totals.items()},
                "validation_metric": metric,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "truncated_contexts": sum(bool(encoded_train[i][0]["truncated"]) for i in range(len(training))),
                "seconds": time.perf_counter() - epoch_started,
                "examples_per_second": seen / max(1e-9, time.perf_counter() - epoch_started),
            }
            curves.append(point)
            improved = metric > best_stage[stage]
            if improved:
                best_stage[stage] = metric
                stale = 0
                stage_state = _cpu_state(model)
                if stage == 1:
                    best_stage1_state = stage_state
                if metric > best_all:
                    best_all, best_all_state = metric, stage_state
            else:
                stale += 1
            _atomic(
                checkpoint,
                {
                    "stage": stage,
                    "epoch": epoch,
                    "stale": stale,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "config_hash": config_hash,
                    "data_hash": data_hash,
                    "curves": curves,
                    "best_stage": best_stage,
                    "best_all": best_all,
                    "best_all_state": best_all_state,
                    "best_stage1_state": best_stage1_state,
                    **_rng_state(),
                },
            )
            if stale >= config.patience:
                break
        epoch_start = 0
    if best_all_state is None:
        raise RuntimeError("training did not produce a validation checkpoint")
    model.load_state_dict(best_all_state)
    predictor.save(out)
    (out / "curves.json").write_text(
        json.dumps(
            {"epochs": curves, "device": str(device), "train_seconds": time.perf_counter() - started},
            sort_keys=True,
            indent=2,
        ),
        encoding="utf-8",
    )
    files = {
        name: _file_hash(out / name)
        for name in (
            "weights.safetensors",
            "input_settings.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        )
        if (out / name).is_file()
    }
    fine_tuned = best_stage[2] > best_stage[1]
    head_parameters = sum(
        parameter.numel() for name, parameter in model.named_parameters() if not name.startswith("encoder.")
    )
    encoder_layers = cast(Any, model.encoder).encoder.layer
    unfrozen_encoder_parameters = sum(
        parameter.numel()
        for layer in list(encoder_layers)[-config.unfreeze_layers :]
        for parameter in layer.parameters()
    )
    trainable_parameters = head_parameters + (unfrozen_encoder_parameters if fine_tuned else 0)
    manifest = ModelManifest(
        model_id=predictor.model_id,
        kind="pretrained",
        profile=config.profile,
        variant="main",
        seed=config.seed,
        architecture={
            "encoder": ENCODER_REPOSITORY,
            "revision": ENCODER_REVISION,
            "hidden_size": model.hidden_size,
            "max_tokens": config.max_tokens,
            "unfreeze_layers": config.unfreeze_layers,
            "trainable_parameters": trainable_parameters,
        },
        parameters=sum(p.numel() for p in model.parameters()),
        size_bytes=sum((out / name).stat().st_size for name in files),
        files=files,
        dataset_fingerprint=hashlib.sha256(data_hash.encode()).hexdigest(),
        split_fingerprints={"train": _record_hash(train), "validation": _record_hash(validation)},
        train_examples=len(training),
        selection_metric="whole_change_set_exact_match",
        best_validation=best_all,
        label_maps={
            "intent": tuple(x.value for x in Intent),
            "decision": tuple(x.value for x in Decision),
            "operation": tuple(x.value for x in SlotOp),
            "role": tuple(x.value for x in Role),
        },
        environment=EnvironmentInfo(
            python=__import__("platform").python_version(),
            platform=__import__("platform").platform(),
            torch=torch.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            code_version=_code_version(),
        ),
        train_seconds=time.perf_counter() - started,
        peak_memory_bytes=_peak_memory_bytes(device),
        truncated_contexts=truncated,
        notes=(
            f"fine_tuned={str(fine_tuned).lower()}",
            f"stage1_best_validation={best_stage[1]}",
            f"stage2_best_validation={best_stage[2]}",
            f"repository={ENCODER_REPOSITORY}",
            f"revision={ENCODER_REVISION}",
            f"licence={ENCODER_LICENSE}",
            f"base_sha256={ENCODER_SHA256}",
        ),
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2), encoding="utf-8"
    )
    return manifest


def _set_stage_trainable(model: PretrainedNet, unfreeze_layers: int) -> None:
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    layers = cast(Any, model.encoder).encoder.layer
    for layer in list(layers)[-unfreeze_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    model.encoder.eval()
    for layer in list(layers)[-unfreeze_layers:]:
        layer.train()


def _exact_validation(
    model: PretrainedNet,
    items: list[tuple[dict[str, Any], TrainingExample]],
    predictor: PretrainedPredictor,
    examples_: list[TrainingExample],
) -> float:
    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(items), 32):
            subset = items[start : start + 32]
            output = predictor._forward([item[0] for item in subset])
            for index, (_, item) in enumerate(subset):
                heads = predictor._heads(output, index, item.candidates)
                prediction = decode(item.turn, item.candidates, heads)
                correct += turn_exact(item.gold, prediction, item.turn)
    return correct / max(1, len(examples_))


def _lr_lambda(total: int, warmup: int) -> Any:
    def factor(step: int) -> float:
        if warmup and step < warmup:
            return max(1e-8, step / warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return factor


def _cpu_state(model: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _atomic(path: Path, state: dict[str, Any]) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(state, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _rng_state() -> dict[str, Any]:
    return {
        "python_rng": _python_rng_state(),
        "numpy_rng": _numpy_rng_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: dict[str, Any]) -> None:
    py = state["python_rng"]
    random.setstate((int(py[0]), tuple(py[1]), py[2]))
    np.random.set_state(_numpy_rng_restore(state["numpy_rng"]))
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
