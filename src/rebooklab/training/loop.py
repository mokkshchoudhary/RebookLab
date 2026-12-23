"""Deterministic compact-model training, atomic resume checkpoints and manifest output."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    Basis,
    CandidateKind,
    Comparison,
    Decision,
    Intent,
    Modality,
    Role,
    Slot,
    SlotOp,
)
from rebooklab.contracts.experiment import EnvironmentInfo, ModelManifest
from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.evaluation.scoring import turn_exact
from rebooklab.models.encoding import SPECIAL_WORDS, EncodedTurn, Vocabulary
from rebooklab.models.network import CompactDialogueNet, NetworkConfig, collate, parameter_count
from rebooklab.models.neural import NeuralPredictor
from rebooklab.training.examples import TrainingExample, examples


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 17
    epochs: int = 12
    batch_size: int = 16
    accumulation: int = 1
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    patience: int = 3
    max_tokens: int = 256
    hidden: int = 128
    word_dim: int = 96
    dropout: float = 0.2
    word_dropout: float = 0.1  # share of training words shown as unknown, so that spelling has to carry meaning too
    num_workers: int = 0
    profile: str = "smoke"
    variant: str = "main"
    resume: bool = False
    device: str = "auto"


def load_config(path: str | Path, **overrides: Any) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    allowed = set(TrainConfig.__dataclass_fields__)
    unknown = (set(raw) | set(overrides)) - allowed
    if unknown:
        raise ValueError(f"unknown training config keys: {', '.join(sorted(unknown))}")
    raw.update(overrides)
    return TrainConfig(**raw)


def train(
    config: TrainConfig,
    train_records: list[DialogueRecord] | tuple[DialogueRecord, ...],
    validation_records: list[DialogueRecord] | tuple[DialogueRecord, ...],
    out_dir: str | Path,
) -> ModelManifest:
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        return _train_impl(config, train_records, validation_records, out_dir)
    finally:
        if (
            torch.are_deterministic_algorithms_enabled() != deterministic
            or torch.is_deterministic_algorithms_warn_only_enabled() != warn_only
        ):
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _train_impl(
    config: TrainConfig,
    train_records: list[DialogueRecord] | tuple[DialogueRecord, ...],
    validation_records: list[DialogueRecord] | tuple[DialogueRecord, ...],
    out_dir: str | Path,
) -> ModelManifest:
    started = time.perf_counter()
    _seed(config.seed)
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
    if device.type == "cuda":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.cuda.reset_peak_memory_stats(device)
    training, validation = examples(train_records), examples(validation_records)
    if not training or not validation:
        raise ValueError("training and validation records must both be non-empty")
    vocabulary_turns = (
        item.turn.model_copy(update={"history": ()}) if config.variant == "no_history" else item.turn
        for item in training
    )
    vocab = Vocabulary.fit(vocabulary_turns)
    net_config = NetworkConfig(
        len(vocab.words) + SPECIAL_WORDS,
        len(vocab.chars) + 1,
        len(Intent),
        len(Decision),
        len(SlotOp),
        len(Modality),
        len(Role),
        len(Comparison),
        len(Basis) + 1,
        word_dim=config.word_dim,
        hidden=config.hidden,
        dropout=config.dropout,
        max_chars=vocab.max_chars,
    )
    encoded_training = [
        (vocab.encode(item.turn, _candidates(item), config.max_tokens, config.variant == "no_history"), item)
        for item in training
    ]
    encoded_validation = [
        (vocab.encode(item.turn, _candidates(item), config.max_tokens, config.variant == "no_history"), item)
        for item in validation
    ]
    model = CompactDialogueNet(net_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = (len(training) + config.batch_size - 1) // config.batch_size
    total_steps = max(1, config.epochs * steps_per_epoch // max(1, config.accumulation))
    warmup_steps = int(total_steps * config.warmup_fraction)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(total_steps, warmup_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out / "checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint = checkpoint_dir / "resume.pt"
    data_hash = hashlib.sha256((_record_hash(train_records) + _record_hash(validation_records)).encode()).hexdigest()
    config_hash = hashlib.sha256(
        json.dumps({k: v for k, v in config.__dict__.items() if k != "resume"}, sort_keys=True).encode()
    ).hexdigest()
    start_epoch, best_metric, best_epoch, stale, curve = 0, -1.0, 0, 0, []
    best_model_state: dict[str, Tensor] | None = None
    if config.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("config_hash") != config_hash or state.get("data_hash") != data_hash:
            raise ValueError("resume refused: training config or data differ from checkpoint")
        best_model_state = state.get("best_model")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_metric, best_epoch, stale, curve = (
            state["epoch"] + 1,
            state["best_metric"],
            state["best_epoch"],
            state["stale"],
            state["curve"],
        )
        python_rng = state["python_rng"]
        random.setstate((int(python_rng[0]), tuple(python_rng[1]), python_rng[2]))
        np.random.set_state(_numpy_rng_restore(state["numpy_rng"]))
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    amp = device.type == "cuda"
    for epoch in range(start_epoch, config.epochs):
        epoch_started = time.perf_counter()
        model.train()
        order = sorted(range(len(training)), key=lambda i: len(training[i].turn.utterance))
        # Length buckets retain deterministic shuffling while reducing padding.
        buckets = [order[i : i + config.batch_size * 8] for i in range(0, len(order), config.batch_size * 8)]
        rng = random.Random(config.seed + epoch)
        rng.shuffle(buckets)
        batches: list[list[int]] = []
        for bucket in buckets:
            for i in range(0, len(bucket), config.batch_size):
                batches.append(bucket[i : i + config.batch_size])
        rng.shuffle(batches)
        total_loss, seen = 0.0, 0
        head_totals: dict[str, float] = {}
        optimizer.zero_grad(set_to_none=True)
        for batch_i, indices in enumerate(batches):
            batch_examples = [training[i] for i in indices]
            batch_encoded = [encoded_training[i][0] for i in indices]
            words, *others = collate(batch_encoded, device, vocab.max_chars)
            hidden_words = (words >= SPECIAL_WORDS) & (torch.rand(words.shape, device=device) < config.word_dropout)
            inputs = (words.masked_fill(hidden_words, 0), *others)
            with torch.autocast(device_type=device.type, enabled=amp):
                output = model(*inputs)
                losses = _losses(output, batch_examples, device)
                loss = torch.stack(tuple(losses.values())).sum()
            scaler.scale(loss / config.accumulation).backward()
            if (batch_i + 1) % config.accumulation == 0 or batch_i + 1 == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach().cpu()) * len(indices)
            seen += len(indices)
            for name, value in losses.items():
                head_totals[name] = head_totals.get(name, 0.0) + float(value.detach().cpu()) * len(indices)
        metric = _exact_validation(model, encoded_validation, device)
        curve.append(
            {
                "epoch": epoch + 1,
                "train_loss": total_loss / seen,
                "head_losses": {k: v / seen for k, v in head_totals.items()},
                "validation_metric": metric,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "truncated_contexts": sum(encoded_training[index][0].truncated for index in range(len(training))),
                "seconds": time.perf_counter() - epoch_started,
                "examples_per_second": seen / max(1e-9, time.perf_counter() - epoch_started),
            }
        )
        improved = metric > best_metric
        if improved:
            best_metric, best_epoch, stale = metric, epoch, 0
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        _atomic_checkpoint(
            checkpoint,
            {
                "epoch": epoch,
                "best_metric": best_metric,
                "best_epoch": best_epoch,
                "stale": stale,
                "curve": curve,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "python_rng": _python_rng_state(),
                "numpy_rng": _numpy_rng_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if amp else None,
                "config_hash": config_hash,
                "data_hash": data_hash,
                "best_model": best_model_state,
            },
        )
        if stale >= config.patience:
            break
    elapsed = time.perf_counter() - started
    best_state = torch.load(checkpoint, map_location="cpu", weights_only=True)["best_model"]
    model.load_state_dict(best_state)
    model_id = f"neural-{config.profile}-{config.variant}-s{config.seed}"
    predictor = NeuralPredictor(
        model, vocab, "cpu", model_id=model_id, max_tokens=config.max_tokens, no_history=config.variant == "no_history"
    )
    predictor.save(out)
    _save_json(out / "curves.json", {"epochs": curve, "device": str(device), "train_seconds": elapsed})
    manifest = _manifest(
        config,
        model,
        out,
        train_records,
        validation_records,
        device,
        elapsed,
        best_metric,
        best_epoch,
        sum(item.truncated for item, _ in encoded_training),
        _peak_memory_bytes(device),
    )
    _save_json(out / "manifest.json", manifest.model_dump(mode="json"))
    return manifest


def _candidates(example: TrainingExample) -> tuple[Any, ...]:
    return example.candidates


def _losses(output: dict[str, Tensor], batch: list[TrainingExample], device: torch.device) -> dict[str, Tensor]:
    targets: dict[str, list[int]] = {"intent": [], "decision": []}
    ops: list[list[int]] = []
    role_targets: list[list[int]] = []
    comparison_targets: list[list[int]] = []
    basis_targets: list[list[int]] = []
    role_mask: list[list[bool]] = []
    comparison_mask: list[list[bool]] = []
    basis_mask: list[list[bool]] = []

    def enum_index(enum: Any, value: Any) -> int:
        return list(enum).index(value)

    for item in batch:
        targets["intent"].append(enum_index(Intent, item.gold.intent))
        targets["decision"].append(enum_index(Decision, item.gold.decision))
        change_by_slot = {change.slot: change for change in item.gold.changes}
        ops.append(
            [enum_index(SlotOp, change_by_slot[s].operation if s in change_by_slot else SlotOp.KEEP) for s in Slot]
        )
        rrow, crow, brow, rm, cm, bm = [], [], [], [], [], []
        cands = item.candidates
        for i, candidate in enumerate(cands):
            role = Role(item.roles[i]) if i < len(item.roles) else Role.NONE
            rrow.append(enum_index(Role, role))
            rm.append(role in ROLES_BY_KIND[candidate.kind])
            comparison = item.comparisons[i] if i < len(item.comparisons) else None
            basis = item.bases[i] if i < len(item.bases) else None
            crow.append(enum_index(Comparison, Comparison(comparison) if comparison else Comparison.INCLUSIVE))
            brow.append(enum_index(Basis, Basis(basis)) if basis else len(Basis))
            cm.append(candidate.kind is CandidateKind.TIME and role in {Role.EARLIEST_DEPARTURE, Role.ARRIVAL_DEADLINE})
            bm.append(candidate.kind is CandidateKind.AMOUNT and role is Role.MAX_EXTRA_MINOR)
        role_targets.append(rrow)
        comparison_targets.append(crow)
        basis_targets.append(brow)
        role_mask.append(rm)
        comparison_mask.append(cm)
        basis_mask.append(bm)
    losses = {
        name: torch.nn.functional.cross_entropy(output[name], torch.tensor(values, device=device))
        for name, values in targets.items()
    }
    losses["operations"] = torch.nn.functional.cross_entropy(
        output["operations"].reshape(-1, len(SlotOp)), torch.tensor(ops, device=device).reshape(-1)
    )
    losses["modality"] = _masked_ce(
        output["modality"],
        _modalities(batch),
        [any(c.slot is Slot.NONSTOP and c.operation.value == "set" for c in item.gold.changes) for item in batch],
    )
    for name, target_rows, masks in (
        ("role", role_targets, role_mask),
        ("comparison", comparison_targets, comparison_mask),
        ("basis", basis_targets, basis_mask),
    ):
        max_cands = output[name].shape[1]
        target = torch.zeros((len(batch), max_cands), dtype=torch.long, device=device)
        mask = torch.zeros((len(batch), max_cands), dtype=torch.bool, device=device)
        for row, values in enumerate(target_rows):
            if values:
                target[row, : len(values)] = torch.tensor(values, device=device)
                mask[row, : len(values)] = torch.tensor(masks[row], device=device)
        losses[name] = _masked_ce(
            output[name].reshape(-1, output[name].shape[-1]), target.reshape(-1), mask.reshape(-1)
        )
    return losses


def _masked_ce(logits: Tensor, targets: list[int] | Tensor, mask: list[bool] | Tensor) -> Tensor:
    target = torch.tensor(targets, device=logits.device) if isinstance(targets, list) else targets
    active = torch.tensor(mask, device=logits.device, dtype=torch.bool) if isinstance(mask, list) else mask.bool()
    return torch.nn.functional.cross_entropy(logits[active], target[active]) if active.any() else logits.sum() * 0


def _modalities(batch: list[TrainingExample]) -> list[int]:
    return [
        next(
            (
                list(Modality).index(change.modality or Modality.SOFT)
                for change in item.gold.changes
                if change.slot is Slot.NONSTOP and change.operation.value == "set"
            ),
            0,
        )
        for item in batch
    ]


def _exact_validation(
    model: CompactDialogueNet,
    items: list[tuple[EncodedTurn, TrainingExample]],
    device: torch.device,
) -> float:
    from rebooklab.dialogue.decoder import decode

    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            output = model(*collate([encoded for encoded, _ in batch], device))
            for index, (_, item) in enumerate(batch):
                heads = NeuralPredictor._heads(output, index, item.candidates)
                prediction = decode(item.turn, item.candidates, heads)
                correct += turn_exact(item.gold, prediction, item.turn)
    return correct / len(items)


def _lr_lambda(total: int, warmup: int) -> Any:
    def factor(step: int) -> float:
        if warmup and step < warmup:
            return max(1e-8, step / warmup)
        return max(0.0, (total - step) / max(1, total - warmup))

    return factor


def _seed(seed: int) -> None:
    if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _python_rng_state() -> list[Any]:
    version, state, gaussian = random.getstate()
    return [version, list(state), gaussian]


def _numpy_rng_state() -> list[Any]:
    name, keys, position, has_gauss, cached = np.random.get_state()
    return [name, keys.tolist(), position, has_gauss, cached]


def _numpy_rng_restore(state: list[Any]) -> tuple[Any, ...]:
    return (state[0], np.asarray(state[1], dtype=np.uint32), int(state[2]), int(state[3]), float(state[4]))


def _atomic_checkpoint(path: Path, state: dict[str, Any]) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(state, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _save_model(path: Path, model: CompactDialogueNet) -> None:
    from safetensors.torch import save_file

    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".safetensors")
    os.close(fd)
    try:
        save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2), encoding="utf-8")


def _manifest(
    config: TrainConfig,
    model: CompactDialogueNet,
    out: Path,
    train_records: Any,
    validation_records: Any,
    device: torch.device,
    elapsed: float,
    metric: float,
    best_epoch: int,
    truncation: int,
    peak_memory: int | None,
) -> ModelManifest:
    files = {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest()
        for name in ("weights.safetensors", "vocabulary.json", "architecture.json")
    }
    split_hashes = {"train": _record_hash(train_records), "validation": _record_hash(validation_records)}
    size = sum((out / name).stat().st_size for name in files)
    return ModelManifest(
        model_id=f"neural-{config.profile}-{config.variant}-s{config.seed}",
        kind="neural",
        profile=config.profile,
        variant=config.variant,
        seed=config.seed,
        architecture=model.config.to_dict(),
        parameters=parameter_count(model),
        size_bytes=size,
        files=files,
        dataset_fingerprint=hashlib.sha256("".join(split_hashes.values()).encode()).hexdigest(),
        split_fingerprints=split_hashes,
        train_examples=sum(len(r.turns) for r in train_records),
        selection_metric="whole_change_set_exact_match",
        best_validation=metric,
        thresholds={},
        label_maps={
            "intent": tuple(x.value for x in Intent),
            "decision": tuple(x.value for x in Decision),
            "operation": tuple(x.value for x in SlotOp),
            "role": tuple(x.value for x in Role),
        },
        environment=EnvironmentInfo(
            python=platform.python_version(),
            platform=platform.platform(),
            torch=torch.__version__,
            device=str(device),
            gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            code_version=_code_version(),
        ),
        train_seconds=elapsed,
        peak_memory_bytes=peak_memory,
        truncated_contexts=truncation,
        notes=(
            f"best_epoch={best_epoch + 1}",
            "portable PyTorch model",
            *(
                ("CUDA deterministic algorithms used warn_only; some CUDA operations may be nondeterministic",)
                if device.type == "cuda"
                else ()
            ),
        ),
    )


def _peak_memory_bytes(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    try:
        import resource

        resource_module: Any = resource
        peak = int(resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss)
        return peak * (1024 if platform.system() != "Darwin" else 1)
    except ImportError:
        if platform.system() == "Windows":
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
            return int(counters.PeakWorkingSetSize) if ok else None
    return None


def _record_hash(records: Any) -> str:
    def serialise(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        if hasattr(value, "__dict__"):
            return vars(value)
        if hasattr(value, "value"):
            return value.value
        raise TypeError(f"cannot fingerprint data value {type(value).__name__}")

    payload = json.dumps(list(records), default=serialise, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _code_version() -> str:
    root = Path(__file__).resolve().parents[2]
    folders = ("models", "training")
    source_root = root / "rebooklab" if (root / "rebooklab").exists() else root / "src" / "rebooklab"
    paths = [path for folder in folders for path in (source_root / folder).rglob("*.py")]
    paths.extend(source_root / "baselines" / name for name in ("linear.py", "features.py"))
    paths.extend(source_root / "dialogue" / name for name in ("candidates.py", "decoder.py"))
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.as_posix()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()
