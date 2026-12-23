"""Offline, self-contained fine-tuned encoder predictor."""

from __future__ import annotations

import hashlib
import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, cast

# Set before transformers is imported. Loading is also explicitly local-only.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"  # otherwise transformers fetches compiled GPU code from the hub

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    Basis,
    CandidateHeads,
    CandidateKind,
    Comparison,
    Decision,
    HeadOutputs,
    Intent,
    Modality,
    Prediction,
    Role,
    Slot,
    SlotOp,
    TurnInput,
)
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import decode, raw_confidence
from rebooklab.models.calibration import ConfidenceCalibrator

ENCODER_REPOSITORY = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_LICENSE = "Apache-2.0"
ENCODER_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
DEFAULT_ENCODER_DIR = Path(__file__).resolve().parents[3] / ".cache" / "encoders" / "all-MiniLM-L6-v2"


class EncoderUnavailable(RuntimeError):
    """The pinned local base encoder is absent or does not match the expected artifact."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def encoder_directory() -> Path:
    return Path(os.environ.get("REBOOKLAB_ENCODER_DIR", str(DEFAULT_ENCODER_DIR)))


def verify_encoder(path: str | Path | None = None) -> Path:
    directory = Path(path) if path is not None else encoder_directory()
    weights = directory / "model.safetensors"
    if not directory.is_dir() or not weights.is_file():
        raise EncoderUnavailable(f"pinned encoder directory is missing: {directory}")
    if _sha256(weights) != ENCODER_SHA256:
        raise EncoderUnavailable("pinned encoder model.safetensors sha256 mismatch")
    for name in ("config.json", "tokenizer.json"):
        if not (directory / name).is_file():
            raise EncoderUnavailable(f"pinned encoder file is missing: {name}")
    return directory


def _context(turn: TurnInput) -> tuple[str, bool]:
    question = f"Question: {turn.last_question.value if turn.last_question else 'none'}."
    if turn.active_quote is None:
        quote = "Quote: none."
    else:
        q = turn.active_quote
        quote = f"Quote: {q.label} {q.total_extra_minor}p/{q.party_size} {q.departs}-{q.arrives} {q.stops}st."
    slots = (
        "; ".join(
            f"{slot.value}={value.value}"
            for slot, value in sorted(turn.state.slots.items(), key=lambda item: item[0].value)
        )
        or "none"
    )
    return f"{question} {quote} Slots: {slots}.", False


def _render_context(history: list[tuple[str, str]], fixed: str) -> str:
    rows = [f"{speaker}: {text}" for speaker, text in history]
    return "\n".join([*rows, fixed])


class PretrainedNet(nn.Module):
    """BERT encoder with the same named heads and tensor shapes as CompactDialogueNet."""

    def __init__(self, encoder: nn.Module, hidden_size: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = encoder
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.context_attention = nn.Linear(hidden_size, 1)
        self.utterance_attention = nn.Linear(hidden_size, 1)
        self.intent = nn.Linear(hidden_size * 2, len(Intent))
        self.decision = nn.Linear(hidden_size * 2, len(Decision))
        self.operations = nn.Linear(hidden_size * 2, len(Slot) * len(SlotOp))
        self.modality = nn.Linear(hidden_size * 2, len(Modality))
        self.kind = nn.Embedding(len(CandidateKind), 16)
        self.candidate_attention = nn.Linear(hidden_size, 1)
        candidate_dim = hidden_size * 6 + 16
        self.role = nn.Linear(candidate_dim, len(Role))
        self.comparison = nn.Linear(candidate_dim, len(Comparison))
        self.basis = nn.Linear(candidate_dim, len(Basis) + 1)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        token_type_ids: Tensor,
        context_mask: Tensor,
        utterance_mask: Tensor,
        candidate_spans: Tensor,
        candidate_kinds: Tensor,
        candidate_mask: Tensor,
    ) -> dict[str, Tensor]:
        states = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).last_hidden_state
        context = _pool(states, context_mask, self.context_attention)
        utterance = _pool(states, utterance_mask, self.utterance_attention)
        dialogue = self.dropout(torch.cat((context, utterance), dim=-1))
        batch, steps, _ = states.shape
        result = {
            "intent": self.intent(dialogue),
            "decision": self.decision(dialogue),
            "operations": self.operations(dialogue).reshape(batch, len(Slot), len(SlotOp)),
            "modality": self.modality(dialogue),
            "dialogue": dialogue,
        }
        count = candidate_spans.shape[1]
        if count == 0:
            result.update(
                {
                    "role": states.new_zeros((batch, 0, len(Role))),
                    "comparison": states.new_zeros((batch, 0, len(Comparison))),
                    "basis": states.new_zeros((batch, 0, len(Basis) + 1)),
                }
            )
            return result
        start = candidate_spans[..., 0].clamp(0, steps - 1)
        end = candidate_spans[..., 1].clamp(1, steps)
        batch_index = torch.arange(batch, device=states.device)[:, None]
        first = states[batch_index, start]
        last = states[batch_index, (end - 1).clamp(min=0)]
        positions = torch.arange(steps, device=states.device)[None, None, :]
        window = (
            (positions >= (start - 6).clamp(min=0).unsqueeze(-1))
            & (positions < (end + 6).clamp(max=steps).unsqueeze(-1))
            & attention_mask[:, None, :].bool()
        )
        scores = self.candidate_attention(states).squeeze(-1)[:, None, :].expand(-1, count, -1)
        local_weights = scores.masked_fill(~window, -1e4).softmax(-1) * window.to(states.dtype)
        local_weights = local_weights / local_weights.sum(-1, keepdim=True).clamp(min=1e-8)
        local = torch.bmm(local_weights, states)
        mean_mask = (positions >= start.unsqueeze(-1)) & (positions < end.unsqueeze(-1))
        mean_mask = mean_mask & attention_mask[:, None, :].bool()
        mean = torch.bmm(mean_mask.to(states.dtype), states) / mean_mask.sum(-1, keepdim=True).clamp(min=1)
        pooled = dialogue[:, None, :].expand(-1, count, -1)
        features = torch.cat(
            (first, last, mean, self.kind(candidate_kinds.clamp(0, len(CandidateKind) - 1)), local, pooled), dim=-1
        )
        mask = candidate_mask.unsqueeze(-1).to(features.dtype)
        result.update(
            {
                "role": self.role(features) * mask,
                "comparison": self.comparison(features) * mask,
                "basis": self.basis(features) * mask,
            }
        )
        return result


def _pool(states: Tensor, mask: Tensor, scorer: nn.Linear) -> Tensor:
    weights = scorer(states).squeeze(-1).masked_fill(~mask, -1e4).softmax(dim=1)
    weights = weights * mask.to(states.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return torch.sum(states * weights.unsqueeze(-1), dim=1)


class PretrainedPredictor:
    def __init__(
        self,
        model: PretrainedNet,
        tokenizer: Any,
        device: str = "cpu",
        model_id: str = "pretrained",
        max_tokens: int = 256,
        calibrator: ConfidenceCalibrator | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self._model_id = model_id
        self.max_tokens = max_tokens
        self.calibrator = calibrator

    @property
    def model_id(self) -> str:
        return self._model_id

    def predict(self, turn: TurnInput) -> Prediction:
        return self.predict_batch((turn,))[0]

    @torch.inference_mode()
    def predict_batch(self, turns: tuple[TurnInput, ...] | list[TurnInput]) -> list[Prediction]:
        if not turns:
            return []
        candidates = [generate_candidates(turn) for turn in turns]
        packed = [self._encode(turn, cand) for turn, cand in zip(turns, candidates, strict=True)]
        output = self._forward(packed)
        result = []
        for index, turn in enumerate(turns):
            heads = self._heads(output, index, candidates[index])
            prediction = Prediction(
                changeset=decode(turn, candidates[index], heads),
                candidates=candidates[index],
                heads=heads,
                confidence=raw_confidence(heads),
                truncated=packed[index]["truncated"],
            )
            if self.calibrator is not None:
                prediction = prediction.model_copy(
                    update={"confidence": self.calibrator.predict(prediction), "calibrated": True}
                )
            result.append(prediction)
        return result

    def _encode(self, turn: TurnInput, candidates: tuple[Any, ...]) -> dict[str, Any]:
        utterance = turn.utterance
        fixed = _context(turn)[0]
        kept = [(item.speaker.value, item.text) for item in turn.history]
        truncated = False
        while True:
            context = _render_context(kept, fixed)
            encoded = self.tokenizer(
                context,
                utterance,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_offsets_mapping=True,
            )
            if len(encoded["input_ids"]) <= self.max_tokens:
                break
            if kept:
                kept.pop(0)
                truncated = True
            else:
                raise ValueError(f"utterance pair exceeds max_tokens={self.max_tokens}; utterance was not truncated")
        sequence_ids = encoded.sequence_ids()
        spans: list[tuple[int, int]] = []
        for candidate in candidates:
            indexes = [
                i
                for i, (sequence, offsets) in enumerate(zip(sequence_ids, encoded["offset_mapping"], strict=True))
                if sequence == 1
                and offsets[0] >= candidate.evidence.start
                and offsets[1] <= candidate.evidence.end
                and offsets[1] > offsets[0]
            ]
            spans.append((min(indexes), max(indexes) + 1) if indexes else (-1, -1))
        return {
            "ids": encoded["input_ids"],
            "types": encoded.get("token_type_ids", [0] * len(encoded["input_ids"])),
            "sequence": sequence_ids,
            "spans": spans,
            "kinds": [list(CandidateKind).index(c.kind) for c in candidates],
            "truncated": truncated,
        }

    def _forward(self, items: list[dict[str, Any]]) -> dict[str, Tensor]:
        batch, steps = len(items), max(len(item["ids"]) for item in items)
        count = max((len(item["spans"]) for item in items), default=0)
        ids = torch.zeros((batch, steps), dtype=torch.long, device=self.device)
        types = torch.zeros_like(ids)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        context = torch.zeros_like(mask)
        utterance = torch.zeros_like(mask)
        spans = torch.full((batch, count, 2), -1, dtype=torch.long, device=self.device)
        kinds = torch.zeros((batch, count), dtype=torch.long, device=self.device)
        candidate_mask = torch.zeros((batch, count), dtype=torch.bool, device=self.device)
        for row, item in enumerate(items):
            length = len(item["ids"])
            ids[row, :length] = torch.tensor(item["ids"], device=self.device)
            types[row, :length] = torch.tensor(item["types"], device=self.device)
            mask[row, :length] = True
            for index, sequence in enumerate(item["sequence"]):
                context[row, index] = sequence == 0
                utterance[row, index] = sequence == 1
            for column, span in enumerate(item["spans"]):
                spans[row, column] = torch.tensor(span, device=self.device)
                kinds[row, column] = item["kinds"][column]
                candidate_mask[row, column] = span[0] >= 0
        return cast(
            dict[str, Tensor],
            self.model(ids, mask, types, context, utterance, spans, kinds, candidate_mask),
        )

    @staticmethod
    def _heads(output: dict[str, Tensor], index: int, candidates: tuple[Any, ...]) -> HeadOutputs:
        def probs(key: str, enum: type[Enum]) -> dict[Enum, float]:
            values = output[key][index].softmax(-1).cpu().tolist()
            return {member: float(values[i]) for i, member in enumerate(enum)}

        ops = output["operations"][index].softmax(-1).cpu().tolist()
        slot_ops = {slot: {op: float(ops[i][j]) for j, op in enumerate(SlotOp)} for i, slot in enumerate(Slot)}
        cand_heads = []
        for j, candidate in enumerate(candidates):
            role_values = output["role"][index, j].softmax(-1).cpu().tolist()
            allowed = ROLES_BY_KIND[candidate.kind]
            normalizer = sum(role_values[i] for i, role in enumerate(Role) if role in allowed)
            role = {value: float(role_values[i] / normalizer) for i, value in enumerate(Role) if value in allowed}
            comparison = {
                c: float(v)
                for c, v in zip(Comparison, output["comparison"][index, j].softmax(-1).cpu().tolist(), strict=True)
            }
            basis_values = output["basis"][index, j].softmax(-1).cpu().tolist()
            basis = {b: float(basis_values[i]) for i, b in enumerate(Basis)}
            cand_heads.append(
                CandidateHeads(
                    role=role,
                    comparison=comparison if candidate.kind is CandidateKind.TIME else {},
                    basis=basis if candidate.kind is CandidateKind.AMOUNT else {},
                )
            )
        return HeadOutputs(
            intent=probs("intent", Intent),
            decision=probs("decision", Decision),
            slot_ops=slot_ops,
            nonstop_modality=probs("modality", Modality),
            candidates=tuple(cand_heads),
        )

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()},
            str(path / "weights.safetensors"),
        )
        cast(Any, self.model.encoder.config).save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        metadata = {
            "model_id": self.model_id,
            "hidden_size": self.model.hidden_size,
            "dropout": self.model.dropout.p,
            "max_tokens": self.max_tokens,
        }
        (path / "input_settings.json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        files = [
            "weights.safetensors",
            "input_settings.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ]
        checksums = {name: _sha256(path / name) for name in files if (path / name).is_file()}
        manifest: dict[str, Any] = {
            "model_id": self.model_id,
            "kind": "pretrained",
            "files": checksums,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "size_bytes": sum((path / n).stat().st_size for n in checksums),
            "notes": [],
        }
        (path / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> PretrainedPredictor:
        directory = Path(path)
        metadata = json.loads((directory / "input_settings.json").read_text(encoding="utf-8"))
        config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        auto_model: Any = AutoModel
        encoder = cast(nn.Module, auto_model.from_config(config, trust_remote_code=False))
        model = PretrainedNet(encoder, int(metadata["hidden_size"]), float(metadata["dropout"]))
        model.load_state_dict(load_file(str(directory / "weights.safetensors"), device="cpu"), strict=True)
        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        return cls(model, tokenizer, device, metadata["model_id"], int(metadata["max_tokens"]))


def load_local_encoder(path: str | Path | None = None) -> tuple[nn.Module, Any]:
    directory = verify_encoder(path)
    config = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(
        directory, config=config, local_files_only=True, trust_remote_code=False, use_safetensors=True
    )
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise EncoderUnavailable("the pinned tokenizer must provide fast offset mappings")
    return encoder, tokenizer


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
