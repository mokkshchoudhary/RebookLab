"""Safe, offline inference bundle for the compact dialogue network."""

from __future__ import annotations

import hashlib
import json
import platform
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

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
from rebooklab.models.encoding import EncodedTurn, Vocabulary
from rebooklab.models.network import CompactDialogueNet, NetworkConfig, collate, parameter_count

_ENUMS: dict[str, type] = {
    "intent": Intent,
    "decision": Decision,
    "op": SlotOp,
    "modality": Modality,
    "role": Role,
    "comparison": Comparison,
    "basis": Basis,
}


class NeuralPredictor:
    def __init__(
        self,
        model: CompactDialogueNet,
        vocabulary: Vocabulary,
        device: str = "cpu",
        calibrator: ConfidenceCalibrator | None = None,
        model_id: str = "neural",
        max_tokens: int = 256,
        no_history: bool = False,
    ) -> None:
        self.model, self.vocabulary, self.device = model.to(device).eval(), vocabulary, torch.device(device)
        self.calibrator, self._model_id = calibrator, model_id
        self.max_tokens, self.no_history = max_tokens, no_history

    @property
    def model_id(self) -> str:
        return self._model_id

    @classmethod
    def load(cls, directory: str | Path, device: str = "cpu") -> NeuralPredictor:
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        metadata = json.loads((path / "architecture.json").read_text(encoding="utf-8"))
        weights_path = path / "weights.safetensors"
        if _sha256(weights_path) != manifest["files"].get(weights_path.name):
            raise ValueError("model weights checksum mismatch")
        vocabulary_path = path / "vocabulary.json"
        if _sha256(vocabulary_path) != manifest["files"].get(vocabulary_path.name):
            raise ValueError("vocabulary checksum mismatch")
        vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
        expected_labels = {
            "intent": [item.value for item in Intent],
            "decision": [item.value for item in Decision],
            "op": [item.value for item in SlotOp],
            "modality": [item.value for item in Modality],
            "role": [item.value for item in Role],
            "comparison": [item.value for item in Comparison],
            "basis": [item.value for item in Basis],
        }
        if metadata["label_maps"] != expected_labels:
            raise ValueError("model label map mismatch")
        config = NetworkConfig(**metadata["network"])
        model = CompactDialogueNet(config)
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        vocab = Vocabulary(vocabulary["words"], vocabulary["chars"], vocabulary["max_chars"])
        calibrator_path = path / "calibration.json"
        calibrator = ConfidenceCalibrator.load(calibrator_path) if calibrator_path.exists() else None
        return cls(
            model, vocab, device, calibrator, metadata["model_id"], metadata["max_tokens"], metadata["no_history"]
        )

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        weights = path / "weights.safetensors"
        save_file(
            {key: value.detach().cpu().contiguous() for key, value in self.model.state_dict().items()}, str(weights)
        )
        vocabulary = {
            "words": self.vocabulary.words,
            "chars": self.vocabulary.chars,
            "max_chars": self.vocabulary.max_chars,
        }
        (path / "vocabulary.json").write_text(json.dumps(vocabulary, sort_keys=True), encoding="utf-8")
        metadata = {
            "model_id": self.model_id,
            "network": self.model.config.to_dict(),
            "max_tokens": self.max_tokens,
            "no_history": self.no_history,
            "label_maps": {
                "intent": [item.value for item in Intent],
                "decision": [item.value for item in Decision],
                "op": [item.value for item in SlotOp],
                "modality": [item.value for item in Modality],
                "role": [item.value for item in Role],
                "comparison": [item.value for item in Comparison],
                "basis": [item.value for item in Basis],
            },
        }
        (path / "architecture.json").write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        files = {name: _sha256(path / name) for name in ("weights.safetensors", "vocabulary.json", "architecture.json")}
        manifest = {
            "model_id": self.model_id,
            "kind": "neural",
            "profile": "smoke",
            "variant": "no_history" if self.no_history else "main",
            "seed": 0,
            "architecture": self.model.config.to_dict(),
            "parameters": parameter_count(self.model),
            "size_bytes": sum((path / name).stat().st_size for name in files),
            "files": files,
            "dataset_fingerprint": "",
            "split_fingerprints": {},
            "train_examples": 0,
            "selection_metric": "whole_change_set_exact_match",
            "best_validation": None,
            "thresholds": {},
            "label_maps": {},
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "device": str(self.device),
                "code_version": "untrained bundle",
            },
            "train_seconds": 0.0,
            "peak_memory_bytes": None,
            "truncated_contexts": 0,
            "notes": ["predictor state export; training provenance unavailable"],
        }
        (path / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")

    def predict(self, turn: TurnInput) -> Prediction:
        return self.predict_batch((turn,))[0]

    @torch.inference_mode()
    def predict_batch(self, turns: tuple[TurnInput, ...] | list[TurnInput]) -> list[Prediction]:
        if not turns:
            return []
        candidates = [generate_candidates(turn) for turn in turns]
        encoded = [
            self.vocabulary.encode(turn, cand, self.max_tokens, self.no_history)
            for turn, cand in zip(turns, candidates, strict=True)
        ]
        output = self._forward(encoded)
        predictions: list[Prediction] = []
        for index, turn in enumerate(turns):
            heads = self._heads(output, index, candidates[index])
            changeset = decode(turn, candidates[index], heads)
            prediction = Prediction(
                changeset=changeset,
                candidates=candidates[index],
                heads=heads,
                confidence=raw_confidence(heads),
                truncated=encoded[index].truncated,
            )
            if self.calibrator:
                prediction = prediction.model_copy(
                    update={"confidence": self.calibrator.predict(prediction), "calibrated": True}
                )
            predictions.append(prediction)
        return predictions

    def _forward(self, items: list[EncodedTurn]) -> dict[str, torch.Tensor]:
        return self.model(*collate(items, self.device, self.vocabulary.max_chars))

    @staticmethod
    def _heads(output: dict[str, torch.Tensor], index: int, candidates: tuple[Any, ...]) -> HeadOutputs:
        def probabilities(key: str, enum: type[Enum]) -> dict[Any, float]:
            vals = output[key][index].softmax(dim=-1).cpu().tolist()
            return {member: float(vals[i]) for i, member in enumerate(enum)}

        intent, decision = probabilities("intent", Intent), probabilities("decision", Decision)
        ops = output["operations"][index].softmax(dim=-1).cpu().tolist()
        slot_ops = {slot: {op: float(ops[i][j]) for j, op in enumerate(SlotOp)} for i, slot in enumerate(Slot)}
        modality = probabilities("modality", Modality)
        c_heads = []
        for j, candidate in enumerate(candidates):
            role_values = output["role"][index, j].softmax(-1).cpu().tolist()
            allowed = ROLES_BY_KIND[candidate.kind]
            normalizer = sum(role_values[i] for i, role_label in enumerate(Role) if role_label in allowed)
            role = {
                role_label: float(role_values[i] / normalizer)
                for i, role_label in enumerate(Role)
                if role_label in allowed
            }
            comparison = {
                c: float(v)
                for c, v in zip(Comparison, output["comparison"][index, j].softmax(-1).cpu().tolist(), strict=True)
            }
            basis_values = output["basis"][index, j].softmax(-1).cpu().tolist()
            basis = {b: float(basis_values[i]) for i, b in enumerate(Basis)}
            c_heads.append(
                CandidateHeads(
                    role=role,
                    comparison=comparison if candidate.kind is CandidateKind.TIME else {},
                    basis=basis if candidate.kind is CandidateKind.AMOUNT else {},
                )
            )
        return HeadOutputs(
            intent=intent, decision=decision, slot_ops=slot_ops, nonstop_modality=modality, candidates=tuple(c_heads)
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
