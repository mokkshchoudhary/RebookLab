"""Verified loader for portable predictor bundles."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

from rebooklab.contracts.dialogue import Prediction, Predictor, TurnInput


class BundleError(ValueError):
    def __init__(self, model_id: str, reason: str) -> None:
        self.model_id = model_id
        self.reason = reason
        super().__init__(f"model bundle {model_id!r}: {reason}")


class _CalibratedPredictor:
    def __init__(self, predictor: Predictor, calibrator: Any) -> None:
        self.predictor = predictor
        self.calibrator = calibrator

    @property
    def model_id(self) -> str:
        return self.predictor.model_id

    def predict(self, turn: TurnInput) -> Prediction:
        prediction = self.predictor.predict(turn)
        return prediction.model_copy(update={"confidence": self.calibrator.predict(prediction), "calibrated": True})

    def predict_batch(self, turns: list[TurnInput] | tuple[TurnInput, ...]) -> list[Prediction]:
        method = getattr(self.predictor, "predict_batch", None) or getattr(self.predictor, "predict_many", None)
        predictions = method(turns) if method else [self.predictor.predict(turn) for turn in turns]
        return [
            prediction.model_copy(update={"confidence": self.calibrator.predict(prediction), "calibrated": True})
            for prediction in predictions
        ]


class _IdentifiedPredictor:
    def __init__(self, predictor: Predictor, model_id: str) -> None:
        self.predictor = predictor
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def predict(self, turn: TurnInput) -> Prediction:
        return self.predictor.predict(turn)


def load_predictor(directory: Path, device: str = "cpu") -> Predictor:
    path = Path(directory)
    model_id = path.name
    try:
        raw = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        model_id = str(raw.get("model_id", model_id))
        for filename, expected in raw["files"].items():
            if not isinstance(filename, str) or Path(filename).name != filename or "/" in filename or "\\" in filename:
                raise BundleError(model_id, "manifest contains a non-plain file name")
            target = path / filename
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest != expected:
                raise BundleError(model_id, f"checksum mismatch for {filename}")
        kind = raw["kind"]
        predictor: Any
        if kind == "neural":
            from rebooklab.models.neural import NeuralPredictor

            predictor = NeuralPredictor.load(path, device)
        elif kind == "linear":
            from rebooklab.baselines.linear import LinearPredictor

            predictor = LinearPredictor.load(path)
        elif kind == "rules":
            from rebooklab.baselines.rules import RulesPredictor

            predictor = RulesPredictor()
            if predictor.model_id != model_id:
                predictor = _IdentifiedPredictor(predictor, model_id)
        elif kind == "pretrained":
            try:
                module = importlib.import_module("rebooklab.models.pretrained")
            except ImportError as error:
                raise BundleError(model_id, "pretrained predictor module is unavailable") from error

            predictor = module.PretrainedPredictor.load(path, device)
        else:
            raise BundleError(model_id, f"unknown predictor kind {kind!r}")
        if predictor.model_id != model_id:
            raise BundleError(model_id, f"loaded predictor id {predictor.model_id!r} does not match manifest")
        calibration_path = path / "calibration.json"
        if calibration_path.exists():
            from rebooklab.models.calibration import ConfidenceCalibrator

            calibrator = ConfidenceCalibrator.load(calibration_path)
            if not hasattr(predictor, "calibrator"):
                predictor = _CalibratedPredictor(predictor, calibrator)
            else:
                predictor.calibrator = calibrator
        return predictor
    except BundleError:
        raise
    except Exception as error:
        raise BundleError(model_id, str(error)) from error
