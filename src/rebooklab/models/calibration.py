"""Portable whole-change-set confidence calibration and reliability summaries."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rebooklab.contracts.dialogue import Prediction, TurnInput


def confidence_features(prediction: Prediction) -> tuple[float, ...]:
    """Use only active heads, including candidate role and applicable subtype heads."""
    heads = prediction.heads
    values = _head_features(heads.intent) + _head_features(heads.decision)
    tops = [_top(heads.intent), _top(heads.decision)]
    for slot in sorted(heads.slot_ops, key=lambda item: item.value):
        scores = heads.slot_ops[slot]
        values.extend(_head_features(scores))
        tops.append(_top(scores))
    for candidate, output in zip(prediction.candidates, heads.candidates, strict=True):
        values.extend(_head_features(output.role))
        tops.append(_top(output.role))
        if candidate.kind.value == "time" and output.comparison:
            values.extend(_head_features(output.comparison))
            tops.append(_top(output.comparison))
        if candidate.kind.value == "amount" and output.basis:
            basis: dict[Any, float] = {
                **output.basis,
                "not_stated": max(0.0, 1.0 - sum(output.basis.values())),
            }
            values.extend(_head_features(basis))
            tops.append(_top(basis))
    if heads.nonstop_modality:
        values.extend(_head_features(heads.nonstop_modality))
        tops.append(_top(heads.nonstop_modality))
    changes = len(prediction.changeset.changes)
    return (
        max(tops, default=0.0),
        min(tops, default=0.0),
        math.prod(tops) if tops else 0.0,
        float(len(values)),
        float(changes),
        float(len(prediction.candidates)),
        float(len(prediction.changeset.unresolved)),
        float(prediction.truncated),
    )


@dataclass(frozen=True)
class ConfidenceCalibrator:
    weights: tuple[float, ...]
    bias: float
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]

    @classmethod
    def fit(
        cls,
        predictions: Iterable[Prediction],
        correct: Iterable[bool],
        *,
        steps: int = 1000,
        learning_rate: float = 0.05,
        l2: float = 1e-3,
    ) -> ConfidenceCalibrator:
        x = [confidence_features(item) for item in predictions]
        y = [float(value) for value in correct]
        if len(x) != len(y) or not x:
            raise ValueError("calibration predictions and labels must be non-empty and aligned")
        means = tuple(sum(row[i] for row in x) / len(x) for i in range(len(x[0])))
        scales = tuple(
            max(1e-8, math.sqrt(sum((row[i] - means[i]) ** 2 for row in x) / len(x))) for i in range(len(means))
        )
        z = [[(row[i] - means[i]) / scales[i] for i in range(len(means))] for row in x]
        weights = [0.0] * len(means)
        bias = math.log((sum(y) + 1) / (len(y) - sum(y) + 1))
        for _ in range(steps):
            grad = [0.0] * len(weights)
            grad_b = 0.0
            for row, label in zip(z, y, strict=True):
                p = _sigmoid(sum(w * f for w, f in zip(weights, row, strict=True)) + bias)
                error = p - label
                grad_b += error
                for i, feature in enumerate(row):
                    grad[i] += error * feature
            rate = learning_rate / len(y)
            weights = [w - rate * (g + l2 * w) for w, g in zip(weights, grad, strict=True)]
            bias -= rate * grad_b
        return cls(tuple(weights), bias, means, scales)

    def predict(self, prediction: Prediction) -> float:
        features = confidence_features(prediction)
        return _sigmoid(
            sum(
                w * ((f - m) / s)
                for w, f, m, s in zip(self.weights, features, self.feature_mean, self.feature_scale, strict=True)
            )
            + self.bias
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "weights": self.weights,
                    "bias": self.bias,
                    "feature_mean": self.feature_mean,
                    "feature_scale": self.feature_scale,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> ConfidenceCalibrator:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tuple(raw["weights"]), float(raw["bias"]), tuple(raw["feature_mean"]), tuple(raw["feature_scale"]))


def reliability(predictions: Iterable[Prediction], correct: Iterable[bool], bins: int = 10) -> dict[str, object]:
    """Equal-width [0,1] bins; the last bin includes confidence 1.0."""
    pairs = list(zip(predictions, correct, strict=True))
    rows: list[dict[str, float | int | None]] = []
    ece = brier = 0.0
    n = len(pairs)
    if n == 0:
        return {"ece": None, "brier": None, "bins": [], "risk_coverage": []}
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        group = [
            (p.confidence, float(y))
            for p, y in pairs
            if low <= p.confidence < high or (index == bins - 1 and p.confidence == 1)
        ]
        mean = sum(p for p, _ in group) / len(group) if group else None
        accuracy = sum(y for _, y in group) / len(group) if group else None
        if group and mean is not None and accuracy is not None:
            ece += len(group) / n * abs(mean - accuracy)
        rows.append({"low": low, "high": high, "count": len(group), "mean_confidence": mean, "accuracy": accuracy})
    brier = sum((p.confidence - float(y)) ** 2 for p, y in pairs) / n
    ordered = sorted(((p.confidence, not y) for p, y in pairs), reverse=True)
    risk_coverage = []
    errors = 0
    for index, (threshold, error) in enumerate(ordered, 1):
        errors += int(error)
        risk_coverage.append((threshold, index / n, errors / index))
    return {"ece": ece, "brier": brier, "bins": rows, "risk_coverage": risk_coverage}


def fit_and_save(
    predictor: Any, turns_with_gold_exact: Iterable[tuple[Any, Any]], directory: str | Path
) -> ConfidenceCalibrator:
    """Fit on (turn, gold ChangeSet) or (Prediction, exact_bool) pairs and save calibration.json."""
    predictions: list[Prediction] = []
    labels: list[bool] = []
    for item, gold in turns_with_gold_exact:
        if isinstance(item, Prediction):
            prediction = item
            exact = bool(gold)
        else:
            if not isinstance(item, TurnInput):
                raise TypeError("calibration inputs must be TurnInput or Prediction values")
            prediction = predictor.predict(item)
            exact = prediction.changeset.model_dump(mode="json") == gold.model_dump(mode="json")
        predictions.append(prediction)
        labels.append(exact)
    calibrator = ConfidenceCalibrator.fit(predictions, labels)
    calibrator.save(Path(directory) / "calibration.json")
    return calibrator


def _top(scores: Mapping[Any, float]) -> float:
    return max(scores.values(), default=0.0)


def _head_features(scores: Mapping[Any, float]) -> list[float]:
    ranked = sorted(scores.values(), reverse=True)
    return [ranked[0] if ranked else 0.0, ranked[0] - ranked[1] if len(ranked) > 1 else 0.0]


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-min(value, 700)))
    exp = math.exp(max(value, -700))
    return exp / (1.0 + exp)
