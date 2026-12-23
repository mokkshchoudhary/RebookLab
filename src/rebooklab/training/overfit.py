"""Tiny-batch memorisation diagnostic, explicitly separate from model evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.training.loop import TrainConfig, train


def diagnose(
    records: list[DialogueRecord], out_dir: str | Path, *, seed: int = 91, epochs: int = 100
) -> dict[str, object]:
    """Train on a varied 32-turn batch and report the actual exact-match result."""
    selected: list[DialogueRecord] = []
    count = 0
    for record in records:
        selected.append(record)
        count += len(record.turns)
        if count >= 32:
            break
    if count < 32:
        raise ValueError(f"overfit diagnostic needs at least 32 turns; got {count}")
    manifest = train(
        TrainConfig(
            seed=seed, epochs=epochs, batch_size=32, learning_rate=0.004, patience=epochs + 1, profile="diagnostic"
        ),
        selected,
        selected,
        out_dir,
    )
    report: dict[str, object] = {
        "kind": "diagnostic_only_not_model_quality",
        "turns": count,
        "exact_match": manifest.best_validation,
        "target_reached": (manifest.best_validation or 0) >= 0.99,
        "model_id": manifest.model_id,
    }
    Path(out_dir, "overfit-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
