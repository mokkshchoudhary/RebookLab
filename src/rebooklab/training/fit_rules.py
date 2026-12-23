"""Write a standard metadata bundle for the deterministic rules predictor."""

from __future__ import annotations

import json
import platform
from pathlib import Path

from rebooklab.contracts.experiment import EnvironmentInfo, ModelManifest
from rebooklab.training.loop import _code_version


def write_rules_manifest(profile: str, out_dir: str | Path) -> ModelManifest:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = ModelManifest(
        model_id="rules",
        kind="rules",
        profile=profile,
        variant="main",
        seed=0,
        architecture={"family": "ordered-rules"},
        parameters=0,
        size_bytes=0,
        files={},
        dataset_fingerprint="",
        split_fingerprints={},
        train_examples=0,
        selection_metric="whole_change_set_exact_match",
        best_validation=None,
        label_maps={},
        environment=EnvironmentInfo(
            python=platform.python_version(), platform=platform.platform(), device="cpu", code_version=_code_version()
        ),
        train_seconds=0.0,
    )
    (out / "curves.json").write_text(json.dumps({"epochs": []}), encoding="utf-8")
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest
