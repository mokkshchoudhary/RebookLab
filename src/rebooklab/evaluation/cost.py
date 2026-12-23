"""Latency of one saved model, measured alone in a fresh process on one CPU thread.

Measuring inside the evaluation pool would report how busy the machine was, not what a model costs.
Cold start covers importing the libraries, checking and loading the bundle, and the first prediction.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from rebooklab.contracts.experiment import CostRow, ModelManifest
from rebooklab.contracts.scenario import DialogueRecord
from rebooklab.evaluation.metrics import latency_percentiles

DEVICE = "cpu, one thread"


def measure_cost(bundle: Path, records: Sequence[DialogueRecord]) -> CostRow:
    """Predict every recorded message once, then hold every conversation once with the whole agent."""
    manifest = ModelManifest.model_validate_json((bundle / "manifest.json").read_bytes())
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "records.jsonl"
        path.write_text("".join(record.model_dump_json() + "\n" for record in records), encoding="utf-8")
        command = [sys.executable, "-m", "rebooklab.evaluation.cost", str(bundle), str(path)]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(f"measuring {manifest.model_id} failed: {done.stderr.strip()[-500:]}")
    timing = json.loads(done.stdout.splitlines()[-1])
    p50, p95 = latency_percentiles(timing["predict_ms"])
    whole_p50, whole_p95 = latency_percentiles(timing["answer_ms"])
    return CostRow(
        model_id=manifest.model_id,
        size_bytes=manifest.size_bytes,
        parameters=manifest.parameters,
        train_seconds=manifest.train_seconds,
        peak_memory_bytes=manifest.peak_memory_bytes,
        cold_start_ms=timing["cold_start_ms"],
        p50_ms=p50,
        p95_ms=p95,
        end_to_end_p50_ms=whole_p50,
        end_to_end_p95_ms=whole_p95,
        turns_per_second=1000 * len(timing["predict_ms"]) / sum(timing["predict_ms"]),
        device=DEVICE,
    )


def _main(bundle: str, path: str) -> None:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    records = [DialogueRecord.model_validate_json(line) for line in lines]
    turns = [turn.input for record in records for turn in record.turns]
    started = time.perf_counter()
    from rebooklab.models.registry import load_predictor

    if "torch" in sys.modules:
        import torch

        torch.set_num_threads(1)
    predictor = load_predictor(Path(bundle))
    predictor.predict(turns[0])
    cold = (time.perf_counter() - started) * 1000
    predict_ms = []
    for turn in turns:
        before = time.perf_counter()
        predictor.predict(turn)
        predict_ms.append((time.perf_counter() - before) * 1000)
    from rebooklab.evaluation.simulated_user import run_episode

    answer_ms = [turn.total_ms for record in records for turn in run_episode(record, predictor).turns]
    print(json.dumps({"cold_start_ms": cold, "predict_ms": predict_ms, "answer_ms": answer_ms}))


if __name__ == "__main__":
    _main(sys.argv[1], sys.argv[2])
