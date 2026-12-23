"""Copy the small parts of runs, model manifests and locks to artifacts/evidence, the only generated folder git keeps.

python scripts/collect_evidence.py <run-id> [<run-id> ...] [--replay <run-id>/<model>/<policy>/<case>.json ...]
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

RUNS = Path("artifacts/runs")
EVIDENCE = Path("artifacts/evidence")


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(run_id: str) -> None:
    source, target = RUNS / run_id, EVIDENCE / run_id
    target.mkdir(parents=True, exist_ok=True)
    for name in ("manifest.json", "selection.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
    write_rows(target / "metrics.csv", [row for row in metrics["metrics"] if ":" not in row["slice"]])
    for name in ("differences", "costs"):
        if metrics[name]:
            write_rows(target / f"{name}.csv", metrics[name])


def collect_provenance() -> None:
    (EVIDENCE / "models").mkdir(parents=True, exist_ok=True)
    for manifest in Path("artifacts/models").glob("*/manifest.json"):
        shutil.copyfile(manifest, EVIDENCE / "models" / f"{manifest.parent.name}.json")
    locks = [
        entry for path in Path("artifacts/locks").glob("*.json") for entry in json.loads(path.read_text())["entries"]
    ]
    (EVIDENCE / "locks.json").write_text(json.dumps(locks, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--replay", nargs="*", default=[], help="paths below artifacts/runs/<run>/replays")
    arguments = parser.parse_args()
    for run in arguments.runs:
        collect(run)
    collect_provenance()
    for replay in arguments.replay:
        run, model, policy, case = Path(replay).parts
        folder = EVIDENCE / "replays"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(RUNS / run / "replays" / model / policy / case, folder / f"{model}-{policy}-{case}")
    size = sum(path.stat().st_size for path in EVIDENCE.rglob("*") if path.is_file())
    print(f"{EVIDENCE}: {size / 1e6:.1f} MB")
