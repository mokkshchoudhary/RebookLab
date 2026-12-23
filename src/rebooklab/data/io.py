"""Stable JSONL serialization, split access audit, and manifest fingerprints."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rebooklab.contracts.dialogue import Slot
from rebooklab.contracts.scenario import DialogueRecord, Split


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def write_dataset(directory: str | Path, records: Sequence[DialogueRecord], metadata: dict[str, Any]) -> dict[str, Any]:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[DialogueRecord]] = {}
    for record in records:
        by_split.setdefault(record.split.value, []).append(record)
    hashes: dict[str, str] = {}
    payloads: dict[str, bytes] = {}
    for name, rows in sorted(by_split.items()):
        raw = "".join(
            canonical_json(row.model_dump(mode="json")) + "\n" for row in sorted(rows, key=lambda item: item.id)
        ).encode()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        payloads[name] = gzip.compress(raw, mtime=0)
    overall = hashlib.sha256(canonical_json(hashes).encode()).hexdigest()
    manifest = {
        **metadata,
        "sizes": {key: len(value) for key, value in sorted(by_split.items())},
        "split_sha256": hashes,
        "fingerprint": overall,
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != overall:
            raise FileExistsError("refusing to overwrite a dataset directory with a different fingerprint")
    for name in sorted(by_split):
        path = root / f"{name}.jsonl.gz"
        if path.exists() and hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != hashes[name]:
            raise FileExistsError(f"refusing to overwrite different split: {path}")
        path.write_bytes(payloads[name])
    manifest_path.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest


def read_split(directory: str | Path, split: Split | str) -> tuple[DialogueRecord, ...]:
    path = Path(directory) / f"{Split(split).value}.jsonl.gz"
    return tuple(
        DialogueRecord.model_validate_json(line) for line in gzip.decompress(path.read_bytes()).decode().splitlines()
    )


def open_test_split(directory: str | Path, split: Split | str, reason: str) -> tuple[DialogueRecord, ...]:
    selected = Split(split)
    if selected not in (Split.TEST_ID, Split.TEST_CHALLENGE, Split.TEST_AUTHORED):
        raise ValueError("open_test_split requires a sealed test split")
    root = Path(directory)
    with (root / "test_access.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(canonical_json({"split": selected.value, "reason": reason}) + "\n")
    return read_split(root, selected)


def summarise(records: Sequence[DialogueRecord]) -> dict[str, Any]:
    labels: Counter[str] = Counter()
    for row in records:
        for turn in row.turns:
            labels[f"intent:{turn.gold.intent.value}"] += 1
            labels[f"decision:{turn.gold.decision.value}"] += 1
            for change in turn.gold.changes:
                labels[f"operation:{change.slot.value}:{change.operation.value}"] += 1
                for name, value in (
                    ("comparison", change.comparison),
                    ("basis", change.basis),
                    ("modality", change.modality),
                ):
                    if value is not None:
                        labels[f"{name}:{value.value}"] += 1
            for candidate in turn.candidate_labels:
                labels[f"candidate_role:{candidate.role.value}"] += 1
    tags = {
        split: dict(sorted(Counter(tag.value for row in records if row.split == split for tag in row.tags).items()))
        for split in sorted({row.split.value for row in records})
    }
    misses = Counter(slot for row in records for turn in row.turns for slot in turn.missing_candidates)
    gold_count = sum(
        change.value is not None and change.slot is not Slot.NONSTOP
        for row in records
        for turn in row.turns
        for change in turn.gold.changes
    )
    contexts = sorted(len(turn.input.history) for row in records for turn in row.turns)

    def percentile(value: float) -> int:
        return contexts[min(len(contexts) - 1, round((len(contexts) - 1) * value))] if contexts else 0

    return {
        "label_frequencies": dict(sorted(labels.items())),
        "tag_counts": tags,
        "turns": sum(len(row.turns) for row in records),
        "groups": len({row.group_id for row in records}),
        "outcomes": dict(sorted(Counter(row.goal.outcome.value for row in records).items())),
        "candidate_miss_rate": round(misses.total() / gold_count, 5) if gold_count else None,
        "candidate_misses": dict(sorted(misses.items())),
        "context_length_percentiles": {"p50": percentile(0.5), "p90": percentile(0.9), "p99": percentile(0.99)},
        "ambiguous_cases": sum(row.goal.outcome.value == "abstain_ambiguous" for row in records),
    }
