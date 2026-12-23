"""Append-only record of every evaluation that opened held-out data."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AlreadyOpened(RuntimeError):
    pass


def protocol_hash(path: Path) -> str:
    """sha256 of the protocol text, the same on Windows and Linux."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def entries(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["entries"] if path.exists() else []


def acquire(
    path: Path, *, dataset: str, models: Sequence[str], protocol: str, run_id: str, reopen: str | None = None
) -> dict[str, Any]:
    """Record the run before any test label is read.

    The same run may continue after an interruption. Anything else on the same data needs a stated reason, which is
    kept with the earlier entries and marks the new run as reopened.
    """
    done = entries(path)
    same = next((row for row in done if row["run_id"] == run_id), None)
    if same:
        return same
    if done and not (reopen or "").strip():
        raise AlreadyOpened(
            f"the test data was already opened by {done[-1]['run_id']}; "
            'a second run needs --reopen "reason" and will be marked as reopened'
        )
    entry = {
        "run_id": run_id,
        "dataset_fingerprint": dataset,
        "models": sorted(models),
        "protocol_sha256": protocol,
        "opened_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "reopened": bool(done),
        "reopen_reason": reopen if done else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps({"entries": [*done, entry]}, indent=2) + "\n", encoding="utf-8")
    os.replace(draft, path)
    return entry
