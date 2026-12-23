"""Stable representations for idempotency and implementation parity."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from rebooklab.contracts.world import CommitRequest, WorldSnapshot


def commit_fingerprint(request: CommitRequest) -> str:
    payload = request.model_dump(mode="json", exclude={"idempotency_key"})
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalise_snapshot(snapshot: WorldSnapshot) -> dict[str, Any]:
    """Drop no domain state; sort every collection by its contract key."""
    data = snapshot.model_dump(mode="json")
    for name, key in (
        ("airports", "id"),
        ("legs", "id"),
        ("bookings", "id"),
        ("quotes", "id"),
        ("replacements", "id"),
        ("operations", "key"),
        ("actions", "seq"),
    ):
        data[name] = sorted(data[name], key=lambda row: row[key])
    return data
