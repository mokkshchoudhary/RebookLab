"""Atomic promotion history for verified model bundles."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def verify_bundle(root: Path, model_id: str) -> dict[str, Any]:
    folder = root / model_id
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.get("files", {}).items():
        actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"checksum mismatch: {model_id}/{name}")
    return manifest


def _write(path: Path, body: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".promoted-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(body, stream, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def promote(root: Path, model_id: str) -> dict[str, Any]:
    manifest = verify_bundle(root / "models", model_id)
    path = root / "promoted.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"model_id": None, "history": []}
    history = list(old.get("history", []))
    history.append({"model_id": old.get("model_id"), "action": "promote"})
    body = {"model_id": model_id, "checksum": manifest.get("files", {}), "history": history}
    _write(path, body)
    return body


def rollback(root: Path) -> dict[str, Any]:
    path = root / "promoted.json"
    if not path.exists():
        raise ValueError("there is no promotion to roll back")
    body = json.loads(path.read_text(encoding="utf-8"))
    history = body.get("history", [])
    if not history:
        raise ValueError("there is no previous promoted model")
    previous = history.pop().get("model_id")
    if previous:
        manifest = verify_bundle(root / "models", previous)
        body["checksum"] = manifest.get("files", {})
    else:
        body.pop("checksum", None)
    body["model_id"] = previous
    body["history"] = history
    _write(path, body)
    return body
