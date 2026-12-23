from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rebooklab.experiments.promote import promote, rollback


def _bundle(root: Path, model_id: str, content: bytes) -> None:
    folder = root / "models" / model_id
    folder.mkdir(parents=True)
    (folder / "weights.bin").write_bytes(content)
    (folder / "manifest.json").write_text(
        json.dumps({"model_id": model_id, "files": {"weights.bin": hashlib.sha256(content).hexdigest()}})
    )


def test_promotion_and_rollback(tmp_path: Path) -> None:
    _bundle(tmp_path, "one", b"one")
    _bundle(tmp_path, "two", b"two")
    promote(tmp_path, "one")
    promoted = promote(tmp_path, "two")
    assert promoted["model_id"] == "two"
    assert rollback(tmp_path)["model_id"] == "one"


def test_corrupt_bundle_is_rejected(tmp_path: Path) -> None:
    _bundle(tmp_path, "broken", b"before")
    (tmp_path / "models" / "broken" / "weights.bin").write_bytes(b"after")
    try:
        promote(tmp_path, "broken")
    except ValueError as problem:
        assert "checksum mismatch" in str(problem)
    else:
        raise AssertionError("corrupt bundle was promoted")
