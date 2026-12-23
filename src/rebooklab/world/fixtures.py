"""Load development world seeds from the repository's fixture directory."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from rebooklab.contracts.world import WorldSeed

_NAME = re.compile(r"^[a-z0-9-]+$")


def _directory() -> Path:
    override = os.environ.get("REBOOKLAB_FIXTURES")
    if override:
        root = Path(override)
        return root if root.name == "worlds" else root / "worlds"
    return Path(__file__).resolve().parents[3] / "fixtures" / "worlds"


def list_seeds() -> list[str]:
    return sorted(path.stem for path in _directory().glob("*.json") if _NAME.fullmatch(path.stem))


def load_seed(name: str) -> WorldSeed:
    if not _NAME.fullmatch(name):
        raise ValueError("seed name must match [a-z0-9-]+")
    path = _directory() / f"{name}.json"
    with path.open("r", encoding="utf-8") as handle:
        return WorldSeed.model_validate(json.load(handle))
