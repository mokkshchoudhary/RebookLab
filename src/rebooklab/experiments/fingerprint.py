"""Hashes that decide whether finished work can be reused."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import rebooklab

SOURCE = Path(rebooklab.__file__).resolve().parent


def code_hash(parts: Iterable[str], source: Path = SOURCE) -> str:
    """Hash the named packages or files below src/rebooklab, in path order."""
    paths: set[Path] = set()
    for part in parts:
        target = source / part
        paths.update(target.rglob("*.py") if target.is_dir() else [target])
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(source).as_posix().encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def fingerprint(**inputs: Any) -> str:
    """Hash of everything a step depends on. Any change gives a new value, and the step runs again."""
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()
