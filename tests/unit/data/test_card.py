"""Dataset-card contract tests against the current manifest format."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from rebooklab.contracts.scenario import Split
from rebooklab.data.card import render_card
from rebooklab.data.generate import build_dataset
from rebooklab.data.profiles import DatasetProfile

ROOT = Path(__file__).parents[3]
SMOKE_MANIFEST = ROOT / "artifacts" / "data" / "smoke-42" / "manifest.json"


def _manifest(tmp_path: Path) -> dict[str, Any]:
    if SMOKE_MANIFEST.exists():
        return json.loads(SMOKE_MANIFEST.read_text(encoding="utf-8"))
    profile = DatasetProfile("card-test", {split: 2 for split in Split})
    return build_dataset(profile, 9, tmp_path / "generated", workers=1)


def test_card_reports_manifest_sizes_exactly(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    card = render_card(manifest)
    table = card.split("## Realised build", 1)[1].split("## Planned mixture", 1)[0]
    for split, size in manifest["sizes"].items():
        assert re.search(rf"\| {re.escape(split)} \| {size} \|", table)


def test_nonempty_overlap_is_visible_as_failure(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    manifest["overlap"]["groups_in_two_splits"] = ["bad-group"]
    card = render_card(manifest)
    assert "groups in two splits" in card
    assert "FAIL — bad-group" in card


def test_missing_manifest_key_raises(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    del manifest["rejected_attempts"]
    with pytest.raises(KeyError, match="rejected_attempts"):
        render_card(manifest)
