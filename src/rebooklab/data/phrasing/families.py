"""Load the author-maintained YAML language families once at import time."""

from __future__ import annotations

from pathlib import Path

from rebooklab.data.phrasing.schema import FAMILY_DIR, Family, load_families

_LOADED_FAMILIES = load_families()
FAMILIES: dict[str, Family] = {family.id: family for family in _LOADED_FAMILIES}
FAMILIES_BY_ID = FAMILIES
FAMILY_BY_ID = FAMILIES
TRAIN_FAMILIES: tuple[Family, ...] = tuple(family for family in _LOADED_FAMILIES if not family.challenge)
CHALLENGE_FAMILIES: tuple[Family, ...] = tuple(family for family in _LOADED_FAMILIES if family.challenge)


def require_families(directory: Path = FAMILY_DIR) -> tuple[Family, ...]:
    """Return loaded families or fail at the point a caller needs a renderer family."""
    families = load_families(directory) if directory != FAMILY_DIR else tuple(FAMILIES.values())
    if not families:
        raise RuntimeError(f"no phrasing families found in {directory}; add schema-valid *.yaml family files")
    return families
