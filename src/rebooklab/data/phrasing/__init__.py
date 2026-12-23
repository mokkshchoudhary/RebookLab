"""Synthetic passenger utterance families and construction-time evidence rendering."""

from rebooklab.data.phrasing.acts import Act
from rebooklab.data.phrasing.families import CHALLENGE_FAMILIES, FAMILIES, FAMILIES_BY_ID, FAMILY_BY_ID, TRAIN_FAMILIES
from rebooklab.data.phrasing.render import Rendered, render

__all__ = [
    "CHALLENGE_FAMILIES",
    "FAMILIES",
    "FAMILIES_BY_ID",
    "FAMILY_BY_ID",
    "TRAIN_FAMILIES",
    "Act",
    "Rendered",
    "render",
]
