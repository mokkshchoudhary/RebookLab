"""Dataset sizes and the published mixture. Realised counts are in each dataset's manifest."""

from __future__ import annotations

from dataclasses import dataclass

from rebooklab.contracts.scenario import Split

# What the passenger ultimately does. "relaxed" starts with an impossible request and then gives way.
KINDS = {
    "book": 0.60,
    "relaxed": 0.08,
    "impossible": 0.09,
    "withdrawn": 0.08,
    "ambiguous": 0.08,
    "human": 0.04,
    "party_mismatch": 0.03,
}
# Share of "book" scenarios that also meet one named fault, spread evenly over the six kinds of fault.
SHOCK_SHARE = 0.45
# Share of groups that contain a sibling differing in one phrase, and share told again by another language family.
COUNTERFACTUAL_SHARE = 0.2
PARAPHRASE_SHARE = 0.08


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    name: str
    sizes: dict[Split, int]


PROFILES = {
    "full": DatasetProfile(
        "full",
        {
            Split.TRAIN: 8000,
            Split.VALIDATION: 1000,
            Split.CALIBRATION: 400,
            Split.TEST_ID: 1000,
            Split.TEST_CHALLENGE: 1000,
        },
    ),
    "smoke": DatasetProfile(
        "smoke",
        {
            Split.TRAIN: 320,
            Split.VALIDATION: 60,
            Split.CALIBRATION: 60,
            Split.TEST_ID: 60,
            Split.TEST_CHALLENGE: 60,
        },
    ),
}


def get_profile(profile: str | DatasetProfile) -> DatasetProfile:
    if isinstance(profile, DatasetProfile):
        return profile
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}, expected one of {sorted(PROFILES)}")
    return PROFILES[profile]
