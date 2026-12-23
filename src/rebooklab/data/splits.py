"""Overlap checks between splits, computed from the finished records and not from the generator's intentions."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from rebooklab.contracts.scenario import DialogueRecord, Split


def _shingles(text: str) -> frozenset[tuple[str, ...]]:
    words = re.findall(r"\w+", text.casefold())
    return frozenset(tuple(words[i : i + 5]) for i in range(max(1, len(words) - 4)))


def jaccard(left: str, right: str) -> float:
    a, b = _shingles(left), _shingles(right)
    return len(a & b) / len(a | b)


class OpeningIndex:
    """Finds the training opening that shares the most five-word sequences with a text."""

    def __init__(self) -> None:
        self._texts: dict[str, frozenset[tuple[str, ...]]] = {}
        self._owners: dict[tuple[str, ...], list[str]] = defaultdict(list)

    def add(self, record_id: str, text: str) -> None:
        self._texts[record_id] = _shingles(text)
        for shingle in self._texts[record_id]:
            self._owners[shingle].append(record_id)

    def closest(self, text: str) -> tuple[float, str]:
        mine = _shingles(text)
        rivals = sorted({owner for shingle in mine for owner in self._owners.get(shingle, ())})
        scores = ((len(mine & self._texts[r]) / len(mine | self._texts[r]), r) for r in rivals)
        return max(scores, default=(0.0, ""))


def overlap_report(records: Iterable[DialogueRecord]) -> dict[str, Any]:
    """What more than one split contains. Every list must be empty apart from the ordinary splits sharing families."""
    seen: dict[str, dict[Any, set[Split]]] = {name: defaultdict(set) for name in ("group", "family", "route", "text")}
    for record in records:
        booking = record.world.bookings[0]
        seen["group"][record.group_id].add(record.split)
        seen["family"][record.language_family].add(record.split)
        seen["route"][f"{booking.origin}>{booking.destination}"].add(record.split)
        seen["text"][record.fingerprint].add(record.split)

    def into_challenge(name: str) -> list[str]:
        return sorted(k for k, splits in seen[name].items() if Split.TEST_CHALLENGE in splits and len(splits) > 1)

    return {
        "groups_in_two_splits": sorted(k for k, splits in seen["group"].items() if len(splits) > 1),
        "conversations_in_two_splits": sorted(k for k, splits in seen["text"].items() if len(splits) > 1),
        "challenge_families_seen_elsewhere": into_challenge("family"),
        "challenge_routes_seen_elsewhere": into_challenge("route"),
        "families": {name: sorted(s.value for s in splits) for name, splits in sorted(seen["family"].items())},
    }
