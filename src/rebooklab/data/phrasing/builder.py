"""Offset-aware text assembly and punctuation-safe span remapping."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rebooklab.contracts.dialogue import Evidence


@dataclass(frozen=True, slots=True)
class Piece:
    text: str
    evidence: bool = False
    label: str | None = None


@dataclass(frozen=True, slots=True)
class MarkedText:
    text: str
    evidence: Evidence


def tidy(pieces: list[Piece], *, lowercase: bool = False) -> tuple[str, tuple[Evidence | None, ...]]:
    """Tidy only redundant whitespace/doubled punctuation and retain exact marked spans."""
    raw = "".join(piece.text for piece in pieces)
    if not lowercase:
        raw = re.sub(r"(^|[.!?]\s+)([a-z])", lambda match: match.group(1) + match.group(2).upper(), raw)
    spans: list[tuple[int, int] | None] = []
    cursor = 0
    for piece in pieces:
        spans.append((cursor, cursor + len(piece.text)) if piece.evidence else None)
        cursor += len(piece.text)
    # Character-level remapping keeps span offsets exact through the narrowly scoped cleanup.
    cleaned = re.sub(r"[ \t]+", " ", raw)
    cleaned = re.sub(r"([.!?;,])\s*\1+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned).strip()
    mapping: list[int] = [0] * (len(raw) + 1)
    # Build a monotonic source-to-output map using the exact cleanup output prefix lengths.
    for index in range(len(raw) + 1):
        prefix = re.sub(r"[ \t]+", " ", raw[:index])
        prefix = re.sub(r"([.!?;,])\s*\1+", r"\1", prefix)
        prefix = re.sub(r"\s+([,.;!?])", r"\1", prefix).strip()
        mapping[index] = len(prefix)
    evidence: list[Evidence | None] = []
    for _piece, span in zip(pieces, spans, strict=True):
        if span is None:
            evidence.append(None)
            continue
        start, end = span
        left, right = mapping[start], mapping[end]
        while left < right and cleaned[left].isspace():
            left += 1
        while right > left and cleaned[right - 1].isspace():
            right -= 1
        value = cleaned[left:right]
        evidence.append(Evidence(start=left, end=right, text=value) if value else None)
    return cleaned, tuple(evidence)
