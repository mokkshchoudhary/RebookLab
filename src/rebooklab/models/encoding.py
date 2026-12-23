"""Training-only vocabulary and offset-preserving dialogue encoder."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from rebooklab.contracts.dialogue import Candidate, CandidateKind, TurnInput

# 0 pads and stands for unknown words, 2 opens a segment, 3 to 12 mark where candidates start and end.
SPECIAL_WORDS = 13

_TOKEN = re.compile(r"\d+(?::\d+)?|[^\W\d_]+|[^\s]", re.UNICODE)
_DIGITS = re.compile(r"\d")


@dataclass(frozen=True)
class EncodedCandidate:
    start: int
    end: int
    kind: int


@dataclass(frozen=True)
class EncodedTurn:
    tokens: tuple[int, ...]
    chars: tuple[tuple[int, ...], ...]
    segments: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    candidates: tuple[EncodedCandidate, ...]
    truncated: bool


@dataclass(frozen=True)
class Vocabulary:
    words: dict[str, int]
    chars: dict[str, int]
    max_chars: int = 16

    @classmethod
    def fit(cls, turns: Iterable[TurnInput], max_chars: int = 16) -> Vocabulary:
        words: set[str] = set()
        chars: set[str] = set()
        for turn in turns:
            for text in _all_text(turn):
                for match in _TOKEN.finditer(text):
                    words.add(_normal(match.group()))
                    chars.update(match.group().casefold()[:max_chars])
        return cls(
            words={word: i + SPECIAL_WORDS for i, word in enumerate(sorted(words))},
            chars={char: i + 1 for i, char in enumerate(sorted(chars))},
            max_chars=max_chars,
        )

    def encode(
        self, turn: TurnInput, candidates: tuple[Candidate, ...], max_tokens: int = 256, no_history: bool = False
    ) -> EncodedTurn:
        parts: list[tuple[str, int, bool]] = []
        if not no_history:
            for item in turn.history[-6:]:
                parts.append((item.text, 1 if item.speaker.value == "agent" else 2, True))
        question = turn.last_question.value if turn.last_question else "none"
        parts.append((f"question {question}", 3, True))
        quote = (
            "none"
            if turn.active_quote is None
            else (
                f"quote {turn.active_quote.label} {turn.active_quote.total_extra_minor} "
                f"{turn.active_quote.party_size} {turn.active_quote.departs} "
                f"{turn.active_quote.arrives} {turn.active_quote.stops}"
            )
        )
        set_slots = " ".join(sorted(slot.value for slot in turn.state.slots)) or "none"
        parts.append((f"{quote} slots {set_slots}", 4, True))
        parts.append((turn.utterance, 5, False))
        # Keep recent context in whole turns, dropping oldest history first. The current utterance
        # is never shortened, even when it alone exceeds the nominal context budget.
        truncated = False
        candidate_markers = 2 * len(candidates)
        while len(parts) > 3 and _part_token_count(parts) + candidate_markers > max_tokens:
            parts.pop(0)
            truncated = True
        token_rows: list[tuple[int, tuple[int, ...], int, tuple[int, int] | None]] = []
        for text, segment, is_structured in parts:
            if is_structured or segment == 5:
                token_rows.append((2, (), segment, None))
            for match in _TOKEN.finditer(text):
                offset = match.span() if text == turn.utterance else None
                word = _normal(match.group())
                wid = self.words.get(word, 0)
                cids = tuple(self.chars.get(c, 0) for c in match.group().casefold()[: self.max_chars])
                token_rows.append((wid, cids, segment, offset))
        # Mark candidate starts and ends with kind-specific reserved word ids.
        kind_ids = {kind: i for i, kind in enumerate(CandidateKind)}
        additions: dict[int, list[tuple[int, int]]] = {}
        for candidate in candidates:
            covered = [
                i
                for i, row in enumerate(token_rows)
                if row[2] == 5
                and row[3] is not None
                and row[3][0] >= candidate.evidence.start
                and row[3][1] <= candidate.evidence.end
            ]
            if covered:
                kind_id = kind_ids[candidate.kind]
                additions.setdefault(min(covered), []).append((0, 3 + 2 * kind_id))
                additions.setdefault(max(covered) + 1, []).append((1, 4 + 2 * kind_id))
        if additions:
            expanded: list[tuple[int, tuple[int, ...], int, tuple[int, int] | None]] = []
            for index, row in enumerate(token_rows):
                for _side, marker_id in sorted(additions.get(index, [])):
                    expanded.append((marker_id, (), 5, None))
                expanded.append(row)
            for _side, marker_id in sorted(additions.get(len(token_rows), [])):
                expanded.append((marker_id, (), 5, None))
            token_rows = expanded
        # Candidate boundaries are located only against exact utterance offsets.
        utterance_rows = [(i, row[3]) for i, row in enumerate(token_rows) if row[2] == 5 and row[3] is not None]
        enc_candidates: list[EncodedCandidate] = []
        kinds = kind_ids
        for candidate in candidates:
            inds = [
                i
                for i, span in utterance_rows
                if span is not None and span[0] >= candidate.evidence.start and span[1] <= candidate.evidence.end
            ]
            if inds:
                enc_candidates.append(EncodedCandidate(min(inds), max(inds) + 1, kinds[candidate.kind]))
            else:
                enc_candidates.append(EncodedCandidate(-1, -1, kinds[candidate.kind]))
        return EncodedTurn(
            tokens=tuple(row[0] for row in token_rows),
            chars=tuple(row[1] for row in token_rows),
            segments=tuple(row[2] for row in token_rows),
            offsets=tuple(row[3] or (-1, -1) for row in token_rows),
            candidates=tuple(enc_candidates),
            truncated=truncated,
        )


def _normal(token: str) -> str:
    return _DIGITS.sub("0", token.casefold())


def _all_text(turn: TurnInput) -> tuple[str, ...]:
    texts = [item.text for item in turn.history]
    texts.extend((turn.utterance, turn.last_question.value if turn.last_question else "none"))
    if turn.active_quote is not None:
        texts.append(
            f"quote {turn.active_quote.label} {turn.active_quote.total_extra_minor} "
            f"{turn.active_quote.party_size} {turn.active_quote.departs} "
            f"{turn.active_quote.arrives} {turn.active_quote.stops}"
        )
    texts.append(" ".join(slot.value for slot in turn.state.slots))
    return tuple(texts)


def _part_token_count(parts: list[tuple[str, int, bool]]) -> int:
    return sum(len(_TOKEN.findall(text)) + int(structured or segment == 5) for text, segment, structured in parts)
