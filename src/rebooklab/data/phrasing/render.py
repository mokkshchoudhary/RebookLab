"""YAML-driven passenger language rendering with evidence offsets from construction."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping
from dataclasses import dataclass

from rebooklab.contracts.dialogue import (
    AirportName,
    Basis,
    BookingFacts,
    Decision,
    Evidence,
    Intent,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
)
from rebooklab.contracts.scenario import Tag
from rebooklab.data.phrasing.acts import Act
from rebooklab.data.phrasing.builder import Piece, tidy
from rebooklab.data.phrasing.schema import Family
from rebooklab.data.phrasing.surface import number_words, surface
from rebooklab.dialogue.candidates import generate_candidates


@dataclass(frozen=True, slots=True)
class Rendered:
    utterance: str
    evidence: dict[Slot, Evidence]
    option_evidence: Evidence | None
    negated_spans: dict[Slot, Evidence]
    distractor_spans: tuple[Evidence, ...]
    tags: tuple[Tag, ...]
    template_ids: tuple[str, ...]


# Wording that is only true for a party of that size.
_HEADCOUNT = {
    2: re.compile(r"\b(?:both|two|pair|couple|2)\b", re.IGNORECASE),
    3: re.compile(r"\b(?:three|trio|3)\b", re.IGNORECASE),
    4: re.compile(r"\b(?:four|4)\b", re.IGNORECASE),
}


def _pick(
    values: tuple[str, ...], rng: random.Random, force: Mapping[str, int] | None, key: str, party: int = 2
) -> tuple[str, int]:
    if not values:
        raise ValueError(f"family has no templates for {key}")
    usable = [
        i
        for i, value in enumerate(values)
        if not any(size != party and words.search(value) for size, words in _HEADCOUNT.items())
    ] or range(len(values))
    index = force[key] if force is not None and key in force else rng.choice(usable)
    if not 0 <= index < len(values):
        raise IndexError(f"forced template index {index} is invalid for {key}")
    return values[index], index


def _value(
    change: SlotChange, family: Family, rng: random.Random, airports: tuple[AirportName, ...], template: str = ""
) -> str:
    value = change.value
    if change.slot in (Slot.ORIGIN, Slot.DESTINATION):
        airport = next((item for item in airports if item.id == value), None)
        return airport.name if airport else str(value)
    if change.slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE):
        raw = str(value)
        form, _ = _pick(family.time_forms, rng, None, "time_forms")
        prefix = template.split("{v}", 1)[0]
        if form in {"bare", "h24_compact"} and not re.search(r"\b(?:by|before|after|from|until|at)\s*$", prefix, re.I):
            permitted = tuple(item for item in family.time_forms if item not in {"bare", "h24_compact"})
            form = rng.choice(permitted) if permitted else "h12_space"
        return surface(raw, change.slot, form)
    if change.slot is Slot.MAX_EXTRA_MINOR:
        form, _ = _pick(family.money_forms, rng, None, "money_forms")
        return surface(value if isinstance(value, int) else 0, change.slot, form)
    if change.slot is Slot.PARTY_SIZE:
        return surface(value if isinstance(value, int) else 1, change.slot, "party")
    if change.slot is Slot.MAX_STOPS:
        return rng.choice(("one stop", "1 change", "a single connection")) if value == 1 else "no stops"
    return str(value)


def _edit_distance_one(left: str, right: str) -> bool:
    a, b = left.casefold(), right.casefold()
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = errors = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        else:
            errors += 1
            if errors > 1:
                return False
            if len(a) == len(b):
                i += 1
            j += 1
    return errors + int(j < len(b) or i < len(a)) == 1


def _location_typo(
    text: str, airport_id: str, airports: tuple[AirportName, ...], rng: random.Random, rate: float
) -> str:
    if len(text) < 5 or rng.random() >= rate:
        return text
    names = [item.name for item in airports if item.id != airport_id]
    candidates: list[str] = []
    for index in range(len(text)):
        for replacement in "abcdefghijklmnopqrstuvwxyz":
            if replacement == text[index].casefold():
                continue
            candidate = text[:index] + replacement + text[index + 1 :]
            if all(not _edit_distance_one(candidate, name) for name in names):
                candidates.append(candidate)
    return rng.choice(candidates) if candidates else text


_NEIGHBOURS = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        [
            "sq",
            "vn",
            "xv",
            "sf",
            "wr",
            "dg",
            "fh",
            "gj",
            "uo",
            "hk",
            "jl",
            "ko",
            "nk",
            "bm",
            "ip",
            "o",
            "wa",
            "et",
            "ad",
            "ry",
            "yi",
            "cb",
            "qe",
            "zc",
            "tu",
            "xa",
        ],
        strict=True,
    )
)
_NUMBER_WORDS = {word for number in range(1000) for word in number_words(number).replace("-", " ").split()}
_PROTECTED_WORDS = _NUMBER_WORDS | {
    "by",
    "before",
    "after",
    "from",
    "until",
    "at",
    "no",
    "not",
    "never",
    "neither",
    "without",
    "dont",
    "don't",
    "cant",
    "can't",
    "each",
    "person",
    "people",
    "apiece",
    "head",
    "altogether",
    "total",
    "both",
    "combined",
    "between",
    "us",
    "all",
    "per",
    "pounds",
    "quid",
    "gbp",
}


def _mistype(word: str, rng: random.Random) -> str:
    chars = list(word)
    index = rng.randrange(len(chars) - 1)
    operation = rng.choice(("drop", "double", "swap", "neighbour"))
    if operation == "drop":
        del chars[index]
    elif operation == "double":
        chars.insert(index, chars[index])
    elif operation == "swap":
        chars[index], chars[index + 1] = chars[index + 1], chars[index]
    else:
        chars[index] = rng.choice(_NEIGHBOURS[chars[index].casefold()])
    return "".join(chars)


def _with_typos(pieces: list[Piece], rng: random.Random) -> list[Piece]:
    """Mistype one ordinary word, sometimes two, outside every evidence span."""
    eligible = [
        (number, match.start(), match.end())
        for number, piece in enumerate(pieces)
        if not piece.evidence
        for match in re.finditer(r"(?<![A-Za-z'])[A-Za-z]{5,}(?![A-Za-z'])", piece.text)
        if match.group().casefold() not in _PROTECTED_WORDS and not match.group().isupper()
    ]
    chosen = rng.sample(eligible, min(len(eligible), rng.choice((1, 1, 1, 2))))
    result = list(pieces)
    for number, start, end in sorted(chosen, reverse=True):
        piece = result[number]
        text = piece.text[:start] + _mistype(piece.text[start:end], rng) + piece.text[end:]
        result[number] = Piece(text, piece.evidence, piece.label)
    return result


def _clause_key(change: SlotChange) -> str:
    if change.operation is SlotOp.CLEAR:
        return {
            Slot.ARRIVAL_DEADLINE: "clear_deadline",
            Slot.EARLIEST_DEPARTURE: "clear_departure",
            Slot.MAX_EXTRA_MINOR: "clear_budget",
            Slot.NONSTOP: "clear_nonstop",
        }.get(change.slot, "clear_deadline")
    if change.slot is Slot.ARRIVAL_DEADLINE:
        return "deadline_" + (
            "exclusive" if change.comparison and change.comparison.value == "exclusive" else "inclusive"
        )
    if change.slot is Slot.EARLIEST_DEPARTURE:
        return "departure_" + (
            "exclusive" if change.comparison and change.comparison.value == "exclusive" else "inclusive"
        )
    if change.slot is Slot.MAX_EXTRA_MINOR:
        return "budget_" + (
            "person" if change.basis is Basis.PERSON else "party" if change.basis is Basis.PARTY else "unstated"
        )
    if change.slot is Slot.NONSTOP:
        return "nonstop_hard" if change.modality and change.modality.value == "hard" else "nonstop_soft"
    return {
        Slot.ORIGIN: "origin",
        Slot.DESTINATION: "destination",
        Slot.PARTY_SIZE: "party",
        Slot.MAX_STOPS: "max_one_stop",
    }[change.slot]


def _correction_key(change: SlotChange) -> str:
    if change.slot is Slot.ARRIVAL_DEADLINE:
        return "time_deadline_inclusive"
    if change.slot is Slot.MAX_EXTRA_MINOR:
        return "budget_party"
    if change.slot is Slot.DESTINATION:
        return "destination"
    return _clause_key(change)


def _template_pieces(
    template: str,
    *,
    value: str | None = None,
    option: str | None = None,
    old: str | None = None,
    label: str | None = None,
) -> list[Piece]:
    pieces: list[Piece] = []
    cursor = 0
    pattern = re.compile(r"\{(v|o|old)\}|\[([^\]]+)\]")
    for match in pattern.finditer(template):
        if match.start() > cursor:
            pieces.append(Piece(template[cursor : match.start()]))
        token, marked = match.group(1), match.group(2)
        if marked is not None:
            pieces.append(Piece(marked, True, label))
        elif token == "v" and value is not None:
            pieces.append(Piece(value, True, label))
        elif token == "o" and option is not None:
            pieces.append(Piece(option.upper(), True, "option"))
        elif token == "old" and old is not None:
            pieces.append(Piece(old, True, "old:" + label if label else "old"))
        cursor = match.end()
    if cursor < len(template):
        pieces.append(Piece(template[cursor:]))
    return pieces


def render(
    act: Act,
    family: Family,
    rng: random.Random,
    airports: tuple[AirportName, ...],
    force: Mapping[str, int] | None = None,
    typo_rate: float = 0.12,
    party: int = 2,
) -> Rendered:
    """Render an act using only family YAML templates plus typed value surfaces.

    ``force`` keys are fields such as ``openings`` or ``clauses.budget_party`` and values are
    zero-based indexes. Every selected template is recorded as ``file.field.index``.
    """
    pieces: list[Piece] = []
    template_ids: list[str] = []
    tags: list[Tag] = []
    noisy = rng.random() < typo_rate  # a property of the whole utterance: most people type cleanly

    def template(field: str, values: tuple[str, ...]) -> str:
        chosen, index = _pick(values, rng, force, field, party)
        template_ids.append(f"{family.id}.yaml:{field}:{index}")
        return chosen

    if act.brief_answer and act.changes:
        change = act.changes[0]
        key = (
            "basis_person"
            if change.slot is Slot.MAX_EXTRA_MINOR and change.basis is Basis.PERSON
            else "basis_party"
            if change.slot is Slot.MAX_EXTRA_MINOR and change.basis is Basis.PARTY
            else _clause_key(change)
        )
        chosen = template("brief." + key, getattr(family.brief, key))
        if "{v}" in chosen:
            brief_value = _value(change, family, rng, airports)
            pieces.extend(_template_pieces(chosen, value=brief_value, label=change.slot.value))
        else:
            pieces.extend(_template_pieces(chosen))
        text, spans = tidy(pieces, lowercase=family.lowercase)
        marked = next((span for span in spans if span), None)
        return Rendered(text, {change.slot: marked} if marked else {}, None, {}, (), (), tuple(template_ids))

    # Introductory message frame or reply template.
    frame_field: str | None = None
    if act.intent is Intent.REQUEST:
        frame_field = "openings" if act.is_opening else "revisions"
        frame = template(frame_field, getattr(family, frame_field))
    elif act.intent in (Intent.REVISE, Intent.CORRECT):
        frame_field = "corrections_frame" if act.intent is Intent.CORRECT else "revisions"
        frame = template(frame_field, getattr(family, frame_field))
        tags.append(Tag.REVISION if act.intent is Intent.REVISE else Tag.CORRECTION)
    else:
        field = {
            Intent.CONFIRM: "conditional" if act.decision is Decision.CONDITIONAL else f"confirm_{act.consent_style}",
            Intent.REJECT: "reject",
            Intent.QUESTION: "question_option" if act.option_ref else "question_general",
            Intent.AMBIGUOUS: "ambiguous",
            Intent.WITHDRAW: "withdraw",
            Intent.HANDOFF: "handoff",
            Intent.OTHER: "small_talk",
        }[act.intent]
        values = getattr(family, field)
        reply = template(field, values)
        pieces.extend(_template_pieces(reply, option=act.option_ref))
        if act.decision is Decision.CONDITIONAL:
            tags.append(Tag.CONDITIONAL_CONSENT)
        if act.intent is Intent.AMBIGUOUS:
            tags.append(Tag.AMBIGUOUS_REPLY)
        if act.intent is Intent.WITHDRAW:
            tags.append(Tag.WITHDRAWN)
        if act.intent is Intent.HANDOFF:
            tags.append(Tag.HANDOFF)
        frame = ""

    if frame:
        ordered = list(act.changes)
        rng.shuffle(ordered)
        clause_pieces: list[list[Piece]] = []
        for change in ordered:
            key = _clause_key(change)
            chosen = template("clauses." + key, getattr(family.clauses, key))
            value: str | None = _value(change, family, rng, airports, chosen) if "{v}" in chosen else None
            if change.slot in (Slot.ORIGIN, Slot.DESTINATION) and isinstance(change.value, str):
                suffix = chosen.split("{v}", 1)[1] if "{v}" in chosen else ""
                # The shared candidate grammar can recover a fuzzy name when punctuation
                # closes the name; otherwise retain its exact spelling for reliable parsing.
                if suffix and suffix[0] in ",.;:!?)]":
                    value = _location_typo(value or "", change.value, airports, rng, 0.5 if noisy else 0.0)
            clause_pieces.append(_template_pieces(chosen, value=value, label=change.slot.value))
            if (
                change.slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE)
                and change.comparison
                and change.comparison.value == "exclusive"
            ):
                tags.append(Tag.STRICT_DEADLINE)
            if change.slot is Slot.MAX_EXTRA_MINOR and change.basis is Basis.PERSON:
                tags.append(Tag.PER_PERSON_BUDGET)
        joined: list[Piece] = []
        for index, clause in enumerate(clause_pieces):
            if index:
                joined.append(Piece(rng.choice(family.joiners)))
            joined.extend(clause)
        frame = frame.replace("{clauses}", "".join(piece.text for piece in joined))
        # Preserve the clause evidence as they are inserted into the frame.
        clause_text = "".join(piece.text for piece in joined)
        # `frame` currently contains the joined text; map it by locating each clause in order.
        position = frame.find(clause_text) if clause_text else -1
        if position < 0:
            pieces.extend(_template_pieces(frame))
        else:
            prefix = frame[:position]
            suffix = frame[position + len(clause_text) :]
            pieces.extend(_template_pieces(prefix))
            for item in joined:
                pieces.append(item)
            pieces.extend(_template_pieces(suffix))

    # A passenger may approve while revising a limit; keep both meanings in the same utterance.
    if not frame and act.changes:
        ordered = list(act.changes)
        rng.shuffle(ordered)
        reply_joined: list[Piece] = []
        for index, change in enumerate(ordered):
            key = _clause_key(change)
            chosen = template("clauses." + key, getattr(family.clauses, key))
            reply_value: str | None = _value(change, family, rng, airports, chosen) if "{v}" in chosen else None
            if change.slot in (Slot.ORIGIN, Slot.DESTINATION) and isinstance(change.value, str):
                suffix = chosen.split("{v}", 1)[1] if "{v}" in chosen else ""
                if suffix and suffix[0] in ",.;:!?)]":
                    reply_value = _location_typo(reply_value or "", change.value, airports, rng, 0.5 if noisy else 0.0)
            if index:
                reply_joined.append(Piece(rng.choice(family.joiners)))
            reply_joined.extend(_template_pieces(chosen, value=reply_value, label=change.slot.value))
            if (
                change.slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE)
                and change.comparison
                and change.comparison.value == "exclusive"
            ):
                tags.append(Tag.STRICT_DEADLINE)
            if change.slot is Slot.MAX_EXTRA_MINOR and change.basis is Basis.PERSON:
                tags.append(Tag.PER_PERSON_BUDGET)
        pieces.append(Piece(" "))
        pieces.extend(reply_joined)

    # Corrections name the old value and preserve a separate negated span.
    for slot, old_value in act.corrected:
        change = next(change for change in act.changes if change.slot is slot)
        key = _correction_key(change)
        chosen = template("corrections." + key, getattr(family.corrections, key))
        old = (
            surface(
                old_value,
                slot,
                family.time_forms[0] if slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE) else "symbol",
            )
            if slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE, Slot.MAX_EXTRA_MINOR)
            else str(next((a.name for a in airports if a.id == old_value), old_value))
        )
        pieces.append(Piece(" "))
        pieces.extend(_template_pieces(chosen, value=_value(change, family, rng, airports), old=old, label=slot.value))

    # Optional tail only attaches to non-opening messages. Distractors can precede or follow it.
    if not act.is_opening and rng.random() < 0.35:
        tail = template("tails", family.tails)
        pieces.append(Piece(" "))
        pieces.extend(_template_pieces(tail))
    if act.distractors:
        distractor = template("distractors", family.distractors)
        if rng.choice((True, False)):
            pieces.insert(0, Piece(distractor + " ", True, "distractor"))
        else:
            pieces.append(Piece(" " + distractor, True, "distractor"))
        tags.append(Tag.IRRELEVANT_NUMBER)

    if noisy:
        pieces = _with_typos(pieces, rng)
        tags.append(Tag.TYPO)
    text, spans = tidy(pieces, lowercase=family.lowercase)
    if airports:
        booking = BookingFacts(origin=airports[0].id, destination=airports[-1].id, party_size=1)
        turn = TurnInput(utterance=text, booking=booking, airports=airports)
        parsed = generate_candidates(turn)
        for slot in (Slot.ORIGIN, Slot.DESTINATION):
            evidence_span = next(
                (span for piece, span in zip(pieces, spans, strict=True) if piece.label == slot.value and span), None
            )
            location_change = next((item for item in act.changes if item.slot is slot), None)
            if evidence_span is None or location_change is None:
                continue
            if any(
                candidate.evidence == evidence_span and candidate.value == location_change.value for candidate in parsed
            ):
                continue
            airport = next((item for item in airports if item.id == location_change.value), None)
            if airport is None:
                continue
            pieces = [
                Piece(airport.name, piece.evidence, piece.label) if piece.label == slot.value else piece
                for piece in pieces
            ]
            text, spans = tidy(pieces, lowercase=family.lowercase)
            turn = turn.model_copy(update={"utterance": text})
            parsed = generate_candidates(turn)
    evidence: dict[Slot, Evidence] = {}
    option_evidence = None
    negated: dict[Slot, Evidence] = {}
    distractor_spans: list[Evidence] = []
    for piece, span in zip(pieces, spans, strict=True):
        if span is None or piece.label is None:
            continue
        if piece.label == "option":
            option_evidence = span
        elif piece.label == "distractor":
            distractor_spans.append(span)
        elif piece.label.startswith("old:"):
            negated[Slot(piece.label[4:])] = span
        else:
            evidence[Slot(piece.label)] = span
    if len(text) > 500:
        raise ValueError("rendered utterance exceeds 500 characters")
    return Rendered(
        text,
        evidence,
        option_evidence,
        negated,
        tuple(distractor_spans),
        tuple(dict.fromkeys(tags)),
        tuple(template_ids),
    )
