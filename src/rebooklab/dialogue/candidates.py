"""Deterministic value proposal extraction. Candidate roles are assigned by predictors, not here."""

from __future__ import annotations

import re

from rebooklab.contracts.dialogue import Basis, Candidate, CandidateKind, Evidence, Slot, TurnInput

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_WORDS = {**_ONES, **_TENS, "a": 1, "single": 1, "both": 2, "hundred": 100}
_NUMBER = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|"
    r"seven|eight|nine))?"
)
_HOUR = rf"(?:\d{{1,2}}|{_NUMBER})"
_TIME_CUE = r"(?:by|before|after|from|until|till|at|around|past|no\s+later\s+than|at\s+the\s+latest\s+by)"
_FILLER = r"(?:(?:about|around|like)\s+)?"
_BASIS_PHRASES = (
    (r"per\s+person", Basis.PERSON),
    (r"each", Basis.PERSON),
    (r"apiece", Basis.PERSON),
    (r"altogether", Basis.PARTY),
    (r"in\s+total", Basis.PARTY),
    (r"total", Basis.PARTY),
    (r"for\s+both\s+of\s+us", Basis.PARTY),
    (r"for\s+the\s+two\s+of\s+us", Basis.PARTY),
    (r"between\s+us", Basis.PARTY),
    (r"combined", Basis.PARTY),
)


def _evidence(text: str, start: int, end: int) -> Evidence:
    return Evidence(start=start, end=end, text=text[start:end])


def _number(words: str) -> int | None:
    """Parse the supported English cardinal forms once for clocks, money and counts."""
    total = current = 0
    parts = re.split(r"[-\s]+", words.casefold().strip())
    for part in parts:
        if part in {"and"}:
            continue
        if part == "a" and current == 0:
            current = 1
            continue
        if part == "hundred":
            current = max(current, 1) * 100
            continue
        value = _NUMBER_WORDS.get(part)
        if value is None:
            return None
        current += value
    return total + current if current else None


def _hour(token: str) -> int | None:
    return int(token) if token.isdigit() else _number(token)


def _clock(hour: int, minute: int = 0, meridiem: str | None = None, *, explicit_24: bool = False) -> str | None:
    if not 0 <= minute <= 59 or not 0 <= hour <= 23:
        return None
    if meridiem:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if meridiem.casefold().startswith("p") else 0)
    elif not explicit_24 and 1 <= hour <= 7:
        hour += 12
    return f"{hour:02d}:{minute:02d}"


def _edit_distance_one(left: str, right: str) -> bool:
    left, right = left.casefold(), right.casefold()
    if left == right:
        return True
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        differences = [i for i, pair in enumerate(zip(left, right, strict=True)) if pair[0] != pair[1]]
        return len(differences) == 1 or (
            len(differences) == 2
            and differences[1] == differences[0] + 1
            and left[differences[0]] == right[differences[1]]
            and left[differences[1]] == right[differences[0]]
        )
    short, long = (left, right) if len(left) < len(right) else (right, left)
    i = j = edits = 0
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
        else:
            edits += 1
        j += 1
        if edits > 1:
            return False
    return True


def _pounds(raw: str) -> int:
    whole, dot, fraction = raw.replace(",", "").partition(".")
    return int(whole) * 100 + int((fraction + "00")[:2] if dot else "00")


def _extract_amounts(text: str) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    numeric = r"(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    patterns = (
        rf"£\s*{numeric}",
        rf"\bGBP\s*{numeric}\b",
        rf"\b{numeric}\s*GBP\b",
        rf"\b{numeric}\s*(?:pounds?|quid)\b(?!\s+\d)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            out.append((*match.span(), _pounds(match.group(1))))
    word_unit = (
        rf"(?:(?:a|one|two|three|four|five|six|seven|eight|nine)\s+hundred(?:\s+and\s+(?:{_NUMBER}))?|{_NUMBER})"
    )
    for match in re.finditer(rf"\b({word_unit})\s+(?:pounds?|quid)\b", text, re.I):
        value = _number(match.group(1))
        if value is not None:
            out.append((*match.span(), value * 100))
    return out


def _names_option_a(text: str, position: int) -> bool:
    """A capital A is the article only at the start of a sentence (or in shouted text), unless a verb follows it."""
    starts_sentence = not re.search(r"[^\s.!?:;\"'(\[]\s*$", text[:position])
    if starts_sentence or text.isupper():
        verb = (
            r"\s+(?:is|isn't|was|has|gets|does|will|would|works?|looks?|leaves|arrives|sounds|seems|fits|suits|costs|"
            r"takes|please)\b"
        )
        return re.match(verb, text[position + 1 :], re.I) is not None
    return True


def generate_candidates(turn: TurnInput) -> tuple[Candidate, ...]:
    """Return plausible typed values in text order with exact source spans."""
    text = turn.utterance
    found: list[Candidate] = []

    def add(kind: CandidateKind, start: int, end: int, value: str | int) -> None:
        if start < end:
            found.append(Candidate(kind=kind, evidence=_evidence(text, start, end), value=value))

    # One clock grammar handles digital and spoken forms, including optional meridiem.
    core = (
        rf"(?P<clock>\d{{1,4}}(?::|\.)(?:\d{{2}}))|"
        rf"(?P<compact>\d{{3,4}})|"
        rf"(?P<phrase>(?:half\s+past\s+{_HOUR}|quarter\s+(?:past|to)\s+{_HOUR}|"
        rf"(?:ten|twenty|quarter)\s+(?:to|past)\s+{_HOUR}|half\s+{_HOUR}|"
        rf"{_HOUR}\s+(?:thirty|forty-five|forty|fifty)|{_HOUR}\s+o['\u2019]clock|"
        rf"{_HOUR}\s+in\s+the\s+(?:morning|evening)|{_HOUR}))"
    )
    clock_pattern = re.compile(rf"(?<!\w)(?:{core})\s*(?:a\.?m\.?|p\.?m\.?)?(?!\w)", re.I)
    short_time_answer = (
        turn.last_question in (Slot.EARLIEST_DEPARTURE, Slot.ARRIVAL_DEADLINE) and len(text.split()) <= 4
    )
    for match in clock_pattern.finditer(text):
        raw = match.group().strip()
        core_text = raw
        suffix = re.search(r"\s*(a\.?m\.?|p\.?m\.?)$", raw, re.I)
        ampm = suffix.group(1) if suffix else None
        if suffix:
            core_text = raw[: suffix.start()].strip()
        hour: int | None = None
        minute = 0
        value: str | None = None
        clock_match = re.fullmatch(r"(\d{1,4})[:.](\d{2})", core_text)
        compact_match = re.fullmatch(r"(\d{3,4})", core_text)
        if clock_match:
            digits = clock_match.group(1)
            hour, minute = int(digits), int(clock_match.group(2))
            value = _clock(hour, minute, ampm, explicit_24=(len(digits) == 2 and digits.startswith("0")) or hour >= 13)
        elif compact_match:
            digits = compact_match.group(1)
            hour, minute = int(digits[:-2]), int(digits[-2:])
            cue = re.search(rf"{_TIME_CUE}\s+{_FILLER}$", text[: match.start()], re.I)
            if cue or short_time_answer:
                value = _clock(hour, minute, ampm, explicit_24=True)
        else:
            phrase = core_text.casefold().replace("\u2019", "'")
            phrase = re.sub(r"\s+o'clock$", " oclock", phrase)
            relative = re.fullmatch(
                r"(half past|quarter past|quarter to|ten to|twenty to|ten past|twenty past|half)\s+(.+)", phrase
            )
            minutes = re.fullmatch(r"(.+)\s+(thirty|forty-five|forty|fifty)", phrase)
            suffix_phrase = re.fullmatch(r"(.+)\s+(oclock|in the morning|in the evening)", phrase)
            bare_word = not any((relative, minutes, suffix_phrase))
            if relative:
                hour = _hour(relative.group(2))
                form = relative.group(1)
                minute = (
                    30
                    if form.startswith("half")
                    else 15
                    if form == "quarter past"
                    else 45
                    if form == "quarter to"
                    else 50
                    if form == "ten to"
                    else 40
                    if form == "twenty to"
                    else 10
                    if form == "ten past"
                    else 20
                )
                if hour is not None and form in {"quarter to", "ten to", "twenty to"}:
                    hour -= 1
                    if hour == 0:
                        hour = 12
            elif minutes:
                hour = _hour(minutes.group(1))
                minute = {"thirty": 30, "forty-five": 45, "forty": 40, "fifty": 50}[minutes.group(2)]
            elif suffix_phrase:
                hour = _hour(suffix_phrase.group(1))
                if suffix_phrase.group(2) == "in the morning":
                    ampm = "am"
                elif suffix_phrase.group(2) == "in the evening":
                    ampm = "pm"
                if phrase.startswith("half "):
                    minute = 30
            elif bare_word:
                hour = _hour(phrase)
            if hour is not None:
                value = _clock(hour, minute, ampm)
        # Bare numbers and words need a cue or a short answer; full phrases are self-contained.
        bare = re.fullmatch(r"\d{1,2}|" + _NUMBER, core_text, re.I)
        cue = re.search(rf"{_TIME_CUE}\s+{_FILLER}$", text[: match.start()], re.I)
        if value and (not bare or cue or short_time_answer or ampm):
            add(CandidateKind.TIME, *match.span(), value)
    # Modifiers following a bare clock are included by the clock span's equivalent grammar.
    for match in re.finditer(r"\b(?:noon|midday)\b", text, re.I):
        add(CandidateKind.TIME, *match.span(), "12:00")
    for match in re.finditer(
        r"(?<!\w)(\d{1,2}|" + _NUMBER + r")(?:\s+(?:at\s+the\s+latest|or\s+(?:earlier|later)))\b", text, re.I
    ):
        start, end = match.span(1)
        existing = next((c for c in found if c.kind is CandidateKind.TIME and c.evidence.start == start), None)
        if existing:
            found.remove(existing)
            add(CandidateKind.TIME, *match.span(), existing.value)

    for start, end, amount in _extract_amounts(text):
        add(CandidateKind.AMOUNT, start, end, amount)
    if turn.last_question is Slot.MAX_EXTRA_MINOR:
        covered = [(c.evidence.start, c.evidence.end) for c in found if c.kind is CandidateKind.AMOUNT]
        for match in re.finditer(r"(?<![\w£])\d[\d,]*(?:\.\d{1,2})?(?!\w)", text):
            if not any(start <= match.start() < end for start, end in covered):
                add(CandidateKind.AMOUNT, *match.span(), _pounds(match.group()))
    pending = turn.state.slots.get(Slot.MAX_EXTRA_MINOR)
    if pending and pending.basis is None and isinstance(pending.value, int):
        for phrase, _basis in _BASIS_PHRASES:
            for match in re.finditer(r"\b" + phrase + r"\b", text, re.I):
                add(CandidateKind.AMOUNT, *match.span(), pending.value)
        if turn.last_question is Slot.MAX_EXTRA_MINOR and not any(c.kind is CandidateKind.AMOUNT for c in found):
            # An answer to "each or together?" in words outside the list still refers to the pending amount.
            add(CandidateKind.AMOUNT, len(text) - len(text.lstrip()), len(text.rstrip()), pending.value)

    # Match full airport names first; a one-edit full-name match can yield multiple candidates.
    exact_matches: set[tuple[int, int]] = set()
    for airport in turn.airports:
        for match in re.finditer(r"(?<!\w)" + re.escape(airport.id) + r"(?!\w)", text):
            if match.group() == airport.id:
                add(CandidateKind.LOCATION, *match.span(), airport.id)
        for match in re.finditer(r"(?<!\w)" + re.escape(airport.name) + r"(?!\w)", text, re.I):
            add(CandidateKind.LOCATION, *match.span(), airport.id)
            exact_matches.add(match.span())
    for match in re.finditer(r"(?<!\w)[A-Za-z]+(?:\s+[A-Za-z]+)*(?!\w)", text):
        if match.span() in exact_matches:
            continue
        matching = [a for a in turn.airports if _edit_distance_one(match.group(), a.name)]
        for airport in matching:
            add(CandidateKind.LOCATION, *match.span(), airport.id)

    count_num = r"(?:\d+|" + _NUMBER + r"|no)"
    for match in re.finditer(
        rf"\bparty\s+of\s+({count_num})\b|\bthe\s+({count_num})\s+of\s+us\b|\b({count_num})\s+(?:of\s+us|people|passengers|travellers|travelers|persons?)\b",
        text,
        re.I,
    ):
        token = next(group for group in match.groups() if group is not None)
        count = 0 if token.casefold() == "no" else int(token) if token.isdigit() else _number(token)
        if count is not None and 0 <= count <= 9:
            token_span = match.span(next(i for i, group in enumerate(match.groups(), 1) if group is not None))
            add(CandidateKind.COUNT, *token_span, count)
    for match in re.finditer(
        r"\b(?:just\s+me|both\s+of\s+us|me\s+and\s+my\s+(?:mum|mother|dad|father|wife|husband|partner|friend|colleague|daughter|son|sister|brother))\b",
        text,
        re.I,
    ):
        add(CandidateKind.COUNT, *match.span(), 1 if match.group().casefold() == "just me" else 2)
    for match in re.finditer(
        rf"\b(no\s+more\s+than\s+)?({count_num})\s+(?:stops?|connections?|changes?)\b|\b(single)\s+(?:change|stop|connection)\b",
        text,
        re.I,
    ):
        token = match.group(3) or match.group(2) or "zero"
        count = 0 if token.casefold() == "no" else int(token) if token.isdigit() else _number(token)
        if count is not None and 0 <= count <= 9:
            add(CandidateKind.COUNT, *match.span(), count)

    for match in re.finditer(r"\b(?:option|offer)\s+([A-Za-z])\b", text, re.I):
        add(CandidateKind.OPTION, *match.span(1), match.group(1).upper())
    for match in re.finditer(r"\b(?:book|take|choose)\s+([A-Z])\b|\bgo\s+with\s+([A-Z])\b", text):
        add(CandidateKind.OPTION, *match.span(1 if match.group(1) else 2), (match.group(1) or match.group(2)).upper())
    for match in re.finditer(r"\bthe\s+([A-Z])\s+one\b|(?<!\w)([A-Z])(?!\w)", text):
        letter = match.group(1) or match.group(2)
        if letter != "I" and (letter != "A" or match.group(1) or _names_option_a(text, match.start(2))):
            add(CandidateKind.OPTION, *match.span(1 if match.group(1) else 2), letter)

    # For a kind, overlapping parses are one mention: retain the longest evidence span.
    filtered: list[Candidate] = []
    for candidate in sorted(
        found, key=lambda c: (c.evidence.start, -(c.evidence.end - c.evidence.start), c.kind.value, str(c.value))
    ):
        if any(
            old.kind is candidate.kind
            and old.evidence.start == candidate.evidence.start
            and old.evidence.end == candidate.evidence.end
            and old.value == candidate.value
            for old in filtered
        ):
            continue
        if any(
            old.kind is candidate.kind
            and old.evidence.start < candidate.evidence.end
            and candidate.evidence.start < old.evidence.end
            and not (old.evidence.start == candidate.evidence.start and old.evidence.end == candidate.evidence.end)
            for old in filtered
        ):
            continue
        filtered.append(candidate)
    return tuple(sorted(filtered, key=lambda c: (c.evidence.start, c.evidence.end, c.kind.value)))
