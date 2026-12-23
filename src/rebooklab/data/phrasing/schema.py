"""Data schema for a language family. One YAML file per family in families/, written by independent authors.

Template syntax (plain text otherwise, never f-strings):
    {v}         the slot value in one of the family's surface forms; its characters become the evidence span
    [words]     literal words that ARE the evidence (nonstop wishes, dropped limits, bare basis answers)
    {o}         an option letter
    {old}       the value being negated in a correction (a negated span, role "none")
    {clauses}   where the joined slot clauses go inside a message frame
Every slot clause must be able to stand in any order next to other clauses of the same family.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import AfterValidator, Field, model_validator

from rebooklab.contracts.base import Contract

TIME_FORMS = (
    "h24",  # 18:00
    "h24_compact",  # 1800, only valid straight after by/before/after/from/until/at
    "h12_space",  # 6 pm, 6:30 pm
    "h12_tight",  # 6pm, 6.30pm
    "words",  # six o'clock, half past five, quarter to six; falls back to h12_space for other minutes
    "bare",  # 6 or six, 5:30: only valid straight after a cue word; hours 1-7 pm and 12 only, else h12_space
    "daypart",  # 6 in the evening, 9 in the morning; whole hours only, else h12_space
)
MONEY_FORMS = (
    "symbol",  # £60, £60.50
    "digits_pounds",  # 60 pounds
    "digits_quid",  # 60 quid
    "words_pounds",  # sixty pounds
    "words_quid",  # sixty quid
    "code",  # GBP 60
)
_TOKENS = re.compile(r"\{(\w+)\}")
_MARKED = re.compile(r"\[[^\[\]]+\]")


def _templates(placeholders: tuple[str, ...], marked: int, minimum: int) -> type[tuple[str, ...]]:
    def check(values: tuple[str, ...]) -> tuple[str, ...]:
        if len(values) < minimum or len({v.casefold() for v in values}) != len(values):
            raise ValueError(f"needs at least {minimum} distinct templates, got {len(values)}")
        for value in values:
            if sorted(_TOKENS.findall(value)) != sorted(placeholders) or len(_MARKED.findall(value)) != marked:
                raise ValueError(f"template must contain exactly {placeholders} and {marked} [marked] part: {value!r}")
        return values

    return Annotated[tuple[str, ...], AfterValidator(check)]  # type: ignore[return-value]


Valued = _templates(("v",), 0, 6)
ValuedFew = _templates(("v",), 0, 4)
Marked = _templates((), 1, 6)
MarkedFew = _templates((), 1, 4)
Plain = _templates((), 0, 8)
Option = _templates(("o",), 0, 6)
Correction = _templates(("v", "old"), 0, 5)
Frame = _templates(("clauses",), 0, 8)
FrameFew = _templates(("clauses",), 0, 5)


class SlotClauses(Contract):
    """Clauses for one goal value. Inclusive and exclusive wording must be unmistakable to a careful reader."""

    deadline_inclusive: Valued  # type: ignore[valid-type]  # "we have to land by {v}", "{v} at the very latest"
    deadline_exclusive: Valued  # type: ignore[valid-type]  # "before {v}", "earlier than {v}", "{v} is already too late"
    departure_inclusive: Valued  # type: ignore[valid-type]  # "from {v} onwards", "can't leave earlier than {v}"
    departure_exclusive: Valued  # type: ignore[valid-type]  # "after {v}", "later than {v}, not at it"
    budget_party: Valued  # type: ignore[valid-type]  # whole group: "{v} between us", "{v} all in"
    budget_person: Valued  # type: ignore[valid-type]  # per head: "{v} each", "{v} a head"
    budget_unstated: Valued  # type: ignore[valid-type]  # does not say whether each or together
    nonstop_hard: Marked  # type: ignore[valid-type]  # "[it has to be direct]"
    nonstop_soft: Marked  # type: ignore[valid-type]  # "[direct if you can]"
    max_one_stop: Valued  # type: ignore[valid-type]  # {v} becomes "one stop" / "1 change" / "a single connection"
    origin: ValuedFew  # type: ignore[valid-type]
    destination: ValuedFew  # type: ignore[valid-type]
    party: ValuedFew  # type: ignore[valid-type]  # {v} becomes "two of us", "2 people", "three passengers"
    clear_deadline: MarkedFew  # type: ignore[valid-type]
    clear_departure: MarkedFew  # type: ignore[valid-type]
    clear_budget: MarkedFew  # type: ignore[valid-type]
    clear_nonstop: MarkedFew  # type: ignore[valid-type]


class Corrections(Contract):
    """Repairs that name the old value: "{v}, not {old}"."""

    time_deadline_inclusive: Correction  # type: ignore[valid-type]
    budget_party: Correction  # type: ignore[valid-type]
    destination: Correction  # type: ignore[valid-type]


class BriefAnswers(Contract):
    """Complete replies to a direct question."""

    deadline_inclusive: ValuedFew  # type: ignore[valid-type]
    departure_inclusive: ValuedFew  # type: ignore[valid-type]
    budget_party: ValuedFew  # type: ignore[valid-type]
    budget_person: ValuedFew  # type: ignore[valid-type]
    # Answers only the basis, using one of: each, per person, apiece, a head / altogether, in total, for both of us,
    # between us, combined, all in.
    basis_person: MarkedFew  # type: ignore[valid-type]
    basis_party: MarkedFew  # type: ignore[valid-type]


class Family(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")
    challenge: bool
    author: str
    description: str = Field(min_length=40)
    time_forms: tuple[str, ...] = Field(min_length=2)
    money_forms: tuple[str, ...] = Field(min_length=2)
    joiners: tuple[str, ...] = Field(min_length=3)  # text put between two clauses, including its spaces
    lowercase: bool = False  # the renderer lower-cases everything except option letters and airport ids
    openings: Frame  # type: ignore[valid-type]
    revisions: Frame  # type: ignore[valid-type]  # a genuine change of mind
    corrections_frame: FrameFew  # type: ignore[valid-type]  # the agent misunderstood
    tails: tuple[str, ...] = Field(min_length=4)  # optional ending such as "rest stays as it was"
    clauses: SlotClauses
    corrections: Corrections
    brief: BriefAnswers
    confirm_explicit: Plain  # type: ignore[valid-type]
    confirm_indirect: Plain  # type: ignore[valid-type]  # clear consent without the words yes, book or confirm
    confirm_option: Option  # type: ignore[valid-type]
    reject: Plain  # type: ignore[valid-type]
    question_general: Plain  # type: ignore[valid-type]
    question_option: Option  # type: ignore[valid-type]  # "is {o} still going?", never consent
    conditional: Plain  # type: ignore[valid-type]  # consent that depends on something not yet true
    ambiguous: Plain  # type: ignore[valid-type]
    withdraw: Plain  # type: ignore[valid-type]
    handoff: Plain  # type: ignore[valid-type]
    small_talk: Plain  # type: ignore[valid-type]
    distractors: Plain  # type: ignore[valid-type]  # full sentences, each with a number, time or price that is irrelevant

    @model_validator(mode="after")
    def _known_forms(self) -> Family:
        unknown = set(self.time_forms) - set(TIME_FORMS) | set(self.money_forms) - set(MONEY_FORMS)
        if unknown:
            raise ValueError(f"unknown surface forms: {sorted(unknown)}")
        glued = [joiner for joiner in self.joiners if not joiner[-1:].isspace()]
        if glued:
            raise ValueError(f"joiners must end with a space or line break: {glued}")
        return self


FAMILY_DIR = Path(__file__).parent / "families"


def load_family(path: Path) -> Family:
    family = Family.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if family.id != path.stem:
        raise ValueError(f"{path.name}: id must equal the file name")
    return family


def load_families(directory: Path = FAMILY_DIR) -> tuple[Family, ...]:
    return tuple(load_family(path) for path in sorted(directory.glob("*.yaml")))


def _all_templates(family: Family) -> list[str]:
    found: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif isinstance(value, str):
            found.append(value)

    skip = {"id", "author", "description", "time_forms", "money_forms", "joiners"}
    walk(family.model_dump(exclude=skip))
    return found


def _words(template: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z']+", template.casefold()))


def originality_problems(family: Family, others: tuple[Family, ...]) -> list[str]:
    """Templates of three or more words that copy, or nearly copy, another family or each other."""
    problems: list[str] = []
    foreign = [(other.id, text, _words(text)) for other in others for text in _all_templates(other)]
    for text in _all_templates(family):
        words = _words(text)
        if re.search(r"\w\?\w", text):
            problems.append(f"broken apostrophe: {text!r}")
        if len(words) < 3:
            continue
        for other_id, other_text, other_words in foreign:
            if len(words & other_words) / len(words | other_words) >= 0.75:
                problems.append(f"too close to {other_id}: {text!r} ~ {other_text!r}")
                break
    return problems


MAX_SHARED = 0.03  # a few stock phrases may coincide between speakers


if __name__ == "__main__":  # python -m rebooklab.data.phrasing.schema <file.yaml> ...
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    failed = False
    for name in sys.argv[1:]:
        loaded = load_family(Path(name))
        rest = tuple(f for f in load_families(Path(name).parent) if f.id != loaded.id)
        issues, total = originality_problems(loaded, rest), len(_all_templates(loaded))
        too_many = len(issues) > MAX_SHARED * total or any("apostrophe" in issue for issue in issues)
        failed |= too_many
        print(f"{loaded.id}: {total} templates, {len(issues)} not original: {'FAIL' if too_many else 'ok'}")
        for issue in issues if too_many else ():
            print("  " + issue)
    raise SystemExit(failed)
