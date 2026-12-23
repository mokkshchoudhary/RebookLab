"""General conversion from typed values to the surface forms declared by the schema."""

from __future__ import annotations

from rebooklab.contracts.dialogue import Slot

_SMALL = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def number_words(number: int) -> str:
    """British English whole-number words for 0 through 999."""
    if not 0 <= number <= 999:
        raise ValueError("number words support whole pounds from 0 to 999")
    if number < 20:
        return _SMALL[number]
    if number < 100:
        return _TENS[number // 10] + ("-" + _SMALL[number % 10] if number % 10 else "")
    remainder = number % 100
    return _SMALL[number // 100] + " hundred" + (" and " + number_words(remainder) if remainder else "")


def party_phrase(size: int) -> str:
    if not 1 <= size <= 9:
        raise ValueError("party surface forms support 1 through 9 travellers")
    return "just me" if size == 1 else ("two of us" if size == 2 else f"{number_words(size)} of us")


def surface(value: str | int | bool, slot: Slot, form: str) -> str:
    """Format one value; unsupported form/value pairs use the schema's documented fallback."""
    if slot in (Slot.ARRIVAL_DEADLINE, Slot.EARLIEST_DEPARTURE):
        if not isinstance(value, str):
            raise ValueError("time slot requires HH:MM text")
        hour, minute = map(int, value.split(":"))
        twelve = hour % 12 or 12
        suffix = "am" if hour < 12 else "pm"
        if form == "h24":
            return f"{hour:02d}:{minute:02d}"
        if form == "h24_compact":
            return f"{hour:02d}{minute:02d}"
        if form == "h12_space":
            return f"{twelve}" + (f":{minute:02d}" if minute else "") + f" {suffix}"
        if form == "h12_tight":
            return f"{twelve}" + (f".{minute:02d}" if minute else "") + suffix
        if form == "words":
            if not 8 <= hour < 20:  # "nine o'clock" is taken as the morning, so say pm late in the evening
                return surface(value, slot, "h12_space")
            if minute == 0:
                return f"{number_words(twelve)} o'clock"
            if minute == 30:
                return f"half past {number_words(twelve)}"
            if minute == 15:
                return f"quarter past {number_words(twelve)}"
            if minute == 45:
                return f"quarter to {number_words((twelve % 12) + 1)}"
            return surface(value, slot, "h12_space")
        if form == "bare":
            if minute == 0 and (hour == 12 or 13 <= hour <= 19):
                return number_words(twelve)
            if minute and (hour == 12 or 13 <= hour <= 19):
                return f"{twelve}:{minute:02d}"
            return surface(value, slot, "h12_space")
        if form == "daypart":
            if minute == 0:
                return f"{twelve} in the {'morning' if hour < 12 else 'evening'}"
            return surface(value, slot, "h12_space")
        raise ValueError(f"unknown time form: {form}")
    if slot is Slot.MAX_EXTRA_MINOR:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("budget requires nonnegative integer pence")
        pounds, pence = divmod(value, 100)
        if form == "symbol":
            return f"£{pounds}" + (f".{pence:02d}" if pence else "")
        # The schema documents pence as supported only by symbol form.
        if pence:
            return f"£{pounds}.{pence:02d}"
        if form == "digits_pounds":
            return f"{pounds} pounds"
        if form == "digits_quid":
            return f"{pounds} quid"
        if form == "words_pounds":
            return f"{number_words(pounds)} pounds" if pounds <= 999 else f"{pounds} pounds"
        if form == "words_quid":
            return f"{number_words(pounds)} quid" if pounds <= 999 else f"{pounds} quid"
        if form == "code":
            return f"GBP {pounds}"
        raise ValueError(f"unknown money form: {form}")
    if slot is Slot.PARTY_SIZE:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("party size must be an integer")
        return party_phrase(value)
    if slot is Slot.MAX_STOPS:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("stops must be an integer")
        return {0: "no stops", 1: "one stop", 2: "2 stops"}.get(value, f"{value} stops")
    return str(value)
