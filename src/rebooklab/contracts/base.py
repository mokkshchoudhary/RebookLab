"""Shared primitives. Times are integer minutes since 00:00 UTC on the single service day; money is integer pence."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

DAY_MINUTES = 24 * 60

Minute = Annotated[int, Field(ge=0, lt=DAY_MINUTES)]
Pence = Annotated[int, Field(ge=0)]


class Contract(BaseModel):
    """Immutable, closed model: unknown fields are an error so nothing can be smuggled through a boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def hhmm(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def parse_hhmm(text: str) -> int:
    """Strict HH:MM on the service day. Raises ValueError for anything else, including 24:00."""
    hours, sep, minutes = text.partition(":")
    if sep != ":" or len(hours) != 2 or len(minutes) != 2 or not (hours + minutes).isdecimal():
        raise ValueError(f"not an HH:MM time: {text!r}")
    if int(hours) > 23 or int(minutes) > 59:
        raise ValueError(f"time outside the service day: {text!r}")
    return int(hours) * 60 + int(minutes)


def pounds(minor: int) -> str:
    """£75 for whole pounds, £75.50 otherwise."""
    whole, pence = divmod(minor, 100)
    return f"£{whole}" if pence == 0 else f"£{whole}.{pence:02d}"
