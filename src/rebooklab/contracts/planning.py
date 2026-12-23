"""Constraints, itineraries and the planner's auditable answer."""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from rebooklab.contracts.base import Contract, Minute, Pence
from rebooklab.contracts.world import Leg

# Published ordering of feasible options. Soft preferences come first, then cost, arrival, stops, route id.
TIE_BREAK = ("nonstop preference", "total extra", "arrival time", "number of stops", "route id")


class Constraints(Contract):
    """Resolved limits, computed from DialogueState. None means no limit."""

    origin: str
    destination: str
    party_size: int = Field(ge=1)
    earliest_departure: Minute | None = None
    departure_inclusive: bool = True
    latest_arrival: Minute | None = None
    arrival_inclusive: bool = True
    max_total_extra_minor: Pence | None = None  # always for the whole party
    max_stops: int | None = None  # a hard nonstop requirement becomes 0
    prefer_nonstop: bool = False


class Itinerary(Contract):
    route_id: str  # leg ids joined with "+"
    legs: tuple[Leg, ...] = Field(min_length=1, max_length=2)
    total_extra_minor: Pence  # whole party

    @property
    def departs(self) -> int:
        return self.legs[0].departs

    @property
    def arrives(self) -> int:
        return self.legs[-1].arrives

    @property
    def stops(self) -> int:
        return len(self.legs) - 1

    @property
    def seats(self) -> int:
        return min(leg.seats for leg in self.legs)


class RejectionCode(StrEnum):
    CANCELLED = "cancelled"
    DEPARTED = "departed"  # departs at or before now
    TRANSFER_TOO_SHORT = "transfer_too_short"
    TRANSFER_TOO_LONG = "transfer_too_long"
    TOO_FEW_SEATS = "too_few_seats"
    DEPARTS_TOO_EARLY = "departs_too_early"
    ARRIVES_TOO_LATE = "arrives_too_late"
    OVER_BUDGET = "over_budget"
    TOO_MANY_STOPS = "too_many_stops"


class Rejection(Contract):
    """`actual` and `limit` are in the unit of the rule: minutes, pence, seats or stops."""

    code: RejectionCode
    actual: int | None = None
    limit: int | None = None
    leg_id: str | None = None


class RejectedOption(Contract):
    itinerary: Itinerary
    reasons: tuple[Rejection, ...] = Field(min_length=1)  # every violated rule, in RejectionCode order


class Plan(Contract):
    feasible: tuple[Itinerary, ...]  # best first by TIE_BREAK
    rejected: tuple[RejectedOption, ...]  # sorted by route id
    binding: tuple[
        RejectionCode, ...
    ] = ()  # when nothing is feasible: rules that, if relaxed alone, would free an option

    @property
    def best(self) -> Itinerary | None:
        return self.feasible[0] if self.feasible else None
