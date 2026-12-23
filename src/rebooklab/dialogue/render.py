"""Short deterministic replies rendered from verified simulator and constraint facts."""

from __future__ import annotations

import re
from collections.abc import Iterable
from itertools import pairwise

from rebooklab.contracts.agent import OptionView
from rebooklab.contracts.base import hhmm
from rebooklab.contracts.dialogue import Slot, SlotDiff, SlotValue
from rebooklab.contracts.planning import Itinerary, RejectionCode
from rebooklab.contracts.world import Quote, Replacement


def money(minor: int) -> str:
    whole, pence = divmod(minor, 100)
    symbol = chr(0x00A3)
    return f"{symbol}{whole}" if pence == 0 else f"{symbol}{whole}.{pence:02d}"


UNVERIFIED = "I could not check this answer against the flight data. Please use the details shown next to it."


def facts_for(itineraries: Iterable[Itinerary], amounts: Iterable[int] = ()) -> set[str]:
    """The times, flights, connection lengths and amounts that a reply may name."""
    facts = {money(amount) for amount in amounts}
    for itinerary in itineraries:
        facts.add(money(itinerary.total_extra_minor))
        for leg in itinerary.legs:
            facts.update((leg.id, hhmm(leg.departs), hhmm(leg.arrives)))
        for first, second in pairwise(itinerary.legs):
            facts.add(f"{second.departs - first.arrives} minutes")
    return facts


def verify_reply(reply: str, facts: Iterable[str]) -> None:
    """Reject an amount, a time, a flight or a number of minutes that is not a known fact."""
    named = re.findall(r"\u00a3\d+(?:\.\d{2})?|\b\d{2}:\d{2}\b|\b[A-Z]{2,5}\d{2,5}\b|\b\d+ minutes\b", reply)
    unknown = set(named) - set(facts)
    if unknown:
        raise ValueError(f"reply contains unverified facts: {sorted(unknown)}")


def offer_text(label: str, itinerary: Itinerary, airports: dict[str, str]) -> str:
    legs = itinerary.legs
    route = " then ".join(f"{leg.id} {hhmm(leg.departs)} to {hhmm(leg.arrives)}" for leg in legs)
    connection = ""
    if len(legs) == 2:
        layover = legs[1].departs - legs[0].arrives
        connection = f" Change at {airports.get(legs[0].destination, legs[0].destination)} for {layover} minutes."
    return (
        f"Option {label}: {route}.{connection} Total for the party: {money(itinerary.total_extra_minor)}. "
        "No seats have been booked."
    )


def clarification_text(slot: Slot | None, label: str | None, party: int | None, amount: int | None) -> str:
    if slot is Slot.MAX_EXTRA_MINOR:
        return "Is that amount for the whole party or per person?"
    if slot is Slot.ARRIVAL_DEADLINE:
        return "What is your latest arrival time?"
    if slot is Slot.EARLIEST_DEPARTURE:
        return "What is your earliest departure time?"
    if slot is Slot.ORIGIN:
        return "Which airport should the replacement leave from?"
    if slot is Slot.DESTINATION:
        return "Which airport should the replacement arrive at?"
    if slot is Slot.PARTY_SIZE:
        return "The booking has a fixed passenger count. Should I continue with the booked party?"
    if slot in (Slot.NONSTOP, Slot.MAX_STOPS):
        return "Do you require a nonstop flight, or is a connection acceptable?"
    if label is not None:
        detail = f"Option {label} for {party} passengers at {money(amount or 0)}. "
        return detail + "Do you approve this exact offer? No seats have been booked."
    return "Could you clarify what you would like me to change? No seats have been booked."


def rejection_summary(codes: Iterable[RejectionCode]) -> str:
    labels = {
        RejectionCode.TOO_FEW_SEATS: "not enough seats",
        RejectionCode.ARRIVES_TOO_LATE: "misses the arrival deadline",
        RejectionCode.OVER_BUDGET: "exceeds the budget",
        RejectionCode.TOO_MANY_STOPS: "has too many stops",
        RejectionCode.CANCELLED: "is cancelled",
        RejectionCode.DEPARTED: "has already departed",
        RejectionCode.TRANSFER_TOO_SHORT: "has too short a connection",
        RejectionCode.TRANSFER_TOO_LONG: "has too long a connection",
        RejectionCode.DEPARTS_TOO_EARLY: "departs too early",
    }
    return ", ".join(dict.fromkeys(labels[code] for code in codes)) or "no route meets the constraints"


def alternatives_text(options: Iterable[OptionView], selected_label: str) -> str:
    details = []
    for option in options:
        if option.feasible or option.label == selected_label:
            continue
        reasons = rejection_summary(reason.code for reason in option.rejections)
        details.append(f"Option {option.label} is out: {reasons}.")
    return " ".join(details)


def change_summary(diff: Iterable[SlotDiff]) -> str:
    names = {
        Slot.ORIGIN: "origin",
        Slot.DESTINATION: "destination",
        Slot.PARTY_SIZE: "party size",
        Slot.EARLIEST_DEPARTURE: "earliest departure",
        Slot.ARRIVAL_DEADLINE: "arrival deadline",
        Slot.MAX_EXTRA_MINOR: "budget",
        Slot.NONSTOP: "direct-flight preference",
        Slot.MAX_STOPS: "maximum stops",
    }
    changed = [names[item.slot] for item in diff if item.changed]
    return f"Changed: {', '.join(changed)}." if changed else ""


def understood_slot(slot: Slot, value: SlotValue) -> str:
    raw = value.value
    if slot is Slot.ARRIVAL_DEADLINE:
        return f"arrival by {raw}"
    if slot is Slot.EARLIEST_DEPARTURE:
        return f"departure from {raw}"
    if slot is Slot.MAX_EXTRA_MINOR:
        return f"a budget of {money(int(raw))}"
    names = {
        Slot.ORIGIN: "origin",
        Slot.DESTINATION: "destination",
        Slot.PARTY_SIZE: "party size",
        Slot.NONSTOP: "direct flight preference",
        Slot.MAX_STOPS: "maximum stops",
    }
    return f"{names[slot]} {raw}"


def render_reply(
    action: str,
    *,
    label: str | None = None,
    itinerary: Itinerary | None = None,
    airports: dict[str, str] | None = None,
    party: int | None = None,
    amount: int | None = None,
    slot: Slot | None = None,
    reason: str = "",
) -> str:
    if action == "offer" and label and itinerary:
        return offer_text(label, itinerary, airports or {})
    if action == "clarify":
        if reason:
            return f"I understood {reason}. Is that right?"
        return clarification_text(slot, label, party, amount)
    if action == "booked":
        return "The replacement is already booked. Nothing else was changed."
    if action == "infeasible":
        return f"I cannot find a feasible itinerary: {reason}. No seats have been booked."
    if action == "answer":
        return reason + (" No seats have been booked." if label else "")
    if action == "closed":
        return "Understood. I have closed this rebooking request."
    if action == "handoff":
        return "I cannot safely resolve this request. I am handing it to an operator."
    if action == "unresolved":
        return "I could not verify the result within the available action budget. Please check with an operator."
    return reason or "No seats have been booked."


def failed_attempt_text(label: str, error: str) -> str:
    reasons = {
        "insufficient_seats": "not enough seats were left",
        "inventory_changed": "availability changed",
        "price_changed": "the fare changed",
        "quote_expired": "the offer expired",
        "leg_cancelled": "a flight was cancelled",
    }
    return f"Option {label} was not booked: {reasons.get(error, error.replace('_', ' '))}."


def booked_text(
    label: str,
    replacement: Replacement,
    quote: Quote,
    itinerary: Itinerary,
    minutes_spare: int | None,
    unused_budget: int | None,
) -> str:
    route = " then ".join(f"{leg.id} {hhmm(leg.departs)} to {hhmm(leg.arrives)}" for leg in itinerary.legs)
    spare = f" {minutes_spare} minutes to spare." if minutes_spare is not None else ""
    budget = f" {money(unused_budget)} remains unused." if unused_budget is not None else ""
    return (
        f"Booked Option {label}: {route}. Arrival {hhmm(itinerary.arrives)} for "
        f"{len(replacement.passengers)} passengers. Total paid: {money(quote.total_extra_minor)}."
        f"{spare}{budget}"
    )
