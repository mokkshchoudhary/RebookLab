"""Seeded fictional worlds: one service day, one disrupted booking, a handful of ways to travel."""

from __future__ import annotations

import hashlib
import random
from itertools import permutations

from rebooklab.contracts.world import Airport, Booking, Leg, LegStatus, WorldSeed

# Invented places, pairwise at least three edits apart. The demo's airports are deliberately absent.
AIRPORT_NAMES = (
    "Ashcombe",
    "Brindle",
    "Coldwater",
    "Dunlin",
    "Eastmarch",
    "Fennick",
    "Glasson",
    "Hollowell",
    "Inverlay",
    "Juniper",
    "Kestrel",
    "Larkfield",
    "Marlowe",
    "Netherby",
    "Oakhurst",
    "Pellworth",
    "Quayside",
    "Ravensby",
    "Stonebury",
    "Thistledown",
    "Umberleigh",
    "Valecrest",
    "Wexcombe",
    "Yarrow",
)
PASSENGERS = ("Ari", "Bea", "Cal", "Dov", "Eli")  # display names only


def is_held_out(origin: str, destination: str) -> bool:
    """About one route in five appears only in the challenge split."""
    return hashlib.sha256(f"{origin}>{destination}".encode()).digest()[0] % 5 == 0


def route_pairs(challenge: bool) -> tuple[tuple[str, str], ...]:
    ids = [name.lower() for name in AIRPORT_NAMES]
    return tuple(pair for pair in permutations(ids, 2) if is_held_out(*pair) is challenge)


def make_world(seed: int, *, challenge: bool = False) -> WorldSeed:
    """2-4 direct services and 3-5 connections, with varied seats, fares and transfer times, and no shocks yet."""
    rng = random.Random(f"{seed}/world")
    origin, destination = rng.choice(route_pairs(challenge))
    names = {name.lower(): name for name in AIRPORT_NAMES}
    others = rng.sample([a for a in names if a not in (origin, destination)], 7)
    start = rng.randrange(420, 601, 30)
    party = rng.choices((1, 2, 3, 4), (0.25, 0.4, 0.2, 0.15))[0]
    prefix = "".join(rng.sample("BCDFGHJKLMNPQRSTVWXZ", 2))
    numbers = iter(rng.sample(range(100, 1000), 16))
    flight, hop = rng.randrange(70, 131, 5), rng.randrange(50, 91, 5)

    def leg(a: str, b: str, departs: int, minutes: int, fare: int, seats: int) -> Leg:
        return Leg(
            id=f"{prefix}{next(numbers)}",
            origin=a,
            destination=b,
            departs=departs,
            arrives=departs + minutes,
            fare_extra_minor=fare,
            seats=seats,
        )

    def seats() -> int:
        return rng.choices((1, 2, 3, 4, 5, 6, 8), (0.12, 0.16, 0.18, 0.2, 0.14, 0.12, 0.08))[0]

    cancelled = leg(origin, destination, start + 60, flight, 0, 0).model_copy(update={"status": LegStatus.CANCELLED})
    legs = [cancelled]
    for _ in range(rng.randint(2, 4)):
        fare = rng.randrange(0, 7001, 100 if rng.random() < 0.4 else 500)
        legs.append(leg(origin, destination, start + rng.randrange(65, 601, 5), flight, fare, seats()))
    for hub in others[: rng.randint(3, 5)]:
        transfer = rng.choices(
            (rng.randrange(35, 151, 5), rng.choice((15, 20, 25, 29, 30)), rng.randrange(180, 246, 5)),
            (0.76, 0.12, 0.12),
        )[0]
        departs = start + rng.randrange(65, min(451, 1436 - start - 2 * hop - transfer), 5)
        fare = rng.randrange(0, 5001, 100 if rng.random() < 0.4 else 500)
        first = leg(origin, hub, departs, hop, fare // 200 * 100, seats())
        legs.append(first)
        legs.append(leg(hub, destination, first.arrives + transfer, hop, fare - fare // 200 * 100, seats()))
    return WorldSeed(
        seed_id=f"world-{seed}",
        start=start,
        airports=tuple(Airport(id=a, name=names[a]) for a in sorted((origin, destination, *others))),
        legs=tuple(sorted(legs, key=lambda item: item.id)),
        bookings=(
            Booking(
                id=f"RB-{seed % 1_000_000:06d}",
                passengers=PASSENGERS[:party],
                origin=origin,
                destination=destination,
                original_leg_id=cancelled.id,
            ),
        ),
    )
