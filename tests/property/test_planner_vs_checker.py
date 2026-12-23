from __future__ import annotations

from itertools import product

from hypothesis import given, settings
from hypothesis import strategies as st

from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import Leg, LegStatus
from rebooklab.evaluation.checker import best_routes, check_itinerary
from rebooklab.planning.planner import plan

WorldCase = tuple[tuple[Leg, ...], Constraints, int]


@st.composite
def worlds(draw: st.DrawFn) -> WorldCase:
    airport_count = draw(st.integers(min_value=3, max_value=5))
    airport_ids = tuple(f"A{index}" for index in range(airport_count))
    origin, destination = airport_ids[:2]
    middle = airport_ids[2]
    transfer = draw(st.sampled_from((29, 30, 31, 179, 180, 181)))
    core_first = Leg(
        id="L00",
        origin=origin,
        destination=middle,
        departs=500,
        arrives=600,
        fare_extra_minor=draw(st.integers(0, 5000)),
        seats=draw(st.integers(0, 4)),
        status=draw(st.sampled_from(tuple(LegStatus))),
    )
    core_second = Leg(
        id="L01",
        origin=middle,
        destination=destination,
        departs=600 + transfer,
        arrives=750 + transfer,
        fare_extra_minor=draw(st.integers(0, 5000)),
        seats=draw(st.integers(0, 4)),
        status=draw(st.sampled_from(tuple(LegStatus))),
    )
    extra_count = draw(st.integers(min_value=0, max_value=7))
    extras = []
    for index in range(extra_count):
        start, end = draw(st.sampled_from(tuple(product(airport_ids, repeat=2))))
        if start == end:
            end = airport_ids[(airport_ids.index(start) + 1) % airport_count]
        depart = draw(st.integers(min_value=350, max_value=1250))
        extras.append(
            Leg(
                id=f"L{index + 2:02}",
                origin=start,
                destination=end,
                departs=depart,
                arrives=depart + draw(st.integers(1, 180)),
                fare_extra_minor=draw(st.integers(0, 5000)),
                seats=draw(st.integers(0, 5)),
                status=draw(st.sampled_from(tuple(LegStatus))),
            )
        )
    now = draw(st.integers(min_value=300, max_value=1000))
    party = draw(st.integers(min_value=1, max_value=5))
    constraints = Constraints(
        origin=origin,
        destination=destination,
        party_size=party,
        earliest_departure=draw(st.one_of(st.none(), st.integers(300, 1200))),
        departure_inclusive=draw(st.booleans()),
        latest_arrival=draw(st.one_of(st.none(), st.integers(500, 1400))),
        arrival_inclusive=draw(st.booleans()),
        max_total_extra_minor=draw(st.one_of(st.none(), st.integers(0, 30_000))),
        max_stops=draw(st.one_of(st.none(), st.integers(0, 2))),
        prefer_nonstop=draw(st.booleans()),
    )
    return (core_first, core_second, *extras), constraints, now


@settings(max_examples=320, deadline=None)
@given(world=worlds())
def test_planner_matches_independent_checker_for_all_candidate_routes(world: WorldCase) -> None:
    legs, constraints, now = world
    result = plan(legs, constraints, now)
    by_id = {leg.id: leg for leg in legs}
    for route_length in (1, 2):
        for route in product(tuple(by_id), repeat=route_length):
            route_legs = tuple(by_id[leg_id] for leg_id in route)
            checker_accepts = check_itinerary(route_legs, constraints, now) == []
            planner_accepts = route in {tuple(leg.id for leg in item.legs) for item in result.feasible}
            assert planner_accepts == checker_accepts, (route, check_itinerary(route_legs, constraints, now), result)

    best = best_routes(legs, constraints, now)
    assert (result.best is None) == (not best)
    if result.best is not None:
        assert tuple(leg.id for leg in result.best.legs) in best
