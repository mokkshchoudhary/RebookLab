from rebooklab.contracts.planning import Constraints, RejectionCode
from rebooklab.contracts.world import Leg, LegStatus
from rebooklab.planning.planner import build_itinerary, plan


def leg(
    identifier: str,
    origin: str,
    destination: str,
    departs: int,
    arrives: int,
    fare: int = 0,
    seats: int = 5,
) -> Leg:
    return Leg(
        id=identifier,
        origin=origin,
        destination=destination,
        departs=departs,
        arrives=arrives,
        fare_extra_minor=fare,
        seats=seats,
    )


def demo_legs() -> tuple[Leg, ...]:
    return (
        leg("RL101", "ALD", "BRK", 880, 970, 500, 1),
        leg("RL201", "ALD", "CAR", 800, 895, 800, 6),
        leg("RL202", "CAR", "BRK", 970, 1060, 1200, 3),
        leg("RL301", "ALD", "BRK", 1010, 1100, 0, 5),
        leg("RL401", "ALD", "BRK", 955, 1045, 3500, 2),
        leg("RL501", "ALD", "DUN", 765, 860, 1750, 7),
        leg("RL502", "DUN", "BRK", 950, 1040, 2000, 4),
    )


def base(**overrides: object) -> Constraints:
    values: dict[str, object] = {
        "origin": "ALD",
        "destination": "BRK",
        "party_size": 2,
        "latest_arrival": 1080,
        "max_total_extra_minor": 6000,
        "prefer_nonstop": True,
    }
    values.update(overrides)
    return Constraints(**values)  # type: ignore[arg-type]


def test_demo_options_and_revision() -> None:
    result = plan(demo_legs(), base(), 480)
    assert [item.route_id for item in result.feasible] == ["RL201+RL202"]
    reasons = {item.itinerary.route_id: {reason.code for reason in item.reasons} for item in result.rejected}
    assert reasons == {
        "RL101": {RejectionCode.TOO_FEW_SEATS},
        "RL301": {RejectionCode.ARRIVES_TOO_LATE},
        "RL401": {RejectionCode.OVER_BUDGET},
        "RL501+RL502": {RejectionCode.OVER_BUDGET},
    }
    revised = plan(demo_legs(), base(latest_arrival=1050, max_total_extra_minor=8000), 480)
    assert [item.route_id for item in revised.feasible] == ["RL401", "RL501+RL502"]
    lost_seat = tuple(item.model_copy(update={"seats": 1}) if item.id == "RL401" else item for item in demo_legs())
    remaining = plan(lost_seat, base(latest_arrival=1050, max_total_extra_minor=8000), 480)
    assert [item.route_id for item in remaining.feasible] == ["RL501+RL502"]


def test_transfer_edges_and_departure_boundary() -> None:
    for gap, accepted in ((29, False), (30, True), (180, True), (181, False)):
        legs = (leg("a", "O", "H", 100, 200), leg("b", "H", "D", 200 + gap, 300 + gap))
        result = plan(legs, Constraints(origin="O", destination="D", party_size=1), 0)
        assert bool(result.feasible) is accepted
        if not accepted:
            assert result.rejected[0].reasons[0].code in {
                RejectionCode.TRANSFER_TOO_SHORT,
                RejectionCode.TRANSFER_TOO_LONG,
            }
    exact_now = (leg("now", "O", "D", 100, 200),)
    assert not plan(exact_now, Constraints(origin="O", destination="D", party_size=1), 100).feasible


def test_inclusive_limits_cancelled_hard_stops_and_binding() -> None:
    exact = (leg("x", "O", "D", 100, 200),)
    assert plan(exact, Constraints(origin="O", destination="D", party_size=1, earliest_departure=100), 0).feasible
    assert not plan(
        exact,
        Constraints(origin="O", destination="D", party_size=1, earliest_departure=100, departure_inclusive=False),
        0,
    ).feasible
    assert plan(exact, Constraints(origin="O", destination="D", party_size=1, latest_arrival=200), 0).feasible
    assert not plan(
        exact,
        Constraints(origin="O", destination="D", party_size=1, latest_arrival=200, arrival_inclusive=False),
        0,
    ).feasible
    cancelled = exact[0].model_copy(update={"status": LegStatus.CANCELLED})
    assert plan((cancelled,), Constraints(origin="O", destination="D", party_size=1), 0).binding == (
        RejectionCode.CANCELLED,
    )
    hard = plan(demo_legs(), base(max_stops=0), 480)
    assert all(item.stops == 0 for item in hard.feasible)
    assert not plan((), Constraints(origin="O", destination="D", party_size=1), 0).feasible


def test_all_reasons_input_order_and_tie_breaks() -> None:
    bad = leg("bad", "O", "D", 10, 20, fare=100, seats=0).model_copy(update={"status": LegStatus.CANCELLED})
    rejected = plan(
        (bad,),
        Constraints(
            origin="O",
            destination="D",
            party_size=2,
            earliest_departure=15,
            latest_arrival=19,
            max_total_extra_minor=100,
            max_stops=0,
        ),
        10,
    ).rejected[0]
    assert [reason.code for reason in rejected.reasons] == [
        RejectionCode.CANCELLED,
        RejectionCode.DEPARTED,
        RejectionCode.TOO_FEW_SEATS,
        RejectionCode.DEPARTS_TOO_EARLY,
        RejectionCode.ARRIVES_TOO_LATE,
        RejectionCode.OVER_BUDGET,
    ]
    choices = (
        leg("z", "O", "D", 100, 200, 10),
        leg("b", "O", "H", 100, 150, 5),
        leg("c", "H", "D", 180, 220, 5),
        leg("a", "O", "D", 110, 190, 10),
    )
    c = Constraints(origin="O", destination="D", party_size=1, prefer_nonstop=True)
    left = plan(choices, c, 0)
    right = plan(tuple(reversed(choices)), c, 0)
    assert left == right
    assert [item.route_id for item in left.feasible] == ["a", "z", "b+c"]
    assert build_itinerary(choices[:1], 2).total_extra_minor == 20
