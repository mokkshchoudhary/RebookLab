from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import Leg, LegStatus
from rebooklab.evaluation.checker import best_routes, check_itinerary, is_solvable


def leg(leg_id: str, origin: str, destination: str, departs: int, arrives: int, fare: int = 500) -> Leg:
    return Leg(
        id=leg_id,
        origin=origin,
        destination=destination,
        departs=departs,
        arrives=arrives,
        fare_extra_minor=fare,
        seats=4,
    )


def test_check_itinerary_reports_written_rule_names() -> None:
    first = leg("A", "X", "M", 500, 600)
    second = leg("B", "M", "Y", 629, 700)
    constraints = Constraints(origin="X", destination="Y", party_size=2)
    assert "transfer_too_short" in check_itinerary((first, second), constraints, 400)
    assert check_itinerary((first, second), constraints, 500) == ["transfer_too_short", "not_future"]


def test_inclusive_and_exclusive_limits_and_party_budget() -> None:
    candidate = leg("D", "X", "Y", 600, 700, 501)
    base = Constraints(
        origin="X",
        destination="Y",
        party_size=2,
        earliest_departure=600,
        latest_arrival=700,
        max_total_extra_minor=1002,
    )
    assert check_itinerary((candidate,), base, 500) == []
    exclusive = base.model_copy(update={"departure_inclusive": False, "arrival_inclusive": False})
    assert check_itinerary((candidate,), exclusive, 500) == ["departs_too_early", "arrives_too_late"]
    over = base.model_copy(update={"max_total_extra_minor": 1001})
    assert check_itinerary((candidate,), over, 500) == ["over_budget"]


def test_best_routes_returns_all_criteria_ties() -> None:
    first = leg("A", "X", "Y", 600, 700, 500)
    second = leg("B", "X", "Y", 600, 700, 500)
    constraints = Constraints(origin="X", destination="Y", party_size=2)
    assert best_routes((first, second), constraints, 500) == {("A",), ("B",)}
    assert is_solvable((first, second), constraints, 500)


def test_best_routes_prioritises_nonstop_preference_then_cost() -> None:
    direct = leg("D", "X", "Y", 600, 800, 800)
    first = leg("A", "X", "M", 600, 650, 100)
    second = leg("B", "M", "Y", 680, 750, 100)
    legs = (direct, first, second)
    constraints = Constraints(origin="X", destination="Y", party_size=2, prefer_nonstop=True)
    assert best_routes(legs, constraints, 500) == {("D",)}
    cheaper = constraints.model_copy(update={"prefer_nonstop": False})
    assert best_routes(legs, cheaper, 500) == {("A", "B")}


def test_cancelled_leg_is_rejected() -> None:
    candidate = leg("D", "X", "Y", 600, 700).model_copy(update={"status": LegStatus.CANCELLED})
    constraints = Constraints(origin="X", destination="Y", party_size=2)
    assert check_itinerary((candidate,), constraints, 500) == ["inactive_leg"]
