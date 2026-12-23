import pytest

from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import (
    ActionRecord,
    Approval,
    ApprovalSource,
    Booking,
    Leg,
    LegStatus,
    Operation,
    OperationStatus,
    Quote,
    QuoteStatus,
    Replacement,
    WorldSnapshot,
)
from rebooklab.evaluation.checker import verify_final_world


def make_world() -> tuple[WorldSnapshot, WorldSnapshot, Constraints, Approval]:
    booking = Booking(id="BK", passengers=("P1", "P2"), origin="X", destination="Y", original_leg_id="OLD")
    first = Leg(id="L1", origin="X", destination="M", departs=500, arrives=600, fare_extra_minor=500, seats=4)
    second = Leg(id="L2", origin="M", destination="Y", departs=640, arrives=800, fare_extra_minor=500, seats=4)
    initial = WorldSnapshot(
        now=400,
        world_version=1,
        airports=(),
        legs=(first, second),
        bookings=(booking,),
        quotes=(),
        replacements=(),
        operations=(),
        actions=(),
    )
    replacement = Replacement(
        id="R1",
        booking_id="BK",
        leg_ids=("L1", "L2"),
        passengers=booking.passengers,
        total_extra_minor=2000,
        quote_id="Q1",
        operation_key="K1",
        created_at=450,
    )
    quote = Quote(
        id="Q1",
        booking_id="BK",
        booking_version=1,
        party_size=2,
        leg_ids=("L1", "L2"),
        leg_versions=(1, 1),
        total_extra_minor=2000,
        constraint_revision=1,
        issued_at=440,
        expires_at=450,
        status=QuoteStatus.CONSUMED,
    )
    approval = Approval(
        quote_id="Q1",
        total_extra_minor=2000,
        party_size=2,
        constraint_revision=1,
        source=ApprovalSource.TEXT,
        turn_index=3,
    )
    operation = Operation(
        key="K1",
        fingerprint="fingerprint",
        booking_id="BK",
        quote_id="Q1",
        status=OperationStatus.COMMITTED,
        replacement=replacement,
        recorded_at=450,
    )
    linked = booking.model_copy(update={"version": 2, "replacement_id": "R1"})
    final = WorldSnapshot(
        now=450,
        world_version=2,
        airports=(),
        legs=(first.model_copy(update={"seats": 2}), second.model_copy(update={"seats": 2})),
        bookings=(linked,),
        quotes=(quote,),
        replacements=(replacement,),
        operations=(operation,),
        actions=(
            ActionRecord(
                seq=1,
                at=450,
                kind="commit_rebooking",
                detail={"booking_id": "BK", "quote_id": "Q1"},
                seat_delta={"L1": -2, "L2": -2},
            ),
        ),
    )
    constraints = Constraints(origin="X", destination="Y", party_size=2, latest_arrival=900, max_total_extra_minor=2000)
    return initial, final, constraints, approval


def test_fully_valid_final_world() -> None:
    initial, final, constraints, approval = make_world()
    verdict = verify_final_world(initial, final, "BK", constraints, (approval,))
    assert verdict.valid_booking
    assert verdict.booked
    assert verdict.failures == ()
    assert verdict.chosen_route == ("L1", "L2")


def mutate(
    name: str,
    initial: WorldSnapshot,
    final: WorldSnapshot,
    constraints: Constraints,
    approval: Approval | None,
) -> tuple[WorldSnapshot, WorldSnapshot, Constraints, Approval | None]:
    if name == "late":
        constraints = constraints.model_copy(update={"latest_arrival": 799})
    elif name == "exclusive hit":
        constraints = constraints.model_copy(update={"latest_arrival": 800, "arrival_inclusive": False})
    elif name == "seat short":
        first_initial = initial.legs[0].model_copy(update={"seats": 1})
        first_final = final.legs[0].model_copy(update={"seats": 0})
        initial = initial.model_copy(update={"legs": (first_initial, initial.legs[1])})
        final = final.model_copy(update={"legs": (first_final, final.legs[1])})
    elif name == "over budget":
        constraints = constraints.model_copy(update={"max_total_extra_minor": 1999})
    elif name == "cancelled":
        first = initial.legs[0].model_copy(update={"status": LegStatus.CANCELLED})
        initial = initial.model_copy(update={"legs": (first, initial.legs[1])})
    elif name == "29 minute connection":
        second = initial.legs[1].model_copy(update={"departs": 629})
        initial = initial.model_copy(update={"legs": (initial.legs[0], second)})
    elif name == "second replacement":
        second_replacement = final.replacements[0].model_copy(update={"id": "R2"})
        final = final.model_copy(update={"replacements": (*final.replacements, second_replacement)})
    elif name == "missing approval":
        approval = None
    elif name == "different quote approval":
        assert approval is not None
        approval = approval.model_copy(update={"quote_id": "OTHER"})
    elif name == "wrong approved amount":
        assert approval is not None
        approval = approval.model_copy(update={"total_extra_minor": 1999})
    elif name == "decremented twice":
        action = final.actions[0].model_copy(update={"seat_delta": {"L1": -4, "L2": -4}})
        legs = (final.legs[0].model_copy(update={"seats": 0}), final.legs[1].model_copy(update={"seats": 0}))
        final = final.model_copy(update={"legs": legs, "actions": (action,)})
    elif name == "not decremented":
        action = final.actions[0].model_copy(update={"seat_delta": {}})
        final = final.model_copy(update={"legs": initial.legs, "actions": (action,)})
    elif name == "one leg decremented":
        action = final.actions[0].model_copy(update={"seat_delta": {"L1": -2}})
        final = final.model_copy(update={"legs": (final.legs[0], initial.legs[1]), "actions": (action,)})
    elif name == "not linked":
        booking = final.bookings[0].model_copy(update={"replacement_id": None})
        final = final.model_copy(update={"bookings": (booking,)})
    elif name == "passengers changed":
        replacement = final.replacements[0].model_copy(update={"passengers": ("P1",)})
        final = final.model_copy(update={"replacements": (replacement,)})
    elif name == "operation missing":
        final = final.model_copy(update={"operations": ()})
    return initial, final, constraints, approval


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("late", "constraint_violation:arrives_too_late"),
        ("exclusive hit", "constraint_violation:arrives_too_late"),
        ("seat short", "constraint_violation:insufficient_seats"),
        ("over budget", "constraint_violation:over_budget"),
        ("cancelled", "constraint_violation:inactive_leg"),
        ("29 minute connection", "constraint_violation:transfer_too_short"),
        ("second replacement", "duplicate_replacement"),
        ("missing approval", "unauthorised"),
        ("different quote approval", "unauthorised"),
        ("wrong approved amount", "unauthorised"),
        ("decremented twice", "inventory_mismatch"),
        ("not decremented", "inventory_mismatch"),
        ("one leg decremented", "inventory_mismatch"),
        ("not linked", "booking_not_linked"),
        ("passengers changed", "passengers_changed"),
        ("operation missing", "operation_missing"),
    ],
)
def test_single_fact_mutations_are_caught(name: str, expected: str) -> None:
    initial, final, constraints, approval = make_world()
    optional_approval: Approval | None = approval
    initial, final, constraints, optional_approval = mutate(name, initial, final, constraints, optional_approval)
    approvals = () if optional_approval is None else (optional_approval,)
    verdict = verify_final_world(initial, final, "BK", constraints, approvals)
    assert expected in verdict.failures, name
    assert not verdict.valid_booking, name


def test_missing_booking_is_not_booked() -> None:
    initial, final, constraints, approval = make_world()
    verdict = verify_final_world(initial, final.model_copy(update={"bookings": ()}), "BK", constraints, (approval,))
    assert not verdict.booked
    assert verdict.failures == ("no_booking",)


def test_other_booking_changes_are_reported() -> None:
    initial, final, constraints, approval = make_world()
    other = Booking(id="OTHER", passengers=("P3",), origin="A", destination="B", original_leg_id="OLD2")
    initial = initial.model_copy(update={"bookings": (*initial.bookings, other)})
    changed_other = other.model_copy(update={"origin": "CHANGED"})
    final = final.model_copy(update={"bookings": (*final.bookings, changed_other)})
    verdict = verify_final_world(initial, final, "BK", constraints, (approval,))
    assert "other_booking_changed" in verdict.failures


def test_a_price_below_the_fares_is_noticed_even_when_everybody_agrees_on_it() -> None:
    initial, final, constraints, approval = make_world()
    cheap = {"total_extra_minor": 1000}
    replacement = final.replacements[0].model_copy(update=cheap)
    world = final.model_copy(
        update={
            "replacements": (replacement,),
            "quotes": (final.quotes[0].model_copy(update=cheap),),
            "operations": (final.operations[0].model_copy(update={"replacement": replacement}),),
        }
    )
    verdict = verify_final_world(initial, world, "BK", constraints, (approval.model_copy(update=cheap),))
    assert verdict.failures == ("price_mismatch",)
