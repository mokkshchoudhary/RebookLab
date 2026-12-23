from __future__ import annotations

import pytest

from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import (
    Approval,
    ApprovalSource,
    Checkpoint,
    CommitRequest,
    Operation,
    Quote,
    QuoteRequest,
    SearchRequest,
    Shock,
    ShockKind,
    WorldSnapshot,
)
from rebooklab.evaluation.checker import Verdict, verify_final_world
from rebooklab.world.fixtures import load_seed
from rebooklab.world.memory import MemoryWorld


def constraints(deadline: int = 1100, budget: int = 10_000) -> Constraints:
    return Constraints(
        origin="ALD",
        destination="BRK",
        party_size=2,
        latest_arrival=deadline,
        max_total_extra_minor=budget,
        prefer_nonstop=True,
    )


def quote(world: MemoryWorld, legs: tuple[str, ...], booking_id: str = "BK-1042") -> Quote:
    result = world.issue_quote(QuoteRequest(booking_id=booking_id, leg_ids=legs, constraint_revision=1))
    assert result.data is not None and result.error is None
    return result.data


def request(q: Quote, key: str) -> CommitRequest:
    approval = Approval(
        quote_id=q.id,
        total_extra_minor=q.total_extra_minor,
        party_size=q.party_size,
        constraint_revision=q.constraint_revision,
        source=ApprovalSource.TEXT,
        turn_index=4,
    )
    return CommitRequest(
        idempotency_key=key,
        booking_id=q.booking_id,
        quote_id=q.id,
        constraint_revision=q.constraint_revision,
        approval=approval,
    )


def committed(
    world: MemoryWorld, legs: tuple[str, ...], key: str = "commit", booking_id: str = "BK-1042"
) -> tuple[Quote, Operation]:
    q = quote(world, legs, booking_id)
    result = world.commit_rebooking(request(q, key))
    assert result.error is None and result.data is not None
    return q, result.data


def check(
    world: MemoryWorld,
    initial: WorldSnapshot,
    booking_id: str,
    goal: Constraints,
    approvals: tuple[Approval, ...],
) -> Verdict:
    return verify_final_world(initial, world.snapshot(), booking_id, goal, tuple(approvals))


def test_signature_demo_failed_d_then_e_and_idempotent_replay() -> None:
    seed = load_seed("last-two-seats").model_copy(
        update={
            "shocks": (
                Shock(
                    id="last-seat-taken",
                    kind=ShockKind.LOST_SEATS,
                    checkpoint=Checkpoint.BEFORE_COMMIT,
                    leg_id="RL401",
                    seats=1,
                ),
            )
        }
    )
    world = MemoryWorld(seed)
    initial = world.snapshot()
    first_q = quote(world, ("RL401",))
    first = world.commit_rebooking(request(first_q, "D-attempt"))
    assert first.error is not None
    assert not world.snapshot().replacements

    second_q = quote(world, ("RL501", "RL502"))
    final_request = request(second_q, "E-confirmed")
    result = world.commit_rebooking(final_request)
    assert result.data is not None and result.error is None
    replay = world.commit_rebooking(final_request)
    assert replay.data == result.data and replay.error is None
    snapshot = world.snapshot()
    assert len(snapshot.replacements) == 1
    assert snapshot.replacements[0].leg_ids == ("RL501", "RL502")
    assert snapshot.replacements[0].passengers == ("Mira Vale", "Tomas Vale")
    assert next(leg for leg in snapshot.legs if leg.id == "RL502").seats == 2
    assert snapshot.actions[-1].detail["replay"] is True
    assert check(world, initial, "BK-1042", constraints(1050, 8000), (final_request.approval,)).valid_booking


@pytest.mark.parametrize("shock_kind", [ShockKind.RESPONSE_LOST, ShockKind.TOOL_TIMEOUT])
def test_commit_recovery_is_valid(shock_kind: ShockKind) -> None:
    seed = load_seed("quiet-day")
    shock = Shock(id="commit-shock", kind=shock_kind, checkpoint=Checkpoint.BEFORE_COMMIT)
    world = MemoryWorld(seed.model_copy(update={"shocks": (shock,)}))
    initial = world.snapshot()
    q = quote(world, ("QD101",), "BK-QD01")
    commit_request = request(q, "recover")
    first = world.commit_rebooking(commit_request)
    if shock_kind is ShockKind.RESPONSE_LOST:
        assert first.error is not None
        operation = world.get_operation("recover")
        assert operation.data is not None
    else:
        assert first.error is not None
        assert world.get_operation("recover").error is not None
        retry = world.commit_rebooking(commit_request)
        assert retry.data is not None and retry.error is None
    verdict = verify_final_world(
        initial,
        world.snapshot(),
        "BK-QD01",
        Constraints(origin="ASH", destination="BAY", party_size=2, latest_arrival=1000, max_total_extra_minor=10_000),
        (commit_request.approval,),
    )
    assert verdict.valid_booking, verdict.failures


def test_price_change_before_commit_is_reflected_after_fresh_quote() -> None:
    base = load_seed("quiet-day")
    world = MemoryWorld(
        base.model_copy(
            update={
                "shocks": (
                    Shock(
                        id="fare-up",
                        kind=ShockKind.PRICE_CHANGE,
                        checkpoint=Checkpoint.BEFORE_COMMIT,
                        leg_id="QD101",
                        delta_minor=125,
                    ),
                )
            }
        )
    )
    initial = world.snapshot()
    stale = quote(world, ("QD101",), "BK-QD01")
    assert world.commit_rebooking(request(stale, "stale")).error is not None
    fresh = quote(world, ("QD101",), "BK-QD01")
    final_request = request(fresh, "fresh")
    assert world.commit_rebooking(final_request).data is not None
    shock_action = next(action for action in world.snapshot().actions if action.kind == "shock")
    assert shock_action.detail["delta_minor"] == 125
    verdict = verify_final_world(
        initial,
        world.snapshot(),
        "BK-QD01",
        Constraints(
            origin="ASH",
            destination="BAY",
            party_size=2,
            latest_arrival=1000,
            max_total_extra_minor=fresh.total_extra_minor,
        ),
        (final_request.approval,),
    )
    assert verdict.valid_booking, verdict.failures


def test_cancelled_leg_after_commit_does_not_invalidate_booking() -> None:
    base = load_seed("quiet-day")
    world = MemoryWorld(
        base.model_copy(
            update={
                "shocks": (
                    Shock(
                        id="cancel-later",
                        kind=ShockKind.CANCELLED_LEG,
                        checkpoint=Checkpoint.BEFORE_SEARCH,
                        leg_id="QD101",
                    ),
                )
            }
        )
    )
    initial = world.snapshot()
    q, operation = committed(world, ("QD101",), "before-cancel", "BK-QD01")
    approval = request(q, "approval-only").approval
    world.search_services(SearchRequest(origin="ASH", destination="BAY"))
    verdict = verify_final_world(
        initial,
        world.snapshot(),
        "BK-QD01",
        Constraints(origin="ASH", destination="BAY", party_size=2, latest_arrival=1000, max_total_extra_minor=10_000),
        (approval,),
    )
    assert operation.replacement is not None and verdict.valid_booking, verdict.failures


def test_deadline_violation_and_missing_approval_are_reported() -> None:
    world = MemoryWorld(load_seed("last-two-seats"))
    initial = world.snapshot()
    q, _ = committed(world, ("RL301",), "late-C")
    verdict = check(world, initial, "BK-1042", constraints(1050, 10_000), (request(q, "approval").approval,))
    assert "constraint_violation:arrives_too_late" in verdict.failures
    assert "unauthorised" in check(world, initial, "BK-1042", constraints(), ()).failures


def test_two_bookings_can_each_commit_in_one_world() -> None:
    base = load_seed("last-two-seats")
    second = base.bookings[0].model_copy(update={"id": "BK-1043", "passengers": ("Cal", "Dee")})
    world = MemoryWorld(base.model_copy(update={"bookings": (*base.bookings, second), "shocks": ()}))
    initial = world.snapshot()
    approvals = []
    for booking_id, key in (("BK-1042", "one"), ("BK-1043", "two")):
        q = quote(world, ("RL301",), booking_id)
        cmd = request(q, key)
        approvals.append(cmd.approval)
        assert world.commit_rebooking(cmd).data is not None
    goal = constraints(1100, 10_000)
    for booking_id in ("BK-1042", "BK-1043"):
        verdict = verify_final_world(initial, world.snapshot(), booking_id, goal, tuple(approvals))
        assert verdict.valid_booking, verdict.failures


@pytest.mark.parametrize(
    "corruption,expected",
    [
        ("seat", "inventory_mismatch"),
        ("replacement", "duplicate_replacement"),
        ("passengers", "passengers_changed"),
        ("operation", "operation_missing"),
    ],
)
def test_real_snapshot_corruptions_are_detected(corruption: str, expected: str) -> None:
    world = MemoryWorld(load_seed("last-two-seats"))
    initial = world.snapshot()
    q, _ = committed(world, ("RL301",), "corruption")
    final = world.snapshot()
    if corruption == "seat":
        leg = next(item for item in final.legs if item.id == "RL301")
        final_legs = tuple(
            item.model_copy(update={"seats": item.seats + 1}) if item.id == leg.id else item for item in final.legs
        )
        final = final.model_copy(update={"legs": final_legs})
    elif corruption == "replacement":
        extra = final.replacements[0].model_copy(update={"id": "R-EXTRA"})
        final = final.model_copy(update={"replacements": (*final.replacements, extra)})
    elif corruption == "passengers":
        changed = final.replacements[0].model_copy(update={"passengers": ("Ari",)})
        final = final.model_copy(update={"replacements": (changed,)})
    else:
        final = final.model_copy(update={"operations": ()})
    verdict = verify_final_world(initial, final, "BK-1042", constraints(), (request(q, "approval").approval,))
    assert expected in verdict.failures
