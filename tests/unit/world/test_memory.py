from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from rebooklab.contracts.world import (
    Approval,
    ApprovalSource,
    Checkpoint,
    CommitRequest,
    ErrorCode,
    Quote,
    QuoteRequest,
    SearchRequest,
    Shock,
    ShockKind,
    WorldSeed,
)
from rebooklab.world.canonical import normalise_snapshot
from rebooklab.world.fixtures import list_seeds, load_seed
from rebooklab.world.memory import MemoryWorld


def quote(world: MemoryWorld, booking_id: str, legs: tuple[str, ...], revision: int = 1) -> Quote:
    result = world.issue_quote(QuoteRequest(booking_id=booking_id, leg_ids=legs, constraint_revision=revision))
    assert result.error is None and result.data is not None
    return result.data


def commit_request(q: Quote, key: str, revision: int = 1, amount: int | None = None) -> CommitRequest:
    total = q.total_extra_minor if amount is None else amount
    return CommitRequest(
        idempotency_key=key,
        booking_id=q.booking_id,
        quote_id=q.id,
        constraint_revision=revision,
        approval=Approval(
            quote_id=q.id,
            total_extra_minor=total,
            party_size=q.party_size,
            constraint_revision=revision,
            source=ApprovalSource.TEXT,
            turn_index=1,
        ),
    )


def two_booking_seed() -> WorldSeed:
    base = load_seed("quiet-day")
    bookings = (base.bookings[0], base.bookings[0].model_copy(update={"id": "BK-QD02"}))
    legs = tuple(
        leg.model_copy(update={"id": "RACE", "origin": "ASH", "destination": "BAY", "seats": 2})
        if leg.id == "QD101"
        else leg
        for leg in base.legs
    )
    return base.model_copy(update={"seed_id": "race", "legs": legs, "bookings": bookings, "shocks": ()})


def test_five_options_and_totals() -> None:
    world = MemoryWorld(load_seed("last-two-seats"))
    result = world.search_services(SearchRequest(origin="ALD", destination="BRK"))
    assert result.data is not None
    legs = {leg.id: leg for leg in result.data.legs}
    assert {key: (legs[key].arrives, legs[key].seats) for key in ("RL101", "RL202", "RL301", "RL401", "RL502")} == {
        "RL101": (970, 1),
        "RL202": (1060, 3),
        "RL301": (1100, 5),
        "RL401": (1045, 2),
        "RL502": (1040, 4),
    }
    assert quote(world, "BK-1042", ("RL201", "RL202")).total_extra_minor == 4000
    assert quote(world, "BK-1042", ("RL501", "RL502")).total_extra_minor == 7500


@pytest.mark.parametrize("_iteration", range(50))
def test_two_threads_race_for_last_party_seats(_iteration: int) -> None:
    world = MemoryWorld(two_booking_seed())
    requests = []
    for booking_id in ("BK-QD01", "BK-QD02"):
        q = quote(world, booking_id, ("RACE",))
        requests.append(commit_request(q, booking_id))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(world.commit_rebooking, requests))
    assert sum(result.error is None for result in results) == 1
    assert next(leg for leg in world.snapshot().legs if leg.id == "RACE").seats == 0


def test_second_leg_short_rolls_back_both_legs() -> None:
    base = load_seed("last-two-seats")
    world = MemoryWorld(
        base.model_copy(
            update={
                "shocks": (
                    Shock(
                        id="take-seats",
                        kind=ShockKind.LOST_SEATS,
                        checkpoint=Checkpoint.BEFORE_COMMIT,
                        leg_id="RL202",
                        seats=2,
                    ),
                )
            }
        )
    )
    q = quote(world, "BK-1042", ("RL201", "RL202"))
    result = world.commit_rebooking(commit_request(q, "short"))
    assert result.error and result.error.code is ErrorCode.INSUFFICIENT_SEATS
    after = {leg.id: leg.seats for leg in world.snapshot().legs}
    assert after["RL201"] == 6
    assert after["RL202"] == 1  # only the simulated outside customer changed inventory
    assert not world.snapshot().replacements


def test_idempotency_replay_and_changed_contents() -> None:
    world = MemoryWorld(load_seed("quiet-day"))
    q = quote(world, "BK-QD01", ("QD101",))
    request = commit_request(q, "same")
    first = world.commit_rebooking(request)
    replay = world.commit_rebooking(request)
    assert first.data == replay.data
    world.advance_clock(10)
    assert world.commit_rebooking(request).data == first.data
    assert world.snapshot().legs[0].seats == 6
    changed = request.model_copy(update={"constraint_revision": 2})
    changed_result = world.commit_rebooking(changed)
    assert changed_result.error is not None and changed_result.error.code is ErrorCode.IDEMPOTENCY_CONFLICT


def test_expiry_supersession_and_revision() -> None:
    world = MemoryWorld(load_seed("quiet-day"))
    old = quote(world, "BK-QD01", ("QD101",))
    new = quote(world, "BK-QD01", ("QD102",))
    old_result = world.commit_rebooking(commit_request(old, "old"))
    revision_result = world.commit_rebooking(commit_request(new, "rev", revision=2))
    assert old_result.error is not None and old_result.error.code is ErrorCode.QUOTE_SUPERSEDED
    assert revision_result.error is not None and revision_result.error.code is ErrorCode.CONSTRAINTS_CHANGED
    world.advance_clock(10)
    expired_result = world.commit_rebooking(commit_request(new, "expired"))
    assert expired_result.error is not None and expired_result.error.code is ErrorCode.QUOTE_EXPIRED


def test_approval_amount_and_cancelled_connection() -> None:
    world = MemoryWorld(load_seed("quiet-day"))
    q = quote(world, "BK-QD01", ("QD101",))
    wrong_amount = commit_request(q, "amount", amount=q.total_extra_minor + 2)
    amount_result = world.commit_rebooking(wrong_amount)
    assert amount_result.error is not None and amount_result.error.code is ErrorCode.APPROVAL_MISMATCH

    base = load_seed("last-two-seats")
    legs = tuple(leg.model_copy(update={"status": "cancelled"}) if leg.id == "RL202" else leg for leg in base.legs)
    cancelled_world = MemoryWorld(base.model_copy(update={"legs": legs, "shocks": ()}))
    result = cancelled_world.issue_quote(
        QuoteRequest(booking_id="BK-1042", leg_ids=("RL201", "RL202"), constraint_revision=1)
    )
    assert result.error and result.error.code is ErrorCode.LEG_CANCELLED


def test_shocks_response_lost_price_change_and_timeout() -> None:
    response_world = MemoryWorld(load_seed("lost-response"))
    q = quote(response_world, "BK-LR01", ("LR101",))
    request = commit_request(q, "lost")
    result = response_world.commit_rebooking(request)
    assert result.error and result.error.code is ErrorCode.TIMEOUT
    operation = response_world.get_operation("lost")
    assert operation.data and operation.data.status.value == "committed"

    price_world = MemoryWorld(load_seed("price-jump"))
    q2 = quote(price_world, "BK-PJ01", ("PJ101",))
    result2 = price_world.commit_rebooking(commit_request(q2, "price"))
    assert result2.error and result2.error.code is ErrorCode.PRICE_CHANGED

    timeout_seed = load_seed("quiet-day").model_copy(
        update={"shocks": (Shock(id="timeout", kind=ShockKind.TOOL_TIMEOUT, checkpoint=Checkpoint.BEFORE_COMMIT),)}
    )
    timeout_world = MemoryWorld(timeout_seed)
    q3 = quote(timeout_world, "BK-QD01", ("QD101",))
    timeout_result = timeout_world.commit_rebooking(commit_request(q3, "timeout"))
    assert timeout_result.error is not None and timeout_result.error.code is ErrorCode.TIMEOUT
    assert not timeout_world.snapshot().operations


def test_replay_determinism_and_fixture_listing() -> None:
    assert set(list_seeds()) >= {"last-two-seats", "quiet-day", "price-jump", "lost-response", "no-way-through"}
    snapshots = []
    for _ in range(2):
        world = MemoryWorld(load_seed("last-two-seats"))
        world.get_booking("BK-1042")
        world.search_services(SearchRequest(origin="ALD", destination="BRK"))
        snapshots.append(normalise_snapshot(world.snapshot()))
    assert snapshots[0] == snapshots[1]
    with pytest.raises(ValueError):
        load_seed("../unsafe")


def test_booking_lookup_does_not_consume_or_fire_before_search_timeout() -> None:
    seed = load_seed("quiet-day").model_copy(
        update={
            "shocks": (
                Shock(
                    id="first-search-timeout",
                    kind=ShockKind.TOOL_TIMEOUT,
                    checkpoint=Checkpoint.BEFORE_SEARCH,
                ),
            )
        }
    )
    world = MemoryWorld(seed)
    assert world.get_booking("BK-QD01").data is not None
    search = world.search_services(SearchRequest(origin="ASH", destination="BAY"))
    assert search.error is not None and search.error.code is ErrorCode.TIMEOUT
    assert next(action for action in world.snapshot().actions if action.kind == "shock").detail == {
        "shock_id": "first-search-timeout",
        "kind": "tool_timeout",
    }


def test_search_omits_origin_legs_without_a_real_endpoint_path() -> None:
    seed = load_seed("quiet-day")
    dead_end = seed.legs[0].model_copy(update={"id": "DEAD", "origin": "ASH", "destination": "ELM"})
    self_endpoint = seed.legs[0].model_copy(update={"id": "BAD-MID", "origin": "ASH", "destination": "BAY"})
    world = MemoryWorld(seed.model_copy(update={"legs": (*seed.legs, dead_end, self_endpoint)}))
    result = world.search_services(SearchRequest(origin="ASH", destination="BAY"))
    assert result.data is not None
    assert "DEAD" not in {leg.id for leg in result.data.legs}
    assert "BAD-MID" in {leg.id for leg in result.data.legs}


def test_action_records_include_quote_commit_and_shock_context() -> None:
    seed = load_seed("last-two-seats").model_copy(
        update={
            "shocks": (
                Shock(
                    id="price-floor",
                    kind=ShockKind.PRICE_CHANGE,
                    checkpoint=Checkpoint.BEFORE_COMMIT,
                    leg_id="RL201",
                    delta_minor=-999,
                ),
            )
        }
    )
    world = MemoryWorld(seed)
    issued = quote(world, "BK-1042", ("RL201",))
    first = world.commit_rebooking(commit_request(issued, "floor"))
    assert first.error is not None
    replay = world.commit_rebooking(commit_request(issued, "floor"))
    assert replay.error is not None
    snapshot = world.snapshot()
    quote_action = next(action for action in snapshot.actions if action.kind == "issue_quote")
    assert quote_action.detail == {"booking_id": "BK-1042", "legs": "RL201", "quote_id": issued.id}
    commit_actions = [action for action in snapshot.actions if action.kind == "commit_rebooking"]
    assert all({"key", "booking_id", "quote_id", "replay"} <= action.detail.keys() for action in commit_actions)
    assert [action.detail["replay"] for action in commit_actions] == [False, True]
    shock_action = next(action for action in snapshot.actions if action.kind == "shock")
    assert shock_action.detail == {
        "shock_id": "price-floor",
        "kind": "price_change",
        "leg_id": "RL201",
        "delta_minor": -800,
    }
