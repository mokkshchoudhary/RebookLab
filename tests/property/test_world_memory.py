from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from rebooklab.contracts.world import SearchRequest
from rebooklab.world.fixtures import load_seed
from rebooklab.world.memory import MemoryWorld


@settings(max_examples=30, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=30), min_size=0, max_size=12))
def test_random_clock_and_read_streams_preserve_inventory_audit(minutes: list[int]) -> None:
    world = MemoryWorld(load_seed("quiet-day"))
    initial = {leg.id: leg.seats for leg in world.snapshot().legs}
    for value in minutes:
        if value:
            world.advance_clock(value)
        else:
            world.search_services(SearchRequest(origin="ASH", destination="BAY"))
    snapshot = world.snapshot()
    final = {leg.id: leg.seats for leg in snapshot.legs}
    assert all(seats >= 0 for seats in final.values())
    assert len({booking.id for booking in snapshot.bookings if booking.replacement_id}) == sum(
        booking.replacement_id is not None for booking in snapshot.bookings
    )
    for leg_id, seats in final.items():
        delta = sum(action.seat_delta.get(leg_id, 0) for action in snapshot.actions)
        assert initial[leg_id] + delta == seats
