"""Real PostgreSQL transaction, persistence, migration, and append-only checks."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from rebooklab.contracts.world import (
    Approval,
    ApprovalSource,
    Checkpoint,
    CommitRequest,
    QuoteRequest,
    Shock,
    ShockKind,
    WorldSeed,
)
from rebooklab.simulator_api.migrate import migrate
from rebooklab.simulator_api.postgres import PostgresWorldStore
from rebooklab.world.fixtures import load_seed

pytestmark = pytest.mark.postgres
_DEFAULT_DSN = "postgresql://rebooklab:rebooklab@127.0.0.1:5645/rebooklab_test"


@pytest.fixture
def database() -> Iterator[tuple[str, PostgresWorldStore]]:
    dsn = os.environ.get("REBOOKLAB_TEST_DATABASE_URL", _DEFAULT_DSN)
    schema = f"rebooklab_test_{uuid.uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    scoped_dsn = make_conninfo(dsn, options=f"-csearch_path={schema}")
    migrate(scoped_dsn)
    store = PostgresWorldStore(scoped_dsn, min_size=1, max_size=12)
    try:
        yield scoped_dsn, store
    finally:
        store.close()
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _seed_two_bookings(seed_id: str, seats: int = 2) -> WorldSeed:
    base = load_seed("last-two-seats")
    template = base.bookings[0]
    bookings = tuple(template.model_copy(update={"id": f"BK-RACE-{index}"}) for index in (1, 2))
    legs = tuple(leg.model_copy(update={"seats": seats}) for leg in base.legs)
    return base.model_copy(update={"seed_id": seed_id, "bookings": bookings, "legs": legs, "shocks": ()})


def _commit_request(world: object, booking_id: str, key: str, leg_ids: tuple[str, ...]) -> CommitRequest:
    quote_result = world.issue_quote(QuoteRequest(booking_id=booking_id, leg_ids=leg_ids, constraint_revision=1))  # type: ignore[attr-defined]
    assert quote_result.data is not None
    quote = quote_result.data
    approval = Approval(
        quote_id=quote.id,
        total_extra_minor=quote.total_extra_minor,
        party_size=quote.party_size,
        constraint_revision=1,
        source=ApprovalSource.TEXT,
        turn_index=1,
    )
    return CommitRequest(
        idempotency_key=key, booking_id=booking_id, quote_id=quote.id, constraint_revision=1, approval=approval
    )


def test_two_bookings_race_for_last_two_seats_for_25_rounds(database: tuple[str, PostgresWorldStore]) -> None:
    _, store = database
    base = load_seed("last-two-seats")
    leg_ids = (base.legs[1].id,)
    for round_id in range(25):
        seed = _seed_two_bookings(f"race-{round_id:02d}")
        world = store.create(seed)
        requests = [
            _commit_request(world, booking.id, f"key-{round_id}-{booking.id}", leg_ids) for booking in seed.bookings
        ]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(world.commit_rebooking, requests))
        assert sum(result.ok for result in results) == 1
        assert sum(leg.seats == 0 for leg in world.snapshot().legs if leg.id == leg_ids[0]) == 1


def test_same_idempotency_key_concurrently_creates_one_replacement(database: tuple[str, PostgresWorldStore]) -> None:
    _, store = database
    seed = _seed_two_bookings("same-key")
    world = store.create(seed)
    request = _commit_request(world, seed.bookings[0].id, "shared-key", (seed.legs[1].id,))
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: world.commit_rebooking(request), range(8)))
    assert all(result.ok and result.data is not None for result in results)
    assert len({result.data.replacement.id for result in results if result.data and result.data.replacement}) == 1
    assert len(world.snapshot().replacements) == 1


def test_second_leg_failure_rolls_back_first_leg(database: tuple[str, PostgresWorldStore]) -> None:
    _, store = database
    base = load_seed("last-two-seats")
    seed = base.model_copy(update={"seed_id": "rollback", "shocks": ()})
    world = store.create(seed)
    first, second = seed.legs[2:4]
    request = _commit_request(world, seed.bookings[0].id, "rollback-key", (first.id, second.id))
    world.add_shock(
        Shock(
            id="remove-second-leg-seat",
            kind=ShockKind.LOST_SEATS,
            checkpoint=Checkpoint.BEFORE_COMMIT,
            leg_id=second.id,
            seats=99,
        )
    )
    result = world.commit_rebooking(request)
    snapshot = world.snapshot()
    assert not result.ok
    assert next(leg for leg in snapshot.legs if leg.id == first.id).seats == first.seats
    assert not snapshot.replacements


def test_reopen_persistence_and_actions_are_append_only(database: tuple[str, PostgresWorldStore]) -> None:
    scoped_dsn, store = database
    seed = _seed_two_bookings("persistent")
    world = store.create(seed)
    world.get_booking(seed.bookings[0].id)
    before = world.snapshot()
    store.close()
    reopened_store = PostgresWorldStore(scoped_dsn)
    try:
        reopened = reopened_store.open("persistent")
        assert reopened.snapshot() == before
        with (
            psycopg.connect(scoped_dsn) as connection,
            pytest.raises(psycopg.errors.RaiseException, match="append-only"),
        ):
            connection.execute("UPDATE actions SET kind='changed' WHERE world_id=%s", ("persistent",))
    finally:
        reopened_store.close()


def test_migrations_are_idempotent_and_changed_files_are_refused(
    database: tuple[str, PostgresWorldStore], tmp_path: Path
) -> None:
    scoped_dsn, _ = database
    migrate(scoped_dsn)
    copied = tmp_path / "migrations"
    copied.mkdir()
    source = Path(__file__).parents[2] / "migrations" / "0001_world.sql"
    modified = source.read_text(encoding="utf-8") + "\n-- changed after applying\n"
    (copied / source.name).write_text(modified, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Applied migration changed"):
        migrate(scoped_dsn, copied)
