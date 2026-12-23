"""Parity of memory, PostgreSQL, and internal HTTP world command streams."""

from __future__ import annotations

import os
import random
import uuid
from collections.abc import Iterator
from typing import Any

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from rebooklab.contracts.world import (
    Approval,
    ApprovalSource,
    Checkpoint,
    CommitRequest,
    QuoteRequest,
    SearchRequest,
    Shock,
    ShockKind,
    WorldSeed,
)
from rebooklab.simulator_api.app import create_app
from rebooklab.simulator_api.client import HttpWorldStore
from rebooklab.simulator_api.migrate import migrate
from rebooklab.simulator_api.postgres import PostgresWorldStore
from rebooklab.world.canonical import normalise_snapshot
from rebooklab.world.fixtures import list_seeds, load_seed
from rebooklab.world.memory import MemoryWorldStore

pytestmark = pytest.mark.postgres
_DEFAULT_DSN = "postgresql://rebooklab:rebooklab@127.0.0.1:5645/rebooklab_test"


@pytest.fixture
def backends() -> Iterator[tuple[MemoryWorldStore, PostgresWorldStore, HttpWorldStore]]:
    dsn = os.environ.get("REBOOKLAB_TEST_DATABASE_URL", _DEFAULT_DSN)
    schema = f"rebooklab_parity_{uuid.uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    scoped_dsn = make_conninfo(dsn, options=f"-csearch_path={schema}")
    migrate(scoped_dsn)
    postgres = PostgresWorldStore(scoped_dsn)
    app = create_app(postgres)
    client = TestClient(app)

    def handler(request: httpx.Request) -> httpx.Response:
        response = client.request(request.method, str(request.url), content=request.content, headers=request.headers)
        return httpx.Response(response.status_code, headers=response.headers, content=response.content)

    http = HttpWorldStore("http://simulator", transport=httpx.MockTransport(handler))
    try:
        yield MemoryWorldStore(), postgres, http
    finally:
        http.close()
        client.close()
        postgres.close()
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _stream(seed: WorldSeed, world: Any) -> list[Any]:
    output: list[Any] = []
    booking = seed.bookings[0]
    output.append(world.get_booking(booking.id))
    output.append(world.search_services(SearchRequest(origin=booking.origin, destination=booking.destination)))
    result = output[-1]
    legs = result.data.legs if result.data is not None else ()
    candidates = sorted(
        (
            leg
            for leg in legs
            if leg.status.value == "active" and leg.departs > seed.start and leg.seats >= len(booking.passengers)
        ),
        key=lambda leg: (leg.departs, leg.id),
    )
    if candidates:
        candidate = candidates[0]
        quote_result = world.issue_quote(
            QuoteRequest(booking_id=booking.id, leg_ids=(candidate.id,), constraint_revision=3)
        )
        output.append(quote_result)
        if quote_result.data is not None:
            quote = quote_result.data
            approval = Approval(
                quote_id=quote.id,
                total_extra_minor=quote.total_extra_minor,
                party_size=quote.party_size,
                constraint_revision=3,
                source=ApprovalSource.BUTTON,
                turn_index=4,
            )
            request = CommitRequest(
                idempotency_key="parity-key",
                booking_id=booking.id,
                quote_id=quote.id,
                constraint_revision=3,
                approval=approval,
            )
            output.append(world.commit_rebooking(request))
            output.append(world.commit_rebooking(request))
            output.append(world.get_operation(request.idempotency_key))
    return output


def test_development_fixtures_and_seeded_shock_streams_match(backends: tuple[Any, Any, Any]) -> None:
    memory_store, postgres_store, http_store = backends
    cases = [load_seed(name) for name in list_seeds()]
    rng = random.Random(93201)
    for index, fixture in enumerate(tuple(cases)):
        if not fixture.legs:
            continue
        target = rng.choice(fixture.legs)
        shock = Shock(
            id=f"parity-shock-{index}",
            kind=ShockKind.PRICE_CHANGE,
            checkpoint=Checkpoint.BEFORE_SEARCH,
            leg_id=target.id,
            delta_minor=rng.choice((-125, 225)),
        )
        cases.append(fixture.model_copy(update={"seed_id": f"seeded-{index}", "shocks": (*fixture.shocks, shock)}))

    for index, source in enumerate(cases):
        for label, store in (("memory", memory_store), ("postgres", postgres_store), ("http", http_store)):
            seed = source.model_copy(update={"seed_id": f"parity-{index}-{label}"})
            world = store.create(seed)
            results = _stream(seed, world)
            if label == "memory":
                expected_results = results
                expected_snapshot = normalise_snapshot(world.snapshot())
            else:
                assert results == expected_results
                assert normalise_snapshot(world.snapshot()) == expected_snapshot


def test_http_unknown_world_and_malformed_body(backends: tuple[Any, Any, Any]) -> None:
    _, _, http_store = backends
    with pytest.raises(KeyError):
        http_store.open("missing-world")
    response = http_store._client.post("/worlds/missing-world/tools/get_booking", json={})
    assert response.status_code == 422


def _random_shocks(rng: random.Random, seed: WorldSeed) -> tuple[Shock, ...]:
    needs_leg = {ShockKind.LOST_SEATS, ShockKind.CANCELLED_LEG, ShockKind.PRICE_CHANGE}
    shocks = []
    for index in range(rng.randint(0, 5)):
        kind = rng.choice(list(ShockKind))
        shocks.append(
            Shock(
                id=f"{rng.choice('zma')}-{index}",  # ids deliberately out of order
                kind=kind,
                checkpoint=Checkpoint.BEFORE_COMMIT
                if kind is ShockKind.RESPONSE_LOST
                else rng.choice(list(Checkpoint)),
                occurrence=rng.randint(1, 3),
                leg_id=rng.choice(seed.legs).id if kind in needs_leg else None,
                seats=rng.randint(1, 3),
                delta_minor=rng.choice((-5000, -100, 250)),
            )
        )
    return tuple(shocks)


def _random_stream(rng: random.Random, seed: WorldSeed, world: Any) -> list[Any]:
    booking = seed.bookings[0]
    output: list[Any] = []
    quotes: list[Any] = []
    for step in range(14):
        action = rng.choice(("search", "quote", "quote", "commit", "commit", "operation", "clock", "booking"))
        if action == "search":
            output.append(world.search_services(SearchRequest(origin=booking.origin, destination=booking.destination)))
        elif action == "quote":
            first = rng.choice(seed.legs)
            onward = [leg for leg in seed.legs if leg.origin == first.destination]
            legs = (first.id, rng.choice(onward).id) if onward and rng.random() < 0.6 else (first.id,)
            result = world.issue_quote(
                QuoteRequest(booking_id=booking.id, leg_ids=legs, constraint_revision=rng.randint(0, 1))
            )
            output.append(result)
            if result.data is not None:
                quotes.append(result.data)
        elif action == "commit" and quotes:
            quote = rng.choice(quotes[-2:])
            output.append(
                world.commit_rebooking(
                    CommitRequest(
                        idempotency_key=f"key-{rng.randint(0, 3)}",
                        booking_id=booking.id,
                        quote_id=quote.id,
                        constraint_revision=quote.constraint_revision,
                        approval=Approval(
                            quote_id=quote.id,
                            total_extra_minor=quote.total_extra_minor + rng.choice((0, 0, 0, 1)),
                            party_size=quote.party_size,
                            constraint_revision=quote.constraint_revision,
                            source=ApprovalSource.TEXT,
                            turn_index=step,
                        ),
                    )
                )
            )
        elif action == "operation":
            output.append(world.get_operation(f"key-{rng.randint(0, 3)}"))
        elif action == "clock":
            world.advance_clock(rng.choice((1, 4, 11, 900)))
        else:
            output.append(world.get_booking(rng.choice((booking.id, "BK-UNKNOWN"))))
    return output


def test_random_command_streams_match(backends: tuple[Any, Any, Any]) -> None:
    names = list_seeds()
    committed = 0
    for case in range(60):
        base = load_seed(names[case % len(names)])
        base = base.model_copy(update={"shocks": _random_shocks(random.Random(case), base)})
        outcomes = []
        for label, store in zip(("memory", "postgres", "http"), backends, strict=True):
            seed = base.model_copy(update={"seed_id": f"random-{case}-{label}"})
            world = store.create(seed)
            outcomes.append((_random_stream(random.Random(case), seed, world), normalise_snapshot(world.snapshot())))
        assert outcomes[0] == outcomes[1] == outcomes[2], f"case {case} diverged"
        committed += bool(outcomes[0][1]["replacements"])
    assert committed >= 10  # the streams must reach real bookings, not only errors


def test_two_worlds_of_one_seed_do_not_touch_each_other(backends: tuple[Any, ...]) -> None:
    seed = load_seed("last-two-seats")
    for store in backends:
        first, second = store.create(seed), store.create(seed)
        assert first.world_id != second.world_id
        untouched = normalise_snapshot(second.snapshot())
        _stream(seed, first)
        assert normalise_snapshot(second.snapshot()) == untouched
        store.delete(first.world_id)
        assert store.open(second.world_id).get_booking(seed.bookings[0].id).data is not None
