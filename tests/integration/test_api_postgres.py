from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import make_conninfo

from rebooklab.serving.app import create_app
from rebooklab.serving.settings import Settings
from rebooklab.simulator_api.migrate import migrate
from rebooklab.simulator_api.postgres import PostgresWorldStore

pytestmark = pytest.mark.postgres

_DSN = os.getenv("REBOOKLAB_TEST_DATABASE_URL", "postgresql://rebooklab:rebooklab@127.0.0.1:5645/rebooklab_test")


@contextmanager
def _database() -> Iterator[str]:
    schema = f"rebooklab_api_{uuid.uuid4().hex}"
    with psycopg.connect(_DSN, autocommit=True) as connection:
        connection.execute(f'CREATE SCHEMA "{schema}"')
    dsn = make_conninfo(_DSN, options=f"-csearch_path={schema}")
    try:
        migrate(dsn)
        yield dsn
    finally:
        with psycopg.connect(_DSN, autocommit=True) as connection:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _create(client: TestClient) -> str:
    response = client.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "rules"})
    assert response.status_code == 201
    return response.json()["session_id"]


def test_postgres_restart_mid_dialogue_continues_and_books() -> None:
    with _database() as dsn:
        settings = Settings(database_url=dsn, world_backend="postgres", promoted_file=Path("none.json"))
        client = TestClient(create_app(settings, world_store=PostgresWorldStore(dsn)))
        session_id = _create(client)
        token = client.cookies.get("rebooklab_client")
        assert token
        opening = (
            "My flight was cancelled. We're two people going from Alder to Bracken. "
            "We have to arrive by 6 pm and stay together. I can spend \u00a360 extra for both of us. "
            "I'd prefer a direct flight."
        )
        first = client.post(f"/v1/sessions/{session_id}/turns", json={"request_id": "opening001", "utterance": opening})
        assert first.status_code == 200 and first.json()["quote_label"] == "B"
        restarted = TestClient(
            create_app(settings, world_store=PostgresWorldStore(dsn)), headers={"X-RebookLab-Client": token}
        )
        revision = restarted.post(
            f"/v1/sessions/{session_id}/turns",
            json={
                "request_id": "revision001",
                "utterance": (
                    "Actually we need to be there by 5:30 pm. I can stretch to \u00a380 total. "
                    "Everything else stays the same."
                ),
            },
        )
        assert revision.status_code == 200 and revision.json()["quote_label"] == "D"
        approval = restarted.post(
            f"/v1/sessions/{session_id}/turns",
            json={"request_id": "approval001", "utterance": "Yes, book that one."},
        )
        assert approval.status_code == 200 and approval.json()["quote_label"] == "E"
        view = restarted.get(f"/v1/sessions/{session_id}").json()
        body = {
            "quote_id": view["quote"]["id"],
            "session_revision": view["state"]["revision"],
            "idempotency_key": "finalkey0001",
        }
        booked = restarted.post(f"/v1/sessions/{session_id}/confirm", json=body)
        assert booked.status_code == 200 and booked.json()["action"] == "booked"


def test_two_postgres_app_instances_cannot_double_book() -> None:
    with _database() as dsn:
        settings = Settings(database_url=dsn, world_backend="postgres", promoted_file=Path("none.json"))
        first = TestClient(create_app(settings, world_store=PostgresWorldStore(dsn)))
        session_id = _create(first)
        token = first.cookies.get("rebooklab_client")
        assert token
        opening = (
            "My flight was cancelled. We're two people going from Alder to Bracken. "
            "We have to arrive by 6 pm and stay together. I can spend \u00a360 extra for both of us. "
            "I'd prefer a direct flight."
        )
        for request_id, utterance in (
            ("opening001", opening),
            (
                "revision001",
                "Actually we need to be there by 5:30 pm. I can stretch to \u00a380 total. "
                "Everything else stays the same.",
            ),
            ("approval001", "Yes, book that one."),
        ):
            response = first.post(
                f"/v1/sessions/{session_id}/turns", json={"request_id": request_id, "utterance": utterance}
            )
            assert response.status_code == 200
        view = first.get(f"/v1/sessions/{session_id}").json()
        body = {
            "quote_id": view["quote"]["id"],
            "session_revision": view["state"]["revision"],
            "idempotency_key": "finalkey0001",
        }
        second = TestClient(
            create_app(settings, world_store=PostgresWorldStore(dsn)), headers={"X-RebookLab-Client": token}
        )
        barrier = threading.Barrier(2)
        responses: list[int] = []

        def confirm(client: TestClient) -> None:
            barrier.wait()
            response = client.post(f"/v1/sessions/{session_id}/confirm", json=body)
            responses.append(response.status_code)

        threads = [threading.Thread(target=confirm, args=(client,)) for client in (first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert all(not thread.is_alive() for thread in threads)
        assert sum(status == 200 for status in responses) == 1
        view = first.get(f"/v1/sessions/{session_id}").json()
        with psycopg.connect(dsn) as connection:
            world_row = connection.execute(
                "SELECT world_id FROM serving_sessions WHERE session_id=%s", (session_id,)
            ).fetchone()
        assert world_row is not None and view["booking"]["replacement_id"] is not None
        snapshot = PostgresWorldStore(dsn).open(str(world_row[0])).snapshot()
        assert len(snapshot.replacements) == 1
        commits = [action for action in snapshot.actions if action.kind == "commit_rebooking" and action.error is None]
        assert len(commits) == 1
