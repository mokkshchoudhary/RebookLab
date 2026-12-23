from __future__ import annotations

import os
import uuid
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


def test_postgres_session_resumes_after_app_restart() -> None:
    dsn = os.getenv(
        "REBOOKLAB_TEST_DATABASE_URL",
        "postgresql://rebooklab:rebooklab@127.0.0.1:5645/rebooklab_test",
    )
    schema = f"rebooklab_api_{uuid.uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(f'CREATE SCHEMA "{schema}"')
    isolated_dsn = make_conninfo(dsn, options=f"-csearch_path={schema}")
    try:
        migrate(isolated_dsn)
        settings = Settings(database_url=isolated_dsn, world_backend="postgres", promoted_file=Path("none.json"))
        app = create_app(settings, world_store=PostgresWorldStore(isolated_dsn))
        first_client = TestClient(app)
        created = first_client.post("/v1/sessions", json={"scenario": "last-two-seats"})
        assert created.status_code == 201
        session_id = created.json()["session_id"]
        token = first_client.cookies.get("rebooklab_client")
        assert token
        turn = first_client.post(
            f"/v1/sessions/{session_id}/turns",
            json={
                "request_id": "mid-dialogue1",
                "utterance": "My flight was cancelled. We're two people going from Alder to Bracken. "
                "We have to arrive by 6 pm and stay together. I can spend \u00a360 extra for both of us. "
                "I'd prefer a direct flight.",
            },
        )
        assert turn.status_code == 200 and turn.json()["quote_label"] == "B"

        restarted_app = create_app(settings, world_store=PostgresWorldStore(isolated_dsn))
        restarted_client = TestClient(restarted_app, headers={"X-RebookLab-Client": token})
        resumed = restarted_client.get(f"/v1/sessions/{session_id}")
        assert resumed.status_code == 200
        assert resumed.json()["quote_label"] == "B"
        assert resumed.json()["state"]["revision"] == turn.json()["state"]["revision"]
    finally:
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(f'DROP SCHEMA "{schema}" CASCADE')
