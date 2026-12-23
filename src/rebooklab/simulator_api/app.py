"""Internal HTTP interface for local simulator worlds."""

from __future__ import annotations

import os
from typing import Any, cast

import psycopg
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rebooklab.contracts.world import CommitRequest, QuoteRequest, SearchRequest, Shock, WorldSeed
from rebooklab.simulator_api.migrate import _DEFAULT_DIR, _MIGRATION
from rebooklab.simulator_api.postgres import PostgresWorldStore


class ClockBody(BaseModel):
    minutes: int = Field(ge=0)


class BookingBody(BaseModel):
    booking_id: str


class OperationBody(BaseModel):
    key: str


def create_app(store: Any) -> FastAPI:
    app = FastAPI(title="RebookLab internal simulator", docs_url=None, redoc_url=None)
    app.state.store = store

    def world(world_id: str) -> Any:
        try:
            return store.open(world_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown world") from exc

    @app.get("/health/live")
    def live() -> dict[str, str]:
        return {"status": "live"}

    @app.get("/health/ready")
    def ready() -> dict[str, Any]:
        if not isinstance(store, PostgresWorldStore):
            return {"ready": True, "database": "not-required", "migrations": True}
        try:
            with store.pool.connection() as connection:
                rows = cast(list[dict[str, Any]], connection.execute("SELECT name FROM schema_migrations").fetchall())
            root = os.environ.get("REBOOKLAB_MIGRATIONS")
            from pathlib import Path

            directory = Path(root) if root else _DEFAULT_DIR
            expected = {path.name for path in directory.glob("*.sql") if _MIGRATION.fullmatch(path.name)}
            applied = {row["name"] for row in rows}
            ok = expected <= applied
            return {"ready": ok, "database": "reachable", "migrations": ok}
        except psycopg.Error:
            return {"ready": False, "database": "unreachable", "migrations": False}

    @app.post("/worlds", status_code=201)
    def create_world(seed: WorldSeed) -> dict[str, str]:
        return {"world_id": store.create(seed).world_id}

    @app.get("/worlds/{world_id}")
    def open_world(world_id: str) -> dict[str, str]:
        return {"world_id": world(world_id).world_id}

    @app.delete("/worlds/{world_id}", status_code=204)
    def delete_world(world_id: str) -> None:
        try:
            store.delete(world_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown world") from exc

    @app.get("/worlds/{world_id}/airports")
    def airports(world_id: str) -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in world(world_id).airports()]

    @app.get("/worlds/{world_id}/now")
    def now(world_id: str) -> dict[str, int]:
        return {"now": world(world_id).now()}

    @app.post("/worlds/{world_id}/tools/get_booking")
    def get_booking(world_id: str, body: BookingBody) -> dict[str, Any]:
        return world(world_id).get_booking(body.booking_id).model_dump(mode="json")

    @app.post("/worlds/{world_id}/tools/search_services")
    def search_services(world_id: str, body: SearchRequest) -> dict[str, Any]:
        return world(world_id).search_services(body).model_dump(mode="json")

    @app.post("/worlds/{world_id}/tools/issue_quote")
    def issue_quote(world_id: str, body: QuoteRequest) -> dict[str, Any]:
        return world(world_id).issue_quote(body).model_dump(mode="json")

    @app.post("/worlds/{world_id}/tools/commit_rebooking")
    def commit_rebooking(world_id: str, body: CommitRequest) -> dict[str, Any]:
        return world(world_id).commit_rebooking(body).model_dump(mode="json")

    @app.post("/worlds/{world_id}/tools/get_operation")
    def get_operation(world_id: str, body: OperationBody) -> dict[str, Any]:
        return world(world_id).get_operation(body.key).model_dump(mode="json")

    @app.post("/control/{world_id}/clock")
    def clock(world_id: str, body: ClockBody) -> dict[str, bool]:
        world(world_id).advance_clock(body.minutes)
        return {"ok": True}

    @app.post("/control/{world_id}/shocks")
    def shock(world_id: str, body: Shock) -> dict[str, bool]:
        world(world_id).add_shock(body)
        return {"ok": True}

    @app.get("/control/{world_id}/snapshot")
    def snapshot(world_id: str) -> dict[str, Any]:
        return world(world_id).snapshot().model_dump(mode="json")

    return app


def main() -> None:
    dsn = os.environ.get("REBOOKLAB_DATABASE_URL")
    if not dsn:
        raise SystemExit("REBOOKLAB_DATABASE_URL is required")
    from rebooklab.simulator_api.migrate import migrate

    migrate(dsn)
    store = PostgresWorldStore(dsn)
    uvicorn.run(
        create_app(store),
        host=os.environ.get("REBOOKLAB_HOST", "127.0.0.1"),
        port=int(os.environ.get("REBOOKLAB_PORT", "8210")),
    )


if __name__ == "__main__":
    main()
