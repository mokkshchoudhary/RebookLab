from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from rebooklab.contracts.api import (
    ApiError,
    ModelInfo,
    Readiness,
    ScenarioInfo,
)
from rebooklab.contracts.world import WorldSeed, WorldStore
from rebooklab.serving.errors import ApiFault
from rebooklab.serving.registry import ModelRegistry
from rebooklab.serving.settings import Settings
from rebooklab.serving.storage import MemorySessionStore, PostgresSessionStore, SessionStore
from rebooklab.simulator_api.client import HttpWorldStore
from rebooklab.simulator_api.postgres import PostgresWorldStore
from rebooklab.world.memory import MemoryWorldStore

_ID = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
_CASE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_SCENARIO_ID = re.compile(r"^[a-z0-9-]{1,64}$")
_LOG = logging.getLogger(__name__)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _security_headers(response: Response) -> Response:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


def _origin(value: str) -> str:
    """localhost and 127.0.0.1 are the same machine, whichever one the visitor typed."""
    return value.rstrip("/").replace("//localhost:", "//127.0.0.1:")


def _fixture_root(settings: Settings, directory: str) -> Path:
    root = settings.fixtures_dir
    root = root if root.name == "worlds" else root / "worlds"
    return root if directory == "worlds" else root.parent / directory


def _scenario_names(settings: Settings) -> list[str]:
    return sorted(
        path.stem for path in _fixture_root(settings, "worlds").glob("*.json") if _SCENARIO_ID.fullmatch(path.stem)
    )


def _load_scenario(settings: Settings, name: str) -> tuple[WorldSeed, ScenarioInfo]:
    if not _SCENARIO_ID.fullmatch(name):
        raise ValueError("invalid scenario name")
    seed = WorldSeed.model_validate_json(
        (_fixture_root(settings, "worlds") / f"{name}.json").read_text(encoding="utf-8-sig")
    )
    metadata_path = _fixture_root(settings, "scenarios") / f"{name}.json"
    try:
        metadata = ScenarioInfo.model_validate_json(metadata_path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        metadata = ScenarioInfo(
            name=name,
            title=name.replace("-", " ").title(),
            summary=f"Fictional disruption scenario with {len(seed.legs)} services.",
            opening_suggestion="",
        )
    if metadata.name != name:
        raise ValueError("scenario metadata name does not match its fixture")
    return seed, metadata


def create_app(
    settings: Settings | None = None,
    session_store: SessionStore | None = None,
    world_store: WorldStore | None = None,
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    config = settings or Settings.from_env()
    if session_store is None:
        session_store = PostgresSessionStore(config.database_url) if config.database_url else MemorySessionStore()
    if world_store is None:
        if config.world_backend == "postgres" and config.database_url:
            world_store = PostgresWorldStore(config.database_url)
        elif config.world_backend == "http" and config.simulator_url:
            world_store = HttpWorldStore(config.simulator_url)
        else:
            world_store = MemoryWorldStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Expired sandboxes disappear also when nobody visits."""
        stop = threading.Event()

        def clean() -> None:
            while not stop.wait(60):
                with suppress(Exception):
                    app.state.sweep()

        threading.Thread(target=clean, name="session-cleanup", daemon=True).start()
        yield
        stop.set()

    app = FastAPI(title="RebookLab local agent API", version="1.0.0", lifespan=lifespan)
    app.state.settings = config
    app.state.sessions = session_store
    app.state.worlds = world_store
    app.state.model_registry = ModelRegistry(config)
    app.state.registry = app.state.model_registry.refresh()
    app.state.rate = defaultdict(deque)
    app.state.rate_lock = threading.Lock()
    app.state.prediction_slots = threading.BoundedSemaphore(config.max_predictions)

    def rate_check(owner: str) -> None:
        now = time.monotonic()
        queue = app.state.rate[owner]
        with app.state.rate_lock:
            while queue and queue[0] <= now - 60:
                queue.popleft()
            if len(queue) >= config.rate_limit_per_minute:
                raise ApiFault("rate_limited", "Request rate limit exceeded.", 429, True)
            queue.append(now)

    def refresh_registry() -> dict[str, ModelInfo]:
        app.state.registry = app.state.model_registry.refresh()
        return app.state.registry

    @app.middleware("http")
    async def secure(request: Request, call_next: Any) -> Response:
        if (
            request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and request.headers.get("origin")
            and _origin(request.headers["origin"]) != _origin(config.web_origin)
        ):
            denied = JSONResponse(
                status_code=403,
                content=ApiError(code="origin_denied", message="Origin is not allowed.").model_dump(mode="json"),
            )
            return _security_headers(denied)
        if request.method in {"POST", "PUT", "PATCH"}:
            length = request.headers.get("content-length")
            if length and (not length.isdigit() or int(length) > 16 * 1024):
                too_large = JSONResponse(
                    status_code=413,
                    content=ApiError(code="body_too_large", message="Request body exceeds 16 KiB.").model_dump(
                        mode="json"
                    ),
                )
                return _security_headers(too_large)
            body = await request.body()
            if len(body) > 16 * 1024:
                too_large = JSONResponse(
                    status_code=413,
                    content=ApiError(code="body_too_large", message="Request body exceeds 16 KiB.").model_dump(
                        mode="json"
                    ),
                )
                return _security_headers(too_large)
        response = await call_next(request)
        return _security_headers(response)

    @app.exception_handler(ApiFault)
    async def api_fault(_: Request, exc: ApiFault) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content=ApiError(code=exc.code, message=exc.message, retryable=exc.retryable).model_dump(mode="json"),
        )

    @app.exception_handler(ValidationError)
    async def validation_error(_: Request, exc: ValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422, content=ApiError(code="invalid_request", message=str(exc)).model_dump(mode="json")
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ApiError(code="invalid_request", message=str(exc)).model_dump(mode="json"),
        )

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, __: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=ApiError(code="internal_error", message="The request could not be completed.").model_dump(
                mode="json"
            ),
        )

    @app.get("/health/live")
    def live() -> dict[str, bool]:
        return {"live": True}

    @app.get("/health/ready", response_model=Readiness)
    def ready() -> Readiness:
        checks = {
            "models": False,
            "simulator": False,
            "database": config.database_url is None,
            "migrations": config.database_url is None,
        }
        try:
            registry = refresh_registry()
            app.state.model_registry.load("rules")
            promoted = next((key for key, info in registry.items() if info.promoted), "rules")
            app.state.model_registry.load(promoted)
            checks["models"] = True
        except Exception:
            checks["models"] = False
        try:
            probe = (
                world_store.create(
                    WorldSeed.model_validate_json(
                        (_fixture_root(config, "worlds") / f"{_scenario_names(config)[0]}.json").read_text(
                            encoding="utf-8-sig"
                        )
                    )
                )
                if _scenario_names(config)
                else None
            )
            if probe is not None:
                world_store.delete(probe.world_id)
                checks["simulator"] = True
        except Exception:
            checks["simulator"] = False
        if config.database_url:
            try:
                import psycopg

                with psycopg.connect(config.database_url) as connection:
                    connection.execute("SELECT 1")
                    row = connection.execute(
                        "SELECT 1 FROM schema_migrations WHERE name='0002_sessions.sql'"
                    ).fetchone()
                checks["database"] = True
                checks["migrations"] = row is not None
            except Exception:
                checks["database"] = False
                checks["migrations"] = False
        if config.world_backend == "http":
            if not config.simulator_url:
                checks["simulator"] = False
            else:
                try:
                    import httpx

                    ready_response = httpx.get(f"{config.simulator_url.rstrip('/')}/health/ready", timeout=1)
                    checks["simulator"] = ready_response.is_success
                except Exception:
                    checks["simulator"] = False
        return Readiness(ready=all(checks.values()), checks=checks)

    from rebooklab.serving.sessions import register_session_routes

    register_session_routes(app, config, session_store, world_store, refresh_registry, rate_check, clock)

    from rebooklab.serving.runs import register_run_routes

    register_run_routes(app, config)
    return app


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    if settings.database_url:
        from rebooklab.simulator_api.migrate import migrate

        migrate(settings.database_url)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
