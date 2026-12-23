from __future__ import annotations

import hashlib
import json
import re
import secrets
from collections.abc import Callable
from contextlib import suppress
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

from rebooklab.contracts.agent import AgentTurn
from rebooklab.contracts.api import (
    ConfirmRequest,
    EventPage,
    ModelInfo,
    ScenarioInfo,
    SessionCreate,
    SessionEvent,
    SessionView,
    ShockRequest,
    TurnRequest,
)
from rebooklab.contracts.dialogue import BookingFacts
from rebooklab.contracts.world import Shock, WorldSeed, WorldStore
from rebooklab.dialogue.agent import Agent
from rebooklab.dialogue.session import AgentSession
from rebooklab.dialogue.state import initial_state
from rebooklab.serving.errors import ApiFault
from rebooklab.serving.settings import Settings
from rebooklab.serving.storage import SessionStore, StoredSession
from rebooklab.tools.toolbox import ToolBox

_ID = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
_SCENARIO_ID = re.compile(r"^[a-z0-9-]{1,64}$")


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _fixture_root(settings: Settings, directory: str) -> Any:
    root = settings.fixtures_dir
    root = root if root.name == "worlds" else root / "worlds"
    return root if directory == "worlds" else root.parent / directory


def _scenario_names(settings: Settings) -> list[str]:
    names = (path.stem for path in _fixture_root(settings, "worlds").glob("*.json"))
    return sorted(name for name in names if _SCENARIO_ID.fullmatch(name))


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


def register_session_routes(
    app: FastAPI,
    config: Settings,
    session_store: SessionStore,
    world_store: WorldStore,
    refresh_registry: Any,
    rate_check: Any,
    clock: Callable[[], float],
) -> None:
    def client_token(request: Request, response: Response) -> str:
        token = request.cookies.get("rebooklab_client") or request.headers.get("X-RebookLab-Client")
        if not token or len(token) > 256:
            token = secrets.token_urlsafe(32)
            response.set_cookie(
                "rebooklab_client", token, httponly=True, samesite="strict", secure=False, max_age=31_536_000
            )
        return _sha(token)

    def sweep() -> None:
        forget(session_store.expired(clock()))

    app.state.sweep = sweep

    def forget(sessions: list[StoredSession]) -> None:
        """The world goes first. If the simulator does not answer, the session stays for the next sweep."""
        for item in sessions:
            try:
                world_store.delete(item.world_id)
            except KeyError:
                pass
            except Exception:
                continue
            session_store.delete(item.session_id)

    def owned(request: Request, session_id: str) -> StoredSession:
        if not _ID.fullmatch(session_id):
            raise ApiFault("not_found", "Session not found.", 404)
        sweep()
        item = session_store.get(session_id)
        token = request.cookies.get("rebooklab_client") or request.headers.get("X-RebookLab-Client", "")
        if (
            item is None
            or not token
            or not secrets.compare_digest(item.identity_hash, _sha(token))
            or item.expires_at <= clock()
        ):
            raise ApiFault("not_found", "Session not found.", 404)
        rate_check(item.identity_hash)
        return item

    def claim_owned(request: Request, session_id: str) -> StoredSession:
        owned(request, session_id)  # a stranger must not be able to lock somebody's sandbox
        if not session_store.try_claim(session_id):
            raise ApiFault("session_busy", "A session operation is already being processed.", 409, True)
        item = session_store.get(session_id)  # read again, another request may have finished before the claim
        if item is None:
            raise ApiFault("not_found", "Session not found.", 404)
        return item

    def agent_for(item: StoredSession) -> Agent:
        try:
            world = world_store.open(item.world_id)
        except KeyError as exc:
            raise ApiFault("world_unavailable", "Session world is unavailable.", 503) from exc
        predictor = app.state.model_registry.load(item.model_id)
        toolbox = ToolBox(world, item.booking_id)
        return Agent(predictor, toolbox, session=item.agent)

    def event(
        item: StoredSession,
        kind: str,
        turn_index: int | None = None,
        summary: dict[str, str | int | bool | None] | None = None,
    ) -> None:
        item.events.append(
            SessionEvent(
                cursor=len(item.events) + 1, type=kind, turn_index=turn_index, summary=summary or {}
            ).model_dump(mode="json")
        )

    def view(item: StoredSession) -> SessionView:
        world = world_store.open(item.world_id)
        snap = world.snapshot()
        booking = next(x for x in snap.bookings if x.id == item.booking_id)
        original = next((x for x in snap.legs if x.id == booking.original_leg_id), None)
        turns = tuple(AgentTurn.model_validate(row) for row in item.turns)
        options = turns[-1].options if turns else ()
        return SessionView(
            session_id=item.session_id,
            scenario=item.scenario,
            model=app.state.model_registry.session_info(item.model_id),
            now=world.now(),
            booking=booking,
            original_leg=original,
            airports=world.airports(),
            state=item.agent.state,
            options=options,
            quote=item.agent.active_quote,
            quote_label=item.agent.quote_label,
            turns=turns,
            finished=item.agent.terminal is not None,
            expires_in_seconds=max(0, int(item.expires_at - clock())),
        )

    @app.get("/v1/scenarios", response_model=tuple[ScenarioInfo, ...])
    def scenarios() -> tuple[ScenarioInfo, ...]:
        return tuple(_load_scenario(config, name)[1] for name in _scenario_names(config))

    @app.get("/v1/models", response_model=tuple[ModelInfo, ...])
    def models() -> tuple[ModelInfo, ...]:
        registry = refresh_registry()
        return tuple(registry[key] for key in sorted(registry))

    @app.get("/v1/models/{model_id}")
    def model_card(model_id: str) -> dict[str, Any]:
        if not _ID.fullmatch(model_id):
            raise ApiFault("not_found", "Model not found.", 404)
        info = refresh_registry().get(model_id)
        if info is None:
            raise ApiFault("not_found", "Model not found.", 404)
        result = info.model_dump(mode="json")
        if model_id != "rules":
            try:
                folder = (config.model_dir.resolve() / model_id).resolve()
                if config.model_dir.resolve() not in folder.parents:
                    raise OSError("invalid model directory")
                result["manifest"] = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
                curves = folder / "curves.json"
                result["curves"] = json.loads(curves.read_text(encoding="utf-8")) if curves.is_file() else None
                card = config.fixtures_dir.parent / "data" / "dataset-card.json"
                result["dataset_card"] = json.loads(card.read_text(encoding="utf-8")) if card.is_file() else None
            except (OSError, ValueError):
                raise ApiFault("model_unavailable", f"Model {model_id} manifest unavailable.", 503) from None
        return result

    @app.post(
        "/v1/sessions",
        response_model=SessionView,
        status_code=201,
        description="Named scenarios are fixed; seed labels the local sandbox and does not alter fixture content.",
    )
    def create_session(body: SessionCreate, request: Request, response: Response) -> SessionView:
        sweep()
        owner = client_token(request, response)
        rate_check(owner)
        try:
            seed, _ = _load_scenario(config, body.scenario)
        except (ValueError, OSError) as exc:
            raise ApiFault("scenario_not_found", "Scenario not found.", 404) from exc
        registry = refresh_registry()
        selected = body.model
        if selected == "default":
            promoted = next((k for k, v in registry.items() if v.promoted), "rules")
            selected = promoted
        if selected not in registry:
            raise ApiFault("model_not_found", f"Unknown model: {selected}", 404)
        world = world_store.create(seed)
        booking = seed.bookings[0]
        state = initial_state(
            BookingFacts(origin=booking.origin, destination=booking.destination, party_size=len(booking.passengers))
        )
        now = clock()
        item = StoredSession(
            uuid4().hex,
            owner,
            body.scenario,
            selected,
            world.world_id,
            booking.id,
            body.seed,
            AgentSession(booking=booking, state=state),
            now,
            now + config.session_ttl_seconds,
        )
        event(item, "session_created")
        session_store.create(item)
        # A visitor who opens many sandboxes loses the oldest one instead of being locked out.
        forget(session_store.surplus(owner, config.max_sessions_per_identity))
        return view(item)

    @app.get("/v1/sessions/{session_id}", response_model=SessionView)
    def get_session(session_id: str, request: Request) -> SessionView:
        return view(owned(request, session_id))

    def mutate_turn(session_id: str, request: Request, operation: str, body: Any) -> AgentTurn:
        item = claim_owned(request, session_id)
        try:
            key = body.request_id if operation == "turn" else f"confirm:{body.idempotency_key}"
            fingerprint = json.dumps(body.model_dump(mode="json"), sort_keys=True)
            if key in item.replay:
                saved = item.replay[key]
                if saved.get("fingerprint") != fingerprint:
                    raise ApiFault("idempotency_conflict", "Request key was reused with different contents.", 409)
                return AgentTurn.model_validate(saved["result"])
            if operation == "confirm" and (
                item.agent.active_quote is None
                or body.quote_id != item.agent.active_quote.id
                or body.session_revision != item.agent.state.revision
            ):
                raise ApiFault("confirmation_mismatch", "Quote or session revision is no longer current.", 409)
            if not app.state.prediction_slots.acquire(blocking=False):
                raise ApiFault("prediction_capacity", "Prediction capacity is full.", 503, True)
            try:
                agent = agent_for(item)
                result = (
                    agent.handle_text(body.utterance)
                    if operation == "turn"
                    else agent.confirm_quote(body.quote_id, body.session_revision, body.idempotency_key)
                )
            finally:
                app.state.prediction_slots.release()
            item.agent = agent.session
            item.turns.append(result.model_dump(mode="json"))
            item.expires_at = clock() + config.session_ttl_seconds
            event(
                item, operation, result.turn_index, {"action": result.action.value, "revision": result.state.revision}
            )
            item.replay[key] = {"fingerprint": fingerprint, "result": result.model_dump(mode="json")}
            session_store.save(item)
            return result
        finally:
            session_store.release(item)

    @app.post("/v1/sessions/{session_id}/turns", response_model=AgentTurn)
    def turn(session_id: str, body: TurnRequest, request: Request) -> AgentTurn:
        return mutate_turn(session_id, request, "turn", body)

    @app.post("/v1/sessions/{session_id}/confirm", response_model=AgentTurn)
    def confirm(session_id: str, body: ConfirmRequest, request: Request) -> AgentTurn:
        return mutate_turn(session_id, request, "confirm", body)

    @app.post("/v1/sessions/{session_id}/shocks", response_model=SessionView)
    def shock(session_id: str, body: ShockRequest, request: Request) -> SessionView:
        item = claim_owned(request, session_id)
        try:
            key = f"shock:{body.request_id}"
            fingerprint = json.dumps(body.model_dump(mode="json"), sort_keys=True)
            prior = item.replay.get(key)
            if prior is not None:
                if prior.get("fingerprint") != fingerprint:
                    raise ApiFault("idempotency_conflict", "Request key was reused with different contents.", 409)
                return SessionView.model_validate(prior["result"])
            try:
                world = world_store.open(item.world_id)
                world.add_shock(
                    Shock(
                        id=body.request_id,
                        kind=body.kind,
                        checkpoint=body.checkpoint,
                        leg_id=body.leg_id,
                        seats=body.seats,
                        delta_minor=body.delta_minor,
                    )
                )
            except (ValueError, KeyError) as exc:
                raise ApiFault("invalid_shock", "Shock could not be scheduled.", 409) from exc
            event(item, "shock_scheduled", summary={"kind": body.kind.value, "checkpoint": body.checkpoint.value})
            session_store.save(item)
            result = view(item)
            item.replay[key] = {"fingerprint": fingerprint, "result": result.model_dump(mode="json")}
            session_store.save(item)
            return result
        finally:
            session_store.release(item)

    @app.post("/v1/sessions/{session_id}/reset", response_model=SessionView)
    def reset(session_id: str, request: Request) -> SessionView:
        item = claim_owned(request, session_id)
        try:
            old_world = item.world_id
            seed, _ = _load_scenario(config, item.scenario)
            world = world_store.create(seed)
            booking = seed.bookings[0]
            predictor = app.state.model_registry.load(item.model_id)
            agent = Agent(predictor, ToolBox(world, booking.id))
            item.world_id, item.booking_id, item.agent = world.world_id, booking.id, agent.session
            item.turns, item.replay = [], {}
            item.expires_at = clock() + config.session_ttl_seconds
            event(item, "session_reset")
            session_store.save(item)
            with suppress(KeyError):
                world_store.delete(old_world)
            return view(item)
        finally:
            session_store.release(item)

    @app.get("/v1/sessions/{session_id}/events")
    def events(session_id: str, request: Request, cursor: int = 0) -> Any:
        item = owned(request, session_id)
        resume = request.headers.get("last-event-id")
        if resume and resume.isdigit():
            cursor = max(cursor, int(resume))
        rows = [SessionEvent.model_validate(x) for x in item.events if int(str(x["cursor"])) > cursor]
        next_cursor = rows[-1].cursor if rows else cursor
        if "text/event-stream" in request.headers.get("accept", ""):

            async def stream() -> Any:
                for row in rows:
                    yield f"id: {row.cursor}\nevent: {row.type}\ndata: {row.model_dump_json()}\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")
        return EventPage(events=tuple(rows), next_cursor=next_cursor)
