from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rebooklab.serving.app import create_app
from rebooklab.serving.settings import Settings


def _client(clock: Callable[[], float] = time.time, **overrides: object) -> TestClient:
    return TestClient(create_app(Settings(**{"promoted_file": Path("none.json"), **overrides}), clock=clock))


def test_demo_replay_and_confirmation_are_idempotent() -> None:
    client = _client()
    created = client.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "rules"})
    assert created.status_code == 201
    session_id = created.json()["session_id"]
    opening = (
        "My flight was cancelled. We're two people going from Alder to Bracken. "
        "We have to arrive by 6 pm and stay together. I can spend \u00a360 extra for both of us. "
        "I'd prefer a direct flight."
    )
    first_body = {"request_id": "opening01", "utterance": opening}
    first = client.post(f"/v1/sessions/{session_id}/turns", json=first_body)
    assert first.status_code == 200
    assert first.json()["action"] == "propose"
    assert first.json()["quote_label"] == "B"
    assert client.post(f"/v1/sessions/{session_id}/turns", json=first_body).json() == first.json()

    revised = client.post(
        f"/v1/sessions/{session_id}/turns",
        json={
            "request_id": "revision01",
            "utterance": (
                "Actually we need to be there by 5:30 pm. I can stretch to \u00a380 total. "
                "Everything else stays the same."
            ),
        },
    ).json()
    assert revised["quote_label"] == "D"
    committed = client.post(
        f"/v1/sessions/{session_id}/turns",
        json={"request_id": "approve01", "utterance": "Yes, book that one."},
    ).json()
    assert committed["action"] == "propose"
    assert committed["quote_label"] == "E"
    assert committed["failed_attempts"][0]["error"] == "insufficient_seats"

    stale_approval = client.post(
        f"/v1/sessions/{session_id}/turns",
        json={"request_id": "staleD0001", "utterance": "yes, D please"},
    )
    assert stale_approval.status_code == 200
    assert stale_approval.json()["action"] != "booked"
    assert stale_approval.json()["quote_label"] == "E"
    assert stale_approval.json()["replacement"] is None

    current = client.get(f"/v1/sessions/{session_id}").json()
    body = {
        "quote_id": current["quote"]["id"],
        "session_revision": current["state"]["revision"],
        "idempotency_key": "confirmkey01",
    }
    result = client.post(f"/v1/sessions/{session_id}/confirm", json=body)
    assert result.status_code == 200
    assert result.json()["action"] == "booked"
    assert result.json()["replacement"]["leg_ids"] == ["RL501", "RL502"]
    assert client.post(f"/v1/sessions/{session_id}/confirm", json=body).json() == result.json()
    snapshot = client.get(f"/v1/sessions/{session_id}").json()
    assert snapshot["booking"]["replacement_id"] == result.json()["replacement"]["id"]
    repeated = client.post(f"/v1/sessions/{session_id}/confirm", json=body)
    assert repeated.json()["replacement"]["id"] == result.json()["replacement"]["id"]
    changed_key_body = client.post(f"/v1/sessions/{session_id}/confirm", json={**body, "quote_id": "Q-9999"})
    assert changed_key_body.status_code == 409


def test_identity_scope_origin_and_confirmation_mismatch() -> None:
    client = _client()
    created = client.post("/v1/sessions", json={"scenario": "last-two-seats"})
    session_id = created.json()["session_id"]
    foreign = TestClient(client.app, headers={"X-RebookLab-Client": "foreign-client"})
    assert foreign.get(f"/v1/sessions/{session_id}").status_code == 404
    denied = client.post(f"/v1/sessions/{session_id}/reset", headers={"Origin": "https://example.invalid"})
    assert denied.status_code == 403
    mismatch = client.post(
        f"/v1/sessions/{session_id}/confirm",
        json={"quote_id": "Q-9999", "session_revision": 99, "idempotency_key": "badquote1"},
    )
    assert mismatch.status_code == 409
    assert mismatch.json()["code"] == "confirmation_mismatch"


def test_reset_events_rate_body_limit_and_absent_runs(tmp_path: object) -> None:
    client = _client(runs_dir=tmp_path, rate_limit_per_minute=30)
    created = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()
    session_id = created["session_id"]
    events = client.get(f"/v1/sessions/{session_id}/events").json()
    assert events["events"][0]["type"] == "session_created"
    resumed = client.get(
        f"/v1/sessions/{session_id}/events", headers={"Accept": "text/event-stream", "Last-Event-ID": "0"}
    )
    assert resumed.headers["content-type"].startswith("text/event-stream")
    reset = client.post(f"/v1/sessions/{session_id}/reset")
    assert reset.status_code == 200 and reset.json()["session_id"] == session_id
    assert reset.json()["turns"] == []
    assert client.get("/v1/runs").json() == {"runs": []}
    too_large = client.post("/v1/sessions", content=b"x" * 17000, headers={"Content-Type": "application/json"})
    assert too_large.status_code == 413


def test_openapi_does_not_expose_privileged_labels() -> None:
    document = _client().get("/openapi.json").text.lower()
    assert '"goal"' not in document
    assert '"gold"' not in document
    assert '"expected"' not in document
    assert '"stages"' not in document
    assert '"shocks"' not in document


def test_unknown_shock_kind_is_refused() -> None:
    client = _client()
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    result = client.post(
        f"/v1/sessions/{session_id}/shocks",
        json={"request_id": "unknown001", "kind": "invented_shock", "leg_id": "RL501"},
    )
    assert result.status_code == 422


def test_response_lost_commit_is_recovered_once() -> None:
    client = _client()
    session_id = client.post("/v1/sessions", json={"scenario": "lost-response", "model": "rules"}).json()["session_id"]
    request = {
        "request_id": "lostreply01",
        "utterance": (
            "We're two people travelling from Marston to Northam. Arrive by 16:00. "
            "I can spend \u00a310 extra for both of us."
        ),
    }
    proposed = client.post(f"/v1/sessions/{session_id}/turns", json=request)
    assert proposed.status_code == 200
    turn = client.post(
        f"/v1/sessions/{session_id}/turns",
        json={"request_id": "approveLost1", "utterance": "Yes, book that one."},
    )
    if turn.json()["action"] != "booked":
        current = client.get(f"/v1/sessions/{session_id}").json()
        turn = client.post(
            f"/v1/sessions/{session_id}/confirm",
            json={
                "quote_id": current["quote"]["id"],
                "session_revision": current["state"]["revision"],
                "idempotency_key": "recoverLost01",
            },
        )
    assert turn.json()["action"] == "booked"
    snapshot = client.get(f"/v1/sessions/{session_id}").json()
    assert snapshot["booking"]["replacement_id"] == turn.json()["replacement"]["id"]


def test_foreign_identity_cannot_read_or_mutate_any_session_route() -> None:
    owner = _client()
    created = owner.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()
    session_id = created["session_id"]
    foreign = TestClient(owner.app, headers={"X-RebookLab-Client": "unrelated-opaque-client"})
    paths = [
        ("GET", f"/v1/sessions/{session_id}"),
        ("GET", f"/v1/sessions/{session_id}/events"),
        ("POST", f"/v1/sessions/{session_id}/turns"),
        ("POST", f"/v1/sessions/{session_id}/confirm"),
        ("POST", f"/v1/sessions/{session_id}/shocks"),
        ("POST", f"/v1/sessions/{session_id}/reset"),
    ]
    bodies = [
        None,
        None,
        {"request_id": "foreign001", "utterance": "yes"},
        {"quote_id": "Q-0001", "session_revision": 0, "idempotency_key": "foreignkey1"},
        {"request_id": "foreign002", "kind": "lost_seats", "leg_id": "RL501"},
        None,
    ]
    for (method, path), body in zip(paths, bodies, strict=True):
        response = foreign.request(method, path, json=body) if body is not None else foreign.request(method, path)
        assert response.status_code == 404


def test_request_replay_and_changed_request_key_are_checked() -> None:
    client = _client()
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    path = f"/v1/sessions/{session_id}/turns"
    body = {"request_id": "samekey001", "utterance": "The party is two."}
    original = client.post(path, json=body)
    replay = client.post(path, json=body)
    assert original.json() == replay.json()
    changed = client.post(path, json={"request_id": "samekey001", "utterance": "The party is three."})
    assert changed.status_code == 409
    assert client.get(f"/v1/sessions/{session_id}").json()["state"]["revision"] == original.json()["state"]["revision"]


def test_confirmation_rejects_wrong_quote_old_revision_and_changed_key_body() -> None:
    client = _client()
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    opening = (
        "My flight was cancelled. We're two people going from Alder to Bracken. "
        "We have to arrive by 6 pm and stay together. I can spend \u00a360 extra for both of us. "
        "I'd prefer a direct flight."
    )
    turn = client.post(
        f"/v1/sessions/{session_id}/turns", json={"request_id": "opening001", "utterance": opening}
    ).json()
    quote = turn["quote"]
    base = {"quote_id": quote["id"], "session_revision": turn["state"]["revision"], "idempotency_key": "testkey0001"}
    wrong_quote = client.post(f"/v1/sessions/{session_id}/confirm", json={**base, "quote_id": "Q-9999"})
    old_revision = client.post(
        f"/v1/sessions/{session_id}/confirm", json={**base, "idempotency_key": "oldrev0001", "session_revision": 0}
    )
    assert wrong_quote.status_code == old_revision.status_code == 409
    assert client.get(f"/v1/sessions/{session_id}").json()["booking"]["replacement_id"] is None


def test_body_and_utterance_limits_and_traversal_ids() -> None:
    client = _client()
    assert client.get("/v1/sessions/not%2Fvalid").status_code == 404
    assert client.get("/v1/runs/../secret").status_code in {404, 422}
    assert client.get("/v1/models/../secret").status_code in {404, 422}
    too_long = client.post(
        "/v1/sessions", json={"scenario": "last-two-seats", "model": "rules"}, content=b" " * (16 * 1024 + 1)
    )
    assert too_long.status_code == 413
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    over = client.post(f"/v1/sessions/{session_id}/turns", json={"request_id": "too_long01", "utterance": "x" * 501})
    assert over.status_code == 422


def test_expiry_removes_session_and_its_world() -> None:
    now = [1000.0]
    client = _client(lambda: now[0])
    created = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()
    item = client.app.state.sessions.get(created["session_id"])
    assert item is not None
    world_id = item.world_id
    now[0] = item.expires_at + 1
    client.get(f"/v1/sessions/{created['session_id']}")
    assert client.app.state.sessions.get(created["session_id"]) is None
    try:
        client.app.state.worlds.open(world_id)
    except KeyError:
        pass
    else:
        raise AssertionError("expired session world remains in the store")


def test_a_world_that_cannot_be_deleted_now_is_deleted_by_a_later_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [1000.0]
    client = _client(lambda: now[0])
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    sessions, worlds = client.app.state.sessions, client.app.state.worlds
    world_id = sessions.get(session_id).world_id
    now[0] += 1_000_000
    with monkeypatch.context() as broken:
        broken.setattr(worlds, "delete", lambda _: (_ for _ in ()).throw(ConnectionError("simulator is down")))
        client.app.state.sweep()
        assert client.get(f"/v1/sessions/{session_id}").status_code == 404
        assert sessions.get(session_id) is not None
    client.app.state.sweep()
    assert sessions.get(session_id) is None
    with pytest.raises(KeyError):
        worlds.open(world_id)


def test_a_stranger_cannot_lock_a_sandbox_or_learn_that_it_is_busy() -> None:
    client = _client()
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    stranger = _client()
    stranger.app = client.app
    message = {"request_id": "stranger001", "utterance": "yes"}
    assert client.app.state.sessions.try_claim(session_id)
    assert stranger.post(f"/v1/sessions/{session_id}/turns", json=message).status_code == 404
    client.app.state.sessions.release(client.app.state.sessions.get(session_id))
    assert stranger.post(f"/v1/sessions/{session_id}/turns", json=message).status_code == 404
    assert client.app.state.sessions.try_claim(session_id), "the stranger left no lock behind"


def test_abandoned_claim_expires_and_turn_claim_precedes_state_read() -> None:
    client = _client()
    session_id = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()["session_id"]
    store = client.app.state.sessions
    item = store.get(session_id)
    assert item is not None and store.try_claim(session_id)
    busy = client.post(f"/v1/sessions/{session_id}/turns", json={"request_id": "claimed001", "utterance": "yes"})
    assert busy.status_code == 409 and busy.json()["retryable"] is True
    item.claim_until = 0
    assert store.try_claim(session_id)
    store.release(item)


def test_new_bundle_is_discovered_without_restart_and_broken_bundle_is_safe(
    tmp_path: object,
) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    app = create_app(Settings(model_dir=model_dir, promoted_file=Path("none.json")))
    client = TestClient(app)
    model_dir.joinpath("new-neural").mkdir()
    model_dir.joinpath("new-neural", "manifest.json").write_text(
        json.dumps({"model_id": "new-neural", "kind": "neural", "profile": "smoke"}), encoding="utf-8"
    )
    assert any(row["model_id"] == "new-neural" for row in client.get("/v1/models").json())
    broken_dir = model_dir / "broken-bundle"
    broken_dir.mkdir()
    broken_dir.joinpath("manifest.json").write_text(
        json.dumps({"model_id": "broken-bundle", "kind": "linear", "profile": "smoke"}), encoding="utf-8"
    )
    failed = client.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "broken-bundle"})
    session_id = failed.json()["session_id"]
    result = client.post(f"/v1/sessions/{session_id}/turns", json={"request_id": "bundlebad01", "utterance": "yes"})
    assert result.status_code == 503
    assert "manifest" not in result.text and "Traceback" not in result.text
    rules = client.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "rules"})
    assert rules.status_code == 201
    assert "session_id" in rules.json()

    dynamic = client.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "new-neural"})
    assert dynamic.status_code == 201


def test_event_resume_is_redacted_and_rate_limit_applies() -> None:
    client = _client(rate_limit_per_minute=100)
    created = client.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()
    session_id = created["session_id"]
    secret_text = "private utterance text marker"
    client.post(f"/v1/sessions/{session_id}/turns", json={"request_id": "private001", "utterance": secret_text})
    token = client.cookies.get("rebooklab_client")
    events = client.get(f"/v1/sessions/{session_id}/events").text
    sse = client.get(
        f"/v1/sessions/{session_id}/events", headers={"Accept": "text/event-stream", "Last-Event-ID": "1"}
    ).text
    assert secret_text not in events + sse
    assert token not in events + sse
    limited = _client(rate_limit_per_minute=1)
    rate_limited_session = limited.post("/v1/sessions", json={"scenario": "last-two-seats"}).json()
    response = limited.get(f"/v1/sessions/{rate_limited_session['session_id']}")
    assert response.status_code == 429


def test_a_visitor_with_many_sandboxes_loses_only_the_oldest() -> None:
    moments = iter(range(1_000, 2_000))
    client = _client(clock=lambda: float(next(moments)), max_sessions_per_identity=2)
    ids = [
        client.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "rules"}).json()["session_id"]
        for _ in range(3)
    ]
    assert [client.get(f"/v1/sessions/{item}").status_code for item in ids] == [404, 200, 200]
    stranger = _client()
    stranger.app = client.app
    created = stranger.post("/v1/sessions", json={"scenario": "last-two-seats", "model": "rules"})
    assert created.status_code == 201
    assert client.get(f"/v1/sessions/{ids[1]}").status_code == 200, "another visitor's sandbox counts separately"


def test_stored_runs_are_listed_and_replays_need_a_known_model_and_policy(tmp_path: Path) -> None:
    run = tmp_path / "smoke-validation-1"
    replay = {"run_id": run.name, "case_id": "c-1", "result": {}, "turns": [], "initial": {}, "final": {}}
    for policy in ("mandatory", "button"):
        (run / "replays" / "rules" / policy).mkdir(parents=True)
        (run / "replays" / "rules" / policy / "c-1.json").write_text(json.dumps(replay), encoding="utf-8")
    manifest = {"run_id": run.name, "title": "t", "profile": "smoke", "models": [{"model_id": "rules"}]}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "unfinished").mkdir()
    client = _client(runs_dir=tmp_path)
    assert [row["run_id"] for row in client.get("/v1/runs").json()["runs"]] == [run.name]
    case = f"/v1/runs/{run.name}/cases/c-1"
    assert client.get(case).status_code == 422
    assert client.get(case, params={"model": "rules"}).json()["case_id"] == "c-1"
    assert client.get(case, params={"model": "rules", "policy": "button"}).status_code == 200
    assert client.get(case, params={"model": "rules", "policy": "secret"}).status_code == 404
    assert client.get(case, params={"model": "other"}).status_code == 404
    assert client.get("/v1/runs/unfinished/cases/c-1", params={"model": "rules"}).status_code == 409
    missing = client.get(f"/v1/runs/{run.name}/cases/c-2", params={"model": "rules"})
    assert (missing.status_code, missing.json()["code"]) == (404, "not_found")

    rows = [{"case_id": name, "model_id": "rules", "policy": "mandatory", "success": False} for name in ("c-1", "c-2")]
    (run / "cases.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    listed = {
        wanted: [row["case_id"] for row in client.get(f"/v1/runs/{run.name}/cases", params=query).json()["cases"]]
        for wanted, query in (("all", {}), ("stored", {"transcript": True}), ("not stored", {"transcript": False}))
    }
    assert listed == {"all": ["c-1", "c-2"], "stored": ["c-1"], "not stored": ["c-2"]}


def test_dataset_facts_are_served_without_other_fields(tmp_path: Path) -> None:
    facts = {"profile": "smoke", "seed": 1, "fingerprint": "f", "generator_version": "2", "sizes": {"train": 3}}
    facts |= {"turns": 5, "groups": 2, "overlap": {"groups_in_two_splits": []}}
    (tmp_path / "cards").mkdir()
    (tmp_path / "cards" / "smoke-1.json").write_text(json.dumps({**facts, "outcomes": {"book": 3}}), encoding="utf-8")
    (tmp_path / "cards" / "broken.json").write_text("{", encoding="utf-8")
    client = _client(runs_dir=tmp_path / "runs")
    assert client.get("/v1/datasets").json() == {"datasets": [facts]}


def test_localhost_and_loopback_address_are_the_same_origin() -> None:
    client = _client(web_origin="http://127.0.0.1:3200")
    body = {"scenario": "last-two-seats", "model": "rules"}
    for origin, status in (("http://localhost:3200", 201), ("http://127.0.0.1:3200", 201), ("http://evil.test", 403)):
        assert client.post("/v1/sessions", json=body, headers={"Origin": origin}).status_code == status
