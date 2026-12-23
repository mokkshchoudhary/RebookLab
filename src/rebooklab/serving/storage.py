from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Protocol

from rebooklab.dialogue.session import AgentSession


@dataclass
class StoredSession:
    session_id: str
    identity_hash: str
    scenario: str
    model_id: str
    world_id: str
    booking_id: str
    seed: int
    agent: AgentSession
    created_at: float
    expires_at: float
    turns: list[dict[str, object]] = field(default_factory=list)
    events: list[dict[str, object]] = field(default_factory=list)
    replay: dict[str, dict[str, object]] = field(default_factory=dict)
    claim_until: float = 0.0


class SessionStore(Protocol):
    def create(self, value: StoredSession) -> None: ...
    def get(self, session_id: str) -> StoredSession | None: ...
    def save(self, value: StoredSession) -> None: ...
    def delete(self, session_id: str) -> None: ...
    def expired(self, now: float) -> list[StoredSession]: ...
    def surplus(self, identity_hash: str, keep: int) -> list[StoredSession]:
        """All but the newest `keep` sessions of one visitor."""
        ...

    def try_claim(self, session_id: str) -> bool: ...
    def release(self, value: StoredSession) -> None: ...


class MemorySessionStore:
    def __init__(self) -> None:
        self._values: dict[str, StoredSession] = {}
        self._guard = threading.RLock()

    def create(self, value: StoredSession) -> None:
        with self._guard:
            self._values[value.session_id] = value

    def get(self, session_id: str) -> StoredSession | None:
        with self._guard:
            return self._values.get(session_id)

    def save(self, value: StoredSession) -> None:
        self.create(value)

    def delete(self, session_id: str) -> None:
        with self._guard:
            self._values.pop(session_id, None)

    def expired(self, now: float) -> list[StoredSession]:
        with self._guard:
            return [item for item in self._values.values() if item.expires_at <= now]

    def surplus(self, identity_hash: str, keep: int) -> list[StoredSession]:
        with self._guard:
            newest_first = [item for item in reversed(self._values.values()) if item.identity_hash == identity_hash]
            return sorted(newest_first, key=lambda item: -item.created_at)[keep:]

    def try_claim(self, session_id: str) -> bool:
        import time

        with self._guard:
            current = self._values.get(session_id)
            if current is None or current.claim_until > time.time():
                return False
            current.claim_until = time.time() + 60
            return True

    def release(self, value: StoredSession) -> None:
        with self._guard:
            current = self._values.get(value.session_id)
            if current is not None:
                current.claim_until = 0


class PostgresSessionStore:
    def __init__(self, dsn: str) -> None:
        import psycopg

        self._psycopg = psycopg
        self.dsn = dsn

    @staticmethod
    def _dump(value: StoredSession) -> str:
        return json.dumps(
            {
                "agent": value.agent.model_dump(mode="json"),
                "turns": value.turns,
                "events": value.events,
                "replay": value.replay,
            }
        )

    @staticmethod
    def _load(row: tuple[object, ...]) -> StoredSession:
        session_id, owner, scenario, model_id, world_id, booking_id, seed, payload, created, expires = row
        data = payload if isinstance(payload, dict) else json.loads(str(payload))
        value = StoredSession(
            str(session_id),
            str(owner),
            str(scenario),
            str(model_id),
            str(world_id),
            str(booking_id),
            int(str(seed)),
            AgentSession.model_validate(data["agent"]),
            float(str(created)),
            float(str(expires)),
        )
        value.turns = data.get("turns", [])
        value.events = data.get("events", [])
        value.replay = data.get("replay", {})
        return value

    def create(self, value: StoredSession) -> None:
        query = """INSERT INTO serving_sessions
            (session_id,identity_hash,scenario,model_id,world_id,booking_id,seed,payload,status,created_at,expires_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'active',to_timestamp(%s),to_timestamp(%s))"""
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute(
                query,
                (
                    value.session_id,
                    value.identity_hash,
                    value.scenario,
                    value.model_id,
                    value.world_id,
                    value.booking_id,
                    value.seed,
                    self._dump(value),
                    value.created_at,
                    value.expires_at,
                ),
            )

    def get(self, session_id: str) -> StoredSession | None:
        query = """SELECT session_id,identity_hash,scenario,model_id,world_id,booking_id,seed,payload,
            extract(epoch from created_at),extract(epoch from expires_at)
            FROM serving_sessions WHERE session_id=%s"""
        with self._psycopg.connect(self.dsn) as conn:
            row = conn.execute(query, (session_id,)).fetchone()
        return self._load(row) if row else None

    def save(self, value: StoredSession) -> None:
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute(
                "UPDATE serving_sessions SET payload=%s, expires_at=to_timestamp(%s) WHERE session_id=%s",
                (self._dump(value), value.expires_at, value.session_id),
            )

    def delete(self, session_id: str) -> None:
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute("DELETE FROM serving_sessions WHERE session_id=%s", (session_id,))

    def expired(self, now: float) -> list[StoredSession]:
        query = """SELECT session_id,identity_hash,scenario,model_id,world_id,booking_id,seed,payload,
            extract(epoch from created_at),extract(epoch from expires_at)
            FROM serving_sessions WHERE expires_at<=to_timestamp(%s)"""
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute(query, (now,)).fetchall()
        return [self._load(row) for row in rows]

    def surplus(self, identity_hash: str, keep: int) -> list[StoredSession]:
        query = """SELECT session_id,identity_hash,scenario,model_id,world_id,booking_id,seed,payload,
            extract(epoch from created_at),extract(epoch from expires_at)
            FROM serving_sessions WHERE identity_hash=%s ORDER BY created_at DESC OFFSET %s"""
        with self._psycopg.connect(self.dsn) as conn:
            rows = conn.execute(query, (identity_hash, keep)).fetchall()
        return [self._load(row) for row in rows]

    def try_claim(self, session_id: str) -> bool:
        with self._psycopg.connect(self.dsn) as conn:
            row = conn.execute(
                "UPDATE serving_sessions SET turn_active=true, claimed_at=clock_timestamp() "
                "WHERE session_id=%s AND (turn_active=false OR claimed_at < clock_timestamp() - interval '60 seconds') "
                "RETURNING session_id",
                (session_id,),
            ).fetchone()
        return row is not None

    def release(self, value: StoredSession) -> None:
        with self._psycopg.connect(self.dsn) as conn:
            conn.execute(
                "UPDATE serving_sessions SET turn_active=false, claimed_at=NULL WHERE session_id=%s",
                (value.session_id,),
            )
