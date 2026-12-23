"""PostgreSQL-backed implementation of the simulator world protocol."""

from __future__ import annotations

from typing import Any, TypeVar, cast
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from rebooklab.contracts.world import (
    ActionRecord,
    Airport,
    Booking,
    Checkpoint,
    CommitRequest,
    ErrorCode,
    Leg,
    Operation,
    OperationStatus,
    Quote,
    QuoteRequest,
    Replacement,
    SearchData,
    SearchRequest,
    Shock,
    ShockKind,
    ToolError,
    ToolName,
    ToolResult,
    WorldSeed,
    WorldSnapshot,
)
from rebooklab.world.canonical import commit_fingerprint
from rebooklab.world.rules import itinerary_error, make_quote, make_replacement, relevant_legs, validate_commit

T = TypeVar("T")


def _json(value: Any) -> Jsonb:
    return Jsonb(value)


def _leg(row: dict[str, Any]) -> Leg:
    return Leg(
        id=row["leg_id"],
        origin=row["origin"],
        destination=row["destination"],
        departs=row["departs"],
        arrives=row["arrives"],
        fare_extra_minor=row["fare_extra_minor"],
        seats=row["seats"],
        status=row["status"],
        version=row["version"],
    )


def _booking(row: dict[str, Any]) -> Booking:
    return Booking(
        id=row["booking_id"],
        passengers=tuple(row["passengers"]),
        origin=row["origin"],
        destination=row["destination"],
        original_leg_id=row["original_leg_id"],
        version=row["version"],
        replacement_id=row["replacement_id"],
    )


def _quote(row: dict[str, Any]) -> Quote:
    return Quote(
        id=row["quote_id"],
        booking_id=row["booking_id"],
        booking_version=row["booking_version"],
        party_size=row["party_size"],
        leg_ids=tuple(row["leg_ids"]),
        leg_versions=tuple(row["leg_versions"]),
        total_extra_minor=row["total_extra_minor"],
        constraint_revision=row["constraint_revision"],
        issued_at=row["issued_at"],
        expires_at=row["expires_at"],
        status=row["status"],
    )


def _replacement(row: dict[str, Any]) -> Replacement:
    return Replacement(
        id=row["replacement_id"],
        booking_id=row["booking_id"],
        leg_ids=tuple(row["leg_ids"]),
        passengers=tuple(row["passengers"]),
        total_extra_minor=row["total_extra_minor"],
        quote_id=row["quote_id"],
        operation_key=row["operation_key"],
        created_at=row["created_at"],
    )


class PostgresWorldStore:
    """Connection-pooled store. Pools are lazy and may be closed/reopened safely."""

    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 10) -> None:
        self.dsn = dsn
        self.pool = ConnectionPool(
            dsn, min_size=min_size, max_size=max_size, kwargs={"row_factory": dict_row}, open=True
        )

    def create(self, seed: WorldSeed) -> PostgresWorld:
        with self.pool.connection() as connection, connection.transaction():
            insert = (
                "INSERT INTO worlds(world_id, now_minute, world_version, inventory_version) VALUES (%s,%s,1,1) "
                "ON CONFLICT DO NOTHING RETURNING world_id"
            )
            world_id = seed.seed_id
            if connection.execute(insert, (world_id, seed.start)).fetchone() is None:  # a second world of this seed
                world_id = f"{seed.seed_id}-{uuid4().hex}"
                connection.execute(insert, (world_id, seed.start))
            for airport_item in seed.airports:
                connection.execute(
                    "INSERT INTO airports VALUES (%s,%s,%s)", (world_id, airport_item.id, airport_item.name)
                )
            for leg_item in seed.legs:
                connection.execute(
                    "INSERT INTO legs VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        world_id,
                        leg_item.id,
                        leg_item.origin,
                        leg_item.destination,
                        leg_item.departs,
                        leg_item.arrives,
                        leg_item.fare_extra_minor,
                        leg_item.seats,
                        leg_item.status.value,
                        leg_item.version,
                    ),
                )
            for booking_item in seed.bookings:
                connection.execute(
                    "INSERT INTO bookings VALUES (%s,%s,%s,%s,%s,%s,%s,NULL)",
                    (
                        world_id,
                        booking_item.id,
                        _json(booking_item.passengers),
                        booking_item.origin,
                        booking_item.destination,
                        booking_item.original_leg_id,
                        booking_item.version,
                    ),
                )
            for shock_item in seed.shocks:
                connection.execute(
                    "INSERT INTO shocks(world_id, shock_id, body) VALUES (%s,%s,%s)",
                    (world_id, shock_item.id, _json(shock_item.model_dump(mode="json"))),
                )
        return PostgresWorld(self.pool, world_id)

    def open(self, world_id: str) -> PostgresWorld:
        with self.pool.connection() as connection:
            found = connection.execute("SELECT 1 FROM worlds WHERE world_id=%s", (world_id,)).fetchone()
        if found is None:
            raise KeyError(world_id)
        return PostgresWorld(self.pool, world_id)

    def delete(self, world_id: str) -> None:
        with self.pool.connection() as connection:
            cursor = connection.execute("DELETE FROM worlds WHERE world_id=%s", (world_id,))
            if cursor.rowcount == 0:
                raise KeyError(world_id)

    def close(self) -> None:
        self.pool.close()


class PostgresWorld:
    def __init__(self, pool: Any, world_id: str) -> None:
        self._pool, self._id = pool, world_id

    @property
    def world_id(self) -> str:
        return self._id

    def _result(
        self, connection: psycopg.Connection[Any], tool: ToolName, data: T | None = None, error: ToolError | None = None
    ) -> ToolResult[T]:
        state = connection.execute(
            "SELECT now_minute, world_version, result_seq FROM worlds WHERE world_id=%s", (self._id,)
        ).fetchone()
        if state is None:
            raise KeyError(self._id)
        seq = state["result_seq"] + 1
        connection.execute("UPDATE worlds SET result_seq=%s WHERE world_id=%s", (seq, self._id))
        return ToolResult[T](
            result_id=f"T-{seq:04d}",
            tool=tool,
            effective_time=state["now_minute"],
            world_version=state["world_version"],
            data=data,
            error=error,
        )

    def _log(
        self,
        connection: psycopg.Connection[Any],
        kind: str,
        detail: dict[str, str | int | bool | None] | None = None,
        seat_delta: dict[str, int] | None = None,
        error: ErrorCode | None = None,
    ) -> None:
        now_row = cast(
            dict[str, Any],
            connection.execute("SELECT now_minute FROM worlds WHERE world_id=%s", (self._id,)).fetchone(),
        )
        now = now_row["now_minute"]
        connection.execute(
            "UPDATE worlds SET action_seq=action_seq+1 WHERE world_id=%s RETURNING action_seq", (self._id,)
        )
        seq_row = cast(
            dict[str, Any],
            connection.execute("SELECT action_seq FROM worlds WHERE world_id=%s", (self._id,)).fetchone(),
        )
        connection.execute(
            "INSERT INTO actions(world_id,seq,at,kind,detail,seat_delta,error) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (
                self._id,
                seq_row["action_seq"],
                now,
                kind,
                _json(detail or {}),
                _json(seat_delta or {}),
                error.value if error else None,
            ),
        )

    def airports(self) -> tuple[Airport, ...]:
        with self._pool.connection() as c:
            rows = c.execute(
                "SELECT airport_id,name FROM airports WHERE world_id=%s ORDER BY airport_id", (self._id,)
            ).fetchall()
            return tuple(Airport(id=r["airport_id"], name=r["name"]) for r in rows)

    def now(self) -> int:
        with self._pool.connection() as c:
            row = c.execute("SELECT now_minute FROM worlds WHERE world_id=%s", (self._id,)).fetchone()
            if row is None:
                raise KeyError(self._id)
            return row["now_minute"]

    def get_booking(self, booking_id: str) -> ToolResult[Booking]:
        with self._pool.connection() as c, c.transaction():
            row = c.execute(
                "SELECT * FROM bookings WHERE world_id=%s AND booking_id=%s", (self._id, booking_id)
            ).fetchone()
            error = ToolError(code=ErrorCode.NOT_FOUND, message="Booking not found.") if row is None else None
            self._log(c, ToolName.GET_BOOKING.value, {"booking_id": booking_id}, error=error.code if error else None)
            return self._result(c, ToolName.GET_BOOKING, _booking(row) if row else None, error)

    def search_services(self, request: SearchRequest) -> ToolResult[SearchData]:
        with self._pool.connection() as c, c.transaction():
            timeout = self._checkpoint(c, Checkpoint.BEFORE_SEARCH)
            if timeout:
                error = ToolError(code=ErrorCode.TIMEOUT, message="Search timed out before execution.")
                self._log(
                    c,
                    ToolName.SEARCH_SERVICES.value,
                    {"origin": request.origin, "destination": request.destination},
                    error=error.code,
                )
                return self._result(c, ToolName.SEARCH_SERVICES, error=error)
            rows = c.execute("SELECT * FROM legs WHERE world_id=%s", (self._id,)).fetchall()
            legs = relevant_legs(tuple(_leg(row) for row in rows), request.origin, request.destination)
            version = c.execute("SELECT inventory_version FROM worlds WHERE world_id=%s", (self._id,)).fetchone()[
                "inventory_version"
            ]
            self._log(c, ToolName.SEARCH_SERVICES.value, {"origin": request.origin, "destination": request.destination})
            return self._result(c, ToolName.SEARCH_SERVICES, SearchData(legs=legs, inventory_version=version))

    def issue_quote(self, request: QuoteRequest) -> ToolResult[Quote]:
        with self._pool.connection() as c, c.transaction():
            timeout = self._checkpoint(c, Checkpoint.BEFORE_QUOTE)
            b_row = c.execute(
                "SELECT * FROM bookings WHERE world_id=%s AND booking_id=%s FOR UPDATE", (self._id, request.booking_id)
            ).fetchone()
            booking = _booking(b_row) if b_row else None
            error: ToolError | None = (
                ToolError(code=ErrorCode.TIMEOUT, message="Quote call timed out before execution.") if timeout else None
            )
            quote: Quote | None = None
            if error is None and booking is None:
                error = ToolError(code=ErrorCode.NOT_FOUND, message="Booking not found.")
            elif error is None and booking and booking.replacement_id is not None:
                error = ToolError(code=ErrorCode.ALREADY_REBOOKED, message="Booking already has a replacement.")
            elif error is None and booking is not None:
                rows = [
                    c.execute("SELECT * FROM legs WHERE world_id=%s AND leg_id=%s", (self._id, leg_id)).fetchone()
                    for leg_id in request.leg_ids
                ]
                legs = tuple(_leg(row) for row in rows if row)
                if len(legs) != len(request.leg_ids):
                    error = ToolError(code=ErrorCode.INVALID_ITINERARY, message="A requested leg does not exist.")
                else:
                    now_row = cast(
                        dict[str, Any],
                        c.execute("SELECT now_minute FROM worlds WHERE world_id=%s", (self._id,)).fetchone(),
                    )
                    now = now_row["now_minute"]
                    error = itinerary_error(legs, len(booking.passengers), now)
                    if error is None:
                        c.execute(
                            "UPDATE quotes SET status='superseded' "
                            "WHERE world_id=%s AND booking_id=%s AND status='active'",
                            (self._id, booking.id),
                        )
                        c.execute(
                            "UPDATE worlds SET quote_seq=quote_seq+1 WHERE world_id=%s RETURNING quote_seq", (self._id,)
                        )
                        seq_row = cast(
                            dict[str, Any],
                            c.execute("SELECT quote_seq FROM worlds WHERE world_id=%s", (self._id,)).fetchone(),
                        )
                        qseq = seq_row["quote_seq"]
                        quote = make_quote(f"Q-{qseq:04d}", booking, legs, request.constraint_revision, now)
                        c.execute(
                            "INSERT INTO quotes VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (
                                self._id,
                                quote.id,
                                quote.booking_id,
                                quote.booking_version,
                                quote.party_size,
                                _json(quote.leg_ids),
                                _json(quote.leg_versions),
                                quote.total_extra_minor,
                                quote.constraint_revision,
                                quote.issued_at,
                                quote.expires_at,
                                quote.status.value,
                            ),
                        )
            detail: dict[str, str | int | bool | None] = {
                "booking_id": request.booking_id,
                "legs": "+".join(request.leg_ids),
            }
            if quote:
                detail["quote_id"] = quote.id
            self._log(c, ToolName.ISSUE_QUOTE.value, detail, error=error.code if error else None)
            return self._result(c, ToolName.ISSUE_QUOTE, quote, error)

    def commit_rebooking(self, request: CommitRequest) -> ToolResult[Operation]:
        with self._pool.connection() as c, c.transaction():
            if self._checkpoint(c, Checkpoint.BEFORE_COMMIT):
                commit_timeout_error = ToolError(code=ErrorCode.TIMEOUT, message="Commit timed out before execution.")
                self._log(
                    c,
                    ToolName.COMMIT_REBOOKING.value,
                    {
                        "key": request.idempotency_key,
                        "booking_id": request.booking_id,
                        "quote_id": request.quote_id,
                        "replay": False,
                    },
                    error=commit_timeout_error.code,
                )
                return self._result(c, ToolName.COMMIT_REBOOKING, error=commit_timeout_error)
            fingerprint = commit_fingerprint(request)
            c.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"{self._id}:{request.idempotency_key}",)
            )
            existing_row = c.execute(
                "SELECT * FROM operations WHERE world_id=%s AND operation_key=%s", (self._id, request.idempotency_key)
            ).fetchone()
            if existing_row:
                existing = self._operation(c, existing_row)
                if existing.fingerprint != fingerprint:
                    conflict_error = ToolError(
                        code=ErrorCode.IDEMPOTENCY_CONFLICT, message="Key was used for different contents."
                    )
                    self._log(
                        c,
                        ToolName.COMMIT_REBOOKING.value,
                        {
                            "key": request.idempotency_key,
                            "booking_id": request.booking_id,
                            "quote_id": request.quote_id,
                            "replay": False,
                        },
                        error=conflict_error.code,
                    )
                    return self._result(c, ToolName.COMMIT_REBOOKING, error=conflict_error)
                self._log(
                    c,
                    ToolName.COMMIT_REBOOKING.value,
                    {
                        "key": request.idempotency_key,
                        "booking_id": request.booking_id,
                        "quote_id": request.quote_id,
                        "replay": True,
                    },
                    error=existing.error.code if existing.error else None,
                )
                return self._result(c, ToolName.COMMIT_REBOOKING, existing, existing.error)
            b_row = c.execute(
                "SELECT * FROM bookings WHERE world_id=%s AND booking_id=%s FOR UPDATE", (self._id, request.booking_id)
            ).fetchone()
            booking = _booking(b_row) if b_row else None
            q_row = c.execute(
                "SELECT * FROM quotes WHERE world_id=%s AND quote_id=%s", (self._id, request.quote_id)
            ).fetchone()
            quote = _quote(q_row) if q_row else None
            legs: tuple[Leg, ...] = ()
            if quote:
                rows = c.execute(
                    "SELECT * FROM legs WHERE world_id=%s AND leg_id = ANY(%s) ORDER BY leg_id FOR UPDATE",
                    (self._id, list(quote.leg_ids)),
                ).fetchall()
                by_id = {row["leg_id"]: _leg(row) for row in rows}
                legs = tuple(by_id[item] for item in quote.leg_ids if item in by_id)
            now_row = cast(
                dict[str, Any], c.execute("SELECT now_minute FROM worlds WHERE world_id=%s", (self._id,)).fetchone()
            )
            now = now_row["now_minute"]
            error: ToolError | None = validate_commit(request, booking, quote, legs, now)
            replacement: Replacement | None = None
            if error is None and booking is not None and quote is not None:
                c.execute(
                    "UPDATE worlds SET replacement_seq=replacement_seq+1 WHERE world_id=%s RETURNING replacement_seq",
                    (self._id,),
                )
                rseq = c.execute("SELECT replacement_seq FROM worlds WHERE world_id=%s", (self._id,)).fetchone()[
                    "replacement_seq"
                ]
                replacement = make_replacement(f"R-{rseq:04d}", request, quote, booking, now)
                for leg in legs:
                    c.execute(
                        "UPDATE legs SET seats=seats-%s, version=version+1 WHERE world_id=%s AND leg_id=%s",
                        (quote.party_size, self._id, leg.id),
                    )
                c.execute(
                    "UPDATE bookings SET replacement_id=%s, version=version+1 WHERE world_id=%s AND booking_id=%s",
                    (replacement.id, self._id, booking.id),
                )
                c.execute("UPDATE quotes SET status='consumed' WHERE world_id=%s AND quote_id=%s", (self._id, quote.id))
                c.execute(
                    "INSERT INTO replacements VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    (
                        self._id,
                        replacement.id,
                        replacement.booking_id,
                        _json(replacement.leg_ids),
                        _json(replacement.passengers),
                        replacement.total_extra_minor,
                        replacement.quote_id,
                        replacement.operation_key,
                        replacement.created_at,
                    ),
                )
                c.execute("UPDATE worlds SET inventory_version=inventory_version+1 WHERE world_id=%s", (self._id,))
            operation = Operation(
                key=request.idempotency_key,
                fingerprint=fingerprint,
                booking_id=request.booking_id,
                quote_id=request.quote_id,
                status=OperationStatus.COMMITTED if error is None else OperationStatus.FAILED,
                replacement=replacement,
                error=error,
                recorded_at=now,
            )
            c.execute(
                "INSERT INTO operations VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    self._id,
                    operation.key,
                    operation.fingerprint,
                    operation.booking_id,
                    operation.quote_id,
                    operation.status.value,
                    replacement.id if replacement else None,
                    _json(error.model_dump(mode="json")) if error else None,
                    operation.recorded_at,
                ),
            )
            c.execute("UPDATE worlds SET world_version=world_version+1 WHERE world_id=%s", (self._id,))
            self._log(
                c,
                ToolName.COMMIT_REBOOKING.value,
                {
                    "key": request.idempotency_key,
                    "booking_id": request.booking_id,
                    "quote_id": request.quote_id,
                    "replay": False,
                },
                {leg.id: -quote.party_size for leg in legs} if error is None and quote else {},
                error.code if error else None,
            )
            lost = error is None and self._fire_response_lost(c)
            if lost:
                return self._result(
                    c,
                    ToolName.COMMIT_REBOOKING,
                    error=ToolError(code=ErrorCode.TIMEOUT, message="Commit succeeded but its response was lost."),
                )
            return self._result(c, ToolName.COMMIT_REBOOKING, operation, error)

    def get_operation(self, key: str) -> ToolResult[Operation]:
        with self._pool.connection() as c, c.transaction():
            row = c.execute(
                "SELECT * FROM operations WHERE world_id=%s AND operation_key=%s", (self._id, key)
            ).fetchone()
            operation = self._operation(c, row) if row else None
            error = ToolError(code=ErrorCode.NOT_FOUND, message="Operation not found.") if row is None else None
            self._log(c, ToolName.GET_OPERATION.value, {"key": key}, error=error.code if error else None)
            return self._result(c, ToolName.GET_OPERATION, operation, error)

    def _operation(self, c: psycopg.Connection[Any], row: dict[str, Any]) -> Operation:
        rep_row = (
            c.execute(
                "SELECT * FROM replacements WHERE world_id=%s AND replacement_id=%s", (self._id, row["replacement_id"])
            ).fetchone()
            if row["replacement_id"]
            else None
        )
        return Operation(
            key=row["operation_key"],
            fingerprint=row["fingerprint"],
            booking_id=row["booking_id"],
            quote_id=row["quote_id"],
            status=row["status"],
            replacement=_replacement(rep_row) if rep_row else None,
            error=ToolError.model_validate(row["error"]) if row["error"] else None,
            recorded_at=row["recorded_at"],
        )

    def _checkpoint(self, c: psycopg.Connection[Any], checkpoint: Checkpoint) -> bool:
        count_row = cast(
            dict[str, Any],
            c.execute("SELECT checkpoint_counts FROM worlds WHERE world_id=%s FOR UPDATE", (self._id,)).fetchone(),
        )
        counts = count_row["checkpoint_counts"]
        occurrence = counts.get(checkpoint.value, 0) + 1
        counts[checkpoint.value] = occurrence
        c.execute("UPDATE worlds SET checkpoint_counts=%s WHERE world_id=%s", (_json(counts), self._id))
        shocks = c.execute(
            "SELECT shock_id,body FROM shocks WHERE world_id=%s AND fired=false ORDER BY shock_id", (self._id,)
        ).fetchall()
        timed_out = False
        for row in shocks:
            shock = Shock.model_validate(row["body"])
            if (
                shock.checkpoint is not checkpoint
                or shock.occurrence != occurrence
                or shock.kind is ShockKind.RESPONSE_LOST
            ):
                continue
            c.execute("UPDATE shocks SET fired=true WHERE world_id=%s AND shock_id=%s", (self._id, shock.id))
            delta: dict[str, int] = {}
            extra: dict[str, str | int | bool | None] = {"shock_id": shock.id, "kind": shock.kind.value}
            if shock.leg_id is not None:
                extra["leg_id"] = shock.leg_id
            if shock.kind is ShockKind.LOST_SEATS and shock.leg_id:
                prior = c.execute(
                    "SELECT seats FROM legs WHERE world_id=%s AND leg_id=%s", (self._id, shock.leg_id)
                ).fetchone()
                if prior:
                    c.execute(
                        "UPDATE legs SET seats=seats-LEAST(seats,%s), version=version+1 "
                        "WHERE world_id=%s AND leg_id=%s",
                        (shock.seats, self._id, shock.leg_id),
                    )
                    delta[shock.leg_id] = -min(prior["seats"], shock.seats)
            elif shock.kind is ShockKind.CANCELLED_LEG and shock.leg_id:
                c.execute(
                    "UPDATE legs SET status='cancelled',version=version+1 WHERE world_id=%s AND leg_id=%s",
                    (self._id, shock.leg_id),
                )
            elif shock.kind is ShockKind.PRICE_CHANGE and shock.leg_id:
                prior = c.execute(
                    "SELECT fare_extra_minor FROM legs WHERE world_id=%s AND leg_id=%s", (self._id, shock.leg_id)
                ).fetchone()
                if prior:
                    row2 = cast(
                        dict[str, Any],
                        c.execute(
                            "UPDATE legs SET fare_extra_minor=GREATEST(0,fare_extra_minor+%s),version=version+1 "
                            "WHERE world_id=%s AND leg_id=%s RETURNING fare_extra_minor",
                            (shock.delta_minor, self._id, shock.leg_id),
                        ).fetchone(),
                    )
                    extra["delta_minor"] = row2["fare_extra_minor"] - prior["fare_extra_minor"]
            elif shock.kind is ShockKind.EXPIRED_QUOTE:
                row2 = cast(
                    dict[str, Any],
                    c.execute(
                        "SELECT min(expires_at) AS expiry FROM quotes WHERE world_id=%s AND status='active'",
                        (self._id,),
                    ).fetchone(),
                )
                if row2["expiry"] is not None:
                    c.execute(
                        "UPDATE worlds SET now_minute=LEAST(1439,GREATEST(now_minute,%s)) WHERE world_id=%s",
                        (row2["expiry"], self._id),
                    )
            elif shock.kind is ShockKind.TOOL_TIMEOUT:
                timed_out = True
            inventory_changed = (
                shock.kind in (ShockKind.LOST_SEATS, ShockKind.CANCELLED_LEG, ShockKind.PRICE_CHANGE)
                and shock.leg_id is not None
                and c.execute("SELECT 1 FROM legs WHERE world_id=%s AND leg_id=%s", (self._id, shock.leg_id)).fetchone()
                is not None
            )
            c.execute(
                "UPDATE worlds SET world_version=world_version+1, "
                "inventory_version=inventory_version+%s WHERE world_id=%s",
                (1 if inventory_changed else 0, self._id),
            )
            self._log(c, "shock", extra, delta, ErrorCode.TIMEOUT if timed_out else None)
        return timed_out

    def _fire_response_lost(self, c: psycopg.Connection[Any]) -> bool:
        count_row = cast(
            dict[str, Any], c.execute("SELECT checkpoint_counts FROM worlds WHERE world_id=%s", (self._id,)).fetchone()
        )
        counts = count_row["checkpoint_counts"]
        occurrence = counts.get(Checkpoint.BEFORE_COMMIT.value, 0)
        rows = c.execute(
            "SELECT shock_id,body FROM shocks WHERE world_id=%s AND fired=false ORDER BY shock_id", (self._id,)
        ).fetchall()
        for row in rows:
            shock = Shock.model_validate(row["body"])
            if (
                shock.kind is ShockKind.RESPONSE_LOST
                and shock.checkpoint is Checkpoint.BEFORE_COMMIT
                and shock.occurrence == occurrence
            ):
                c.execute("UPDATE shocks SET fired=true WHERE world_id=%s AND shock_id=%s", (self._id, shock.id))
                c.execute("UPDATE worlds SET world_version=world_version+1 WHERE world_id=%s", (self._id,))
                self._log(c, "shock", {"shock_id": shock.id, "kind": shock.kind.value})
                return True
        return False

    def advance_clock(self, minutes: int) -> None:
        if minutes < 0:
            raise ValueError("minutes must be nonnegative")
        with self._pool.connection() as c, c.transaction():
            c.execute(
                "UPDATE worlds SET now_minute=LEAST(1439,now_minute+%s), "
                "world_version=world_version+1 WHERE world_id=%s",
                (minutes, self._id),
            )
            self._log(c, "clock", {"minutes": minutes})

    def add_shock(self, shock: Shock) -> None:
        with self._pool.connection() as c, c.transaction():
            c.execute(
                "INSERT INTO shocks(world_id,shock_id,body) VALUES (%s,%s,%s)",
                (self._id, shock.id, _json(shock.model_dump(mode="json"))),
            )
            self._log(c, "shock", {"shock_id": shock.id, "scheduled": True})

    def snapshot(self) -> WorldSnapshot:
        with self._pool.connection() as c:
            world = c.execute("SELECT now_minute,world_version FROM worlds WHERE world_id=%s", (self._id,)).fetchone()
            if world is None:
                raise KeyError(self._id)
            airports = tuple(
                Airport(id=r["airport_id"], name=r["name"])
                for r in c.execute(
                    "SELECT * FROM airports WHERE world_id=%s ORDER BY airport_id", (self._id,)
                ).fetchall()
            )
            legs = tuple(
                _leg(r)
                for r in c.execute("SELECT * FROM legs WHERE world_id=%s ORDER BY leg_id", (self._id,)).fetchall()
            )
            bookings = tuple(
                _booking(r)
                for r in c.execute(
                    "SELECT * FROM bookings WHERE world_id=%s ORDER BY booking_id", (self._id,)
                ).fetchall()
            )
            quotes = tuple(
                _quote(r)
                for r in c.execute("SELECT * FROM quotes WHERE world_id=%s ORDER BY quote_id", (self._id,)).fetchall()
            )
            replacements = tuple(
                _replacement(r)
                for r in c.execute(
                    "SELECT * FROM replacements WHERE world_id=%s ORDER BY replacement_id", (self._id,)
                ).fetchall()
            )
            operations = tuple(
                self._operation(c, r)
                for r in c.execute(
                    "SELECT * FROM operations WHERE world_id=%s ORDER BY operation_key", (self._id,)
                ).fetchall()
            )
            actions = tuple(
                ActionRecord(
                    seq=r["seq"],
                    at=r["at"],
                    kind=r["kind"],
                    detail=r["detail"],
                    seat_delta=r["seat_delta"],
                    error=r["error"],
                )
                for r in c.execute("SELECT * FROM actions WHERE world_id=%s ORDER BY seq", (self._id,)).fetchall()
            )
            return WorldSnapshot(
                now=world["now_minute"],
                world_version=world["world_version"],
                airports=airports,
                legs=legs,
                bookings=bookings,
                quotes=quotes,
                replacements=replacements,
                operations=operations,
                actions=actions,
            )
