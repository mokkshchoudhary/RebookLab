"""HTTP client implementing the same World and WorldStore protocols as the local store."""

from __future__ import annotations

from typing import Any, TypeVar, cast

import httpx
from pydantic import BaseModel

from rebooklab.contracts.world import (
    Airport,
    Booking,
    CommitRequest,
    ErrorCode,
    Operation,
    Quote,
    QuoteRequest,
    SearchData,
    SearchRequest,
    Shock,
    ToolError,
    ToolName,
    ToolResult,
    WorldSeed,
    WorldSnapshot,
)

T = TypeVar("T")


class HttpWorldStore:
    def __init__(self, base_url: str, timeout: float = 5.0, transport: httpx.BaseTransport | None = None) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport)

    def create(self, seed: WorldSeed) -> HttpWorld:
        response = self._client.post("/worlds", json=seed.model_dump(mode="json"))
        response.raise_for_status()
        return HttpWorld(self._client, response.json()["world_id"])

    def open(self, world_id: str) -> HttpWorld:
        response = self._client.get(f"/worlds/{world_id}")
        if response.status_code == 404:
            raise KeyError(world_id)
        response.raise_for_status()
        return HttpWorld(self._client, world_id)

    def delete(self, world_id: str) -> None:
        response = self._client.delete(f"/worlds/{world_id}")
        if response.status_code == 404:
            raise KeyError(world_id)
        response.raise_for_status()

    def close(self) -> None:
        self._client.close()


class HttpWorld:
    def __init__(self, client: httpx.Client, world_id: str) -> None:
        self._client, self._id = client, world_id

    @property
    def world_id(self) -> str:
        return self._id

    def _get(self, path: str) -> httpx.Response:
        response = self._client.get(f"/worlds/{self._id}/{path}")
        if response.status_code == 404:
            raise KeyError(self._id)
        response.raise_for_status()
        return response

    def _tool(self, path: str, tool: ToolName, data_type: type[BaseModel], body: dict[str, Any]) -> ToolResult[T]:
        try:
            response = self._client.post(f"/worlds/{self._id}/tools/{path}", json=body)
            if response.status_code == 404:
                raise KeyError(self._id)
            response.raise_for_status()
            parsed: ToolResult[Any] = ToolResult.model_validate(response.json())
            data = cast(T, data_type.model_validate(parsed.data)) if parsed.data is not None else None
            return ToolResult[T](
                result_id=parsed.result_id,
                tool=parsed.tool,
                effective_time=parsed.effective_time,
                world_version=parsed.world_version,
                data=data,
                error=parsed.error,
            )
        except httpx.TimeoutException:
            return ToolResult[T](
                result_id="T-0000",
                tool=tool,
                effective_time=0,
                world_version=0,
                error=ToolError(code=ErrorCode.TIMEOUT, message="HTTP tool request timed out."),
            )

    def airports(self) -> tuple[Airport, ...]:
        return tuple(Airport.model_validate(row) for row in self._get("airports").json())

    def now(self) -> int:
        return int(self._get("now").json()["now"])

    def get_booking(self, booking_id: str) -> ToolResult[Booking]:
        return self._tool("get_booking", ToolName.GET_BOOKING, Booking, {"booking_id": booking_id})

    def search_services(self, request: SearchRequest) -> ToolResult[SearchData]:
        return self._tool("search_services", ToolName.SEARCH_SERVICES, SearchData, request.model_dump(mode="json"))

    def issue_quote(self, request: QuoteRequest) -> ToolResult[Quote]:
        return self._tool("issue_quote", ToolName.ISSUE_QUOTE, Quote, request.model_dump(mode="json"))

    def commit_rebooking(self, request: CommitRequest) -> ToolResult[Operation]:
        return self._tool("commit_rebooking", ToolName.COMMIT_REBOOKING, Operation, request.model_dump(mode="json"))

    def get_operation(self, key: str) -> ToolResult[Operation]:
        return self._tool("get_operation", ToolName.GET_OPERATION, Operation, {"key": key})

    def advance_clock(self, minutes: int) -> None:
        response = self._client.post(f"/control/{self._id}/clock", json={"minutes": minutes})
        if response.status_code == 404:
            raise KeyError(self._id)
        response.raise_for_status()

    def add_shock(self, shock: Shock) -> None:
        response = self._client.post(f"/control/{self._id}/shocks", json=shock.model_dump(mode="json"))
        if response.status_code == 404:
            raise KeyError(self._id)
        response.raise_for_status()

    def snapshot(self) -> WorldSnapshot:
        response = self._client.get(f"/control/{self._id}/snapshot")
        if response.status_code == 404:
            raise KeyError(self._id)
        response.raise_for_status()
        return WorldSnapshot.model_validate(response.json())
