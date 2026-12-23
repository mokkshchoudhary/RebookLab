from __future__ import annotations

import json
import re
from contextlib import suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import Response

from rebooklab.serving.errors import ApiFault
from rebooklab.serving.settings import Settings

_ID = re.compile(r"^[A-Za-z0-9._-]{1,96}$")
_CASE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def register_run_routes(app: FastAPI, settings: Settings) -> None:
    def run_dir(run_id: str) -> Path:
        if not _ID.fullmatch(run_id):
            raise ApiFault("not_found", "Run not found.", 404)
        root = settings.runs_dir.resolve()
        path = (root / run_id).resolve()
        if root not in path.parents or not path.is_dir():
            raise ApiFault("not_found", "Run not found.", 404)
        return path

    def read_json(path: Path, required: tuple[str, ...]) -> dict[str, Any]:
        try:
            root = settings.runs_dir.resolve()
            resolved = path.resolve()
            if root not in resolved.parents:
                raise ValueError("path outside run root")
            value = json.loads(resolved.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or any(key not in value for key in required):
                raise ValueError("missing required keys")
            return value
        except (OSError, ValueError) as exc:
            raise ApiFault("run_invalid", "Run data is unavailable or invalid.", 503) from exc

    def complete(folder: Path, label: str) -> dict[str, Any]:
        # A run directory gets its name only when it is complete, so a missing manifest means unfinished.
        if not (folder / "manifest.json").is_file():
            raise ApiFault("run_unfinished", f"{label} are available only for finished runs.", 409)
        return read_json(folder / "manifest.json", ("run_id", "title", "profile"))

    @app.get("/v1/datasets")
    def datasets() -> dict[str, list[dict[str, Any]]]:
        shown = ("profile", "seed", "fingerprint", "generator_version", "sizes", "turns", "groups", "overlap")
        found = []
        for path in sorted((settings.runs_dir.parent / "cards").glob("*.json")):
            with suppress(OSError, ValueError, KeyError, TypeError):
                body = json.loads(path.read_text(encoding="utf-8"))
                found.append({key: body[key] for key in shown})
        return {"datasets": found}

    @app.get("/v1/runs")
    def runs() -> dict[str, list[dict[str, Any]]]:
        if not settings.runs_dir.is_dir():
            return {"runs": []}
        output = []
        for path in sorted(settings.runs_dir.iterdir()):
            if path.is_dir() and _ID.fullmatch(path.name) and (path / "manifest.json").is_file():
                try:
                    output.append(read_json(path / "manifest.json", ("run_id", "title", "profile")))
                except ApiFault:
                    continue
        return {"runs": output}

    @app.get("/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        folder = run_dir(run_id)
        manifest = complete(folder, "Run")
        return {"manifest": manifest, "metrics": read_json(folder / "metrics.json", ("run_id", "metrics"))}

    @app.get("/v1/runs/{run_id}/cases")
    def list_cases(
        run_id: str,
        model: str | None = None,
        policy: str | None = None,
        split: str | None = None,
        tag: str | None = None,
        stage: str | None = None,
        success: bool | None = None,
        transcript: bool | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        folder = run_dir(run_id)
        complete(folder, "Cases")
        rows: list[dict[str, Any]] = []
        stored = {(p.parts[-3], p.parts[-2], p.stem) for p in (folder / "replays").glob("*/*/*.json")}
        path = folder / "cases.jsonl"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                if model and row.get("model_id") != model:
                    continue
                if policy and row.get("policy") != policy:
                    continue
                if split and row.get("split") != split:
                    continue
                if tag and tag not in row.get("tags", []):
                    continue
                if success is not None and row.get("success") is not success:
                    continue
                if stage and row.get("first_failure") != stage:
                    continue
                row["transcript"] = (row.get("model_id"), row.get("policy"), row.get("case_id")) in stored
                if transcript is not None and row["transcript"] is not transcript:
                    continue
                rows.append(row)
        safe_offset, safe_limit = max(0, offset), min(max(1, limit), 200)
        return {"cases": rows[safe_offset : safe_offset + safe_limit], "total": len(rows), "offset": safe_offset}

    @app.get("/v1/runs/{run_id}/cases/{case_id}")
    def get_case(run_id: str, case_id: str, model: str | None = None, policy: str = "mandatory") -> dict[str, Any]:
        if not _CASE_ID.fullmatch(case_id):
            raise ApiFault("not_found", "Case not found.", 404)
        folder = run_dir(run_id)
        manifest = complete(folder, "Replays")
        available = [str(row.get("model_id")) for row in manifest.get("models", []) if isinstance(row, dict)]
        if model is None:
            raise ApiFault("model_required", f"Specify model; available models: {', '.join(available)}", 422)
        if not _ID.fullmatch(model) or policy not in {"mandatory", "uncertainty", "button"}:
            raise ApiFault("not_found", "Case replay not found.", 404)
        if model not in available:
            raise ApiFault("model_not_found", f"Model not in run; available models: {', '.join(available)}", 404)
        root = (folder / "replays").resolve()
        path = (root / model / policy / f"{case_id}.json").resolve()
        if root not in path.parents or not path.is_file():
            raise ApiFault("not_found", "This case has no stored transcript.", 404)
        return read_json(path, ("run_id", "case_id", "result", "turns", "initial", "final"))

    @app.get("/v1/runs/{run_id}/report")
    def run_report(run_id: str) -> Response:
        folder = run_dir(run_id)
        complete(folder, "Report")
        path = (folder / "report.html").resolve()
        if settings.runs_dir.resolve() not in path.parents:
            raise ApiFault("not_found", "Run report not found.", 404)
        try:
            response = Response(path.read_text(encoding="utf-8"), media_type="text/html")
        except OSError as exc:
            raise ApiFault("run_invalid", "Run report is unavailable.", 503) from exc
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src 'none'; "
            "connect-src 'none'; script-src 'none'; frame-ancestors 'none'"
        )
        return response
