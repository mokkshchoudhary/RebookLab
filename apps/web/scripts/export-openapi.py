"""Write openapi.json: the schema of the service plus the shapes of stored runs, which it returns as plain JSON."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic.json_schema import models_json_schema

from rebooklab.contracts.experiment import CaseReplay, CaseResult, RunManifest, RunMetrics
from rebooklab.serving.app import create_app

schema = create_app().openapi()
_, stored = models_json_schema(
    [(model, "serialization") for model in (RunManifest, RunMetrics, CaseResult, CaseReplay)],
    ref_template="#/components/schemas/{model}",
)
for name, definition in stored["$defs"].items():
    schema["components"]["schemas"].setdefault(name, definition)
destination = Path(__file__).resolve().parents[1] / "openapi.json"
destination.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
print(destination)
