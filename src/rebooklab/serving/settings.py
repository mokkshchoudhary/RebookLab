from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    web_origin: str = "http://127.0.0.1:3200"
    host: str = "127.0.0.1"
    port: int = 8200
    session_ttl_seconds: int = 3600
    max_sessions_per_identity: int = 12
    rate_limit_per_minute: int = 120
    max_predictions: int = 4
    world_backend: str = "memory"
    database_url: str | None = None
    simulator_url: str | None = None
    model_dir: Path = Path("artifacts/models")
    runs_dir: Path = Path("artifacts/runs")
    promoted_file: Path = Path("artifacts/promoted.json")
    fixtures_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[3] / "fixtures")

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            web_origin=os.getenv("REBOOKLAB_WEB_ORIGIN", "http://127.0.0.1:3200"),
            host=os.getenv("REBOOKLAB_HOST", "127.0.0.1"),
            port=int(os.getenv("REBOOKLAB_PORT", "8200")),
            session_ttl_seconds=int(os.getenv("REBOOKLAB_SESSION_TTL_SECONDS", "3600")),
            max_sessions_per_identity=int(os.getenv("REBOOKLAB_MAX_SESSIONS", "12")),
            rate_limit_per_minute=int(os.getenv("REBOOKLAB_RATE_LIMIT", "120")),
            max_predictions=int(os.getenv("REBOOKLAB_MAX_PREDICTIONS", "4")),
            world_backend=os.getenv("REBOOKLAB_WORLD_BACKEND", "memory"),
            database_url=os.getenv("REBOOKLAB_DATABASE_URL"),
            simulator_url=os.getenv("REBOOKLAB_SIMULATOR_URL"),
            model_dir=Path(os.getenv("REBOOKLAB_MODEL_DIR", "artifacts/models")),
            runs_dir=Path(os.getenv("REBOOKLAB_RUNS_DIR", "artifacts/runs")),
            promoted_file=Path(os.getenv("REBOOKLAB_PROMOTED_FILE", "artifacts/promoted.json")),
            fixtures_dir=Path(os.getenv("REBOOKLAB_FIXTURES", str(Path(__file__).resolve().parents[3] / "fixtures"))),
        )
