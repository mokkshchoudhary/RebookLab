"""Transactional, checksum-checked SQL migrations for the simulator database."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import psycopg

_MIGRATION = re.compile(r"^\d{4}_[a-z0-9_]+\.sql$")
_DEFAULT_DIR = Path(__file__).resolve().parents[3] / "migrations"


def migrate(dsn: str, directory: str | Path | None = None) -> None:
    """Apply each numbered SQL file once and refuse edits to applied files."""
    root = Path(directory or os.environ.get("REBOOKLAB_MIGRATIONS", _DEFAULT_DIR))
    files = sorted(path for path in root.glob("*.sql") if _MIGRATION.fullmatch(path.name))
    with psycopg.connect(dsn) as connection:
        connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("rebooklab:migrations",))
        connection.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(name text PRIMARY KEY, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        for path in files:
            content = path.read_bytes()
            checksum = hashlib.sha256(content).hexdigest()
            row = connection.execute("SELECT checksum FROM schema_migrations WHERE name = %s", (path.name,)).fetchone()
            if row is not None:
                if row[0] != checksum:
                    raise RuntimeError(f"Applied migration changed: {path.name}")
                continue
            # A savepoint keeps each migration atomic while the advisory lock spans the whole sequence.
            with connection.transaction():
                connection.execute(content.decode("utf-8"), prepare=False)
                connection.execute(
                    "INSERT INTO schema_migrations (name, checksum) VALUES (%s, %s)", (path.name, checksum)
                )


def main() -> None:
    dsn = os.environ.get("REBOOKLAB_DATABASE_URL")
    if not dsn:
        raise SystemExit("REBOOKLAB_DATABASE_URL is required")
    migrate(dsn)


if __name__ == "__main__":
    main()
