"""Shared fixtures."""

import os
import shutil
import uuid
from collections.abc import Iterator
from functools import cache
from pathlib import Path

import psycopg
import pytest

SCRATCH = Path(__file__).resolve().parents[1] / ".pytest_tmp"


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """pytest creates its own with mode 0o700, which on Windows locks out sandboxed test runners."""
    path = SCRATCH / uuid.uuid4().hex[:12]
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@cache
def _local_database() -> bool:
    try:
        psycopg.connect("postgresql://rebooklab:rebooklab@127.0.0.1:5645/rebooklab_test", connect_timeout=3).close()
        return True
    except psycopg.Error:
        return False


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Without a configured database these tests are skipped. A configured one that is down is a failure."""
    configured = "REBOOKLAB_TEST_DATABASE_URL" in os.environ
    if item.get_closest_marker("postgres") and not configured and not _local_database():
        pytest.skip("no PostgreSQL test database, set REBOOKLAB_TEST_DATABASE_URL")
