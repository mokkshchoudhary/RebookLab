from __future__ import annotations

import json
from pathlib import Path

import pytest

from rebooklab.cli.main import main

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _in_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


def test_predict_prints_the_changes_as_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--json", "predict", "--model", "rules", "--text", "We must arrive by 6 pm, £60 in total"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert {row["slot"]: row["value"] for row in result["changes"]} == {
        "arrival_deadline": "18:00",
        "max_extra_minor": 6000,
    }


def test_local_demo_runs_without_a_service(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--local", "--model", "rules"]) == 0
    assert "followed reference: True" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["evaluate", "--profile", "smoke", "--split", "test"], "add --locked"),
        (["evaluate", "--profile", "smoke", "--split", "validation", "--reopen", "why"], "belong to --split test"),
        (["train", "--profile", "smoke", "--variant", "no_history"], "for --models neural"),
        (["predict", "--model", "../secret", "--text", "x"], "no trained bundle"),
        (["demo", "--api", "http://127.0.0.1:9"], "no service at"),
        (["replay", "--run", "absent", "--case", "x"], "no finished run absent"),
    ],
)
def test_mistakes_get_one_clear_line(command: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(command) == 1
    error = capsys.readouterr().err
    assert message in error
    assert len(error.strip().splitlines()) == 1
