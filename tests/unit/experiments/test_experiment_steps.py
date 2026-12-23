from __future__ import annotations

import json
from pathlib import Path

import pytest

from rebooklab.experiments.fingerprint import fingerprint
from rebooklab.experiments.lock import AlreadyOpened, acquire, entries, protocol_hash
from rebooklab.experiments.models import Job, fit, training_records
from rebooklab.experiments.orchestrate import Config
from rebooklab.experiments.selection import Candidate, choose, choose_threshold

ROOT = Path(__file__).resolve().parents[3]


def test_fingerprint_tracks_every_input_and_ignores_order() -> None:
    base = fingerprint(settings={"epochs": 1, "seed": 17}, code="a")
    assert base == fingerprint(code="a", settings={"seed": 17, "epochs": 1})
    assert base != fingerprint(settings={"epochs": 2, "seed": 17}, code="a")
    assert base != fingerprint(settings={"epochs": 1, "seed": 17}, code="b")


def _open(path: Path, run_id: str, reopen: str | None = None) -> dict[str, object]:
    return acquire(path, dataset="data", models=["rules"], protocol="protocol", run_id=run_id, reopen=reopen)


def test_held_out_data_opens_once_and_every_reopening_is_recorded(tmp_path: Path) -> None:
    path = tmp_path / "locks" / "data.json"
    first = _open(path, "run-1")
    assert first["reopened"] is False
    assert _open(path, "run-1") == first, "an interrupted run may continue"
    with pytest.raises(AlreadyOpened, match="run-1"):
        _open(path, "run-2")
    with pytest.raises(AlreadyOpened):
        _open(path, "run-2", "  ")
    again = _open(path, "run-2", "fixed a scoring defect")
    assert again["reopened"] is True
    assert again["reopen_reason"] == "fixed a scoring defect"
    assert [row["run_id"] for row in entries(path)] == ["run-1", "run-2"]


def test_protocol_hash_does_not_depend_on_line_endings(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"one\r\ntwo\r\n")
    (tmp_path / "b.md").write_bytes(b"one\ntwo\n")
    assert protocol_hash(tmp_path / "a.md") == protocol_hash(tmp_path / "b.md")


def _candidate(model_id: str, rate: float, **changes: float) -> Candidate:
    values = {"false_confirmation_rate": 0.0, "clarifications": 1.0, "p95_ms": 10.0, "size_bytes": 100, **changes}
    return Candidate(model_id=model_id, kind="neural", valid_booking_rate=rate, **values)  # type: ignore[arg-type]


def test_selection_excludes_unsafe_and_slow_models_with_a_reason() -> None:
    result = choose(
        [
            _candidate("unsafe", 0.99, false_confirmation_rate=0.02),
            _candidate("slow", 0.98, p95_ms=151),
            _candidate("ok", 0.7),
        ]
    )
    assert result["model_id"] == "ok"
    reasons = {row["model_id"]: row["excluded"] for row in result["candidates"]}
    assert "false confirmation" in reasons["unsafe"]
    assert "latency" in reasons["slow"]
    assert reasons["ok"] is None


def test_selection_breaks_near_ties_by_questions_then_size() -> None:
    best, fewer = _candidate("best", 0.90), _candidate("fewer", 0.895, clarifications=0.5)
    assert choose([best, fewer])["model_id"] == "fewer"
    assert choose([best, _candidate("small", 0.891, size_bytes=1)])["model_id"] == "small"
    assert choose([best, _candidate("far", 0.88, clarifications=0.0)])["model_id"] == "best"


def test_selection_says_so_when_nothing_is_eligible() -> None:
    result = choose(
        [_candidate("bold", 1.0, false_confirmation_rate=0.1), _candidate("safer", 0.5, false_confirmation_rate=0.02)]
    )
    assert result["model_id"] == "safer"
    assert result["eligible"] is False
    assert "not recommended for deployment" in result["reason"]


def test_threshold_prefers_fewer_questions_at_equal_success() -> None:
    table = [
        {"threshold": 0.3, "valid_booking_rate": 0.8, "clarifications": 0.1},
        {"threshold": 0.5, "valid_booking_rate": 0.9, "clarifications": 0.4},
        {"threshold": 0.7, "valid_booking_rate": 0.9, "clarifications": 0.3},
    ]
    assert choose_threshold(table) == 0.7


class _Row:
    def __init__(self, record_id: str, group_id: str) -> None:
        self.id, self.group_id = record_id, group_id


def test_ablation_variants_have_the_same_size_and_differ_only_in_pairs() -> None:
    rows = [_Row(f"train-{i}-{half}", f"g{i}") for i in range(3) for half in ("a", "b")]
    rows += [_Row(f"train-{i}-a", f"g{i}") for i in range(3, 10)]
    without = training_records(rows, "no_counterfactual")  # type: ignore[arg-type]
    matched = training_records(rows, "size_matched")  # type: ignore[arg-type]
    assert len(without) == len(matched) == len(rows) - 3
    assert not [row for row in without if row.id.endswith("-b")]
    assert len([row for row in matched if row.id.endswith("-b")]) == 3
    assert training_records(rows, "main") == training_records(rows, "no_history") == rows  # type: ignore[arg-type]


def test_a_bundle_is_reused_and_kept_when_its_inputs_change(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"fingerprint": "one"}), encoding="utf-8")
    messages: list[str] = []
    bundle = fit(tmp_path, data, "smoke", Job("rules"), {}, "cpu", messages.append)
    assert bundle == tmp_path / "artifacts" / "models" / "rules"
    fit(tmp_path, data, "smoke", Job("rules"), {}, "cpu", messages.append)
    assert messages[-1] == "reuse rules"
    fit(tmp_path, data, "full", Job("rules"), {}, "cpu", messages.append)
    assert messages[-1] == "reuse rules", "both profiles share the rules"
    fit(tmp_path, data, "smoke", Job("rules"), {"changed": True}, "cpu", messages.append)
    assert len(list((tmp_path / "artifacts" / "models-archive").iterdir())) == 1
    assert (bundle / "manifest.json").exists()


@pytest.mark.parametrize("profile", ["smoke", "full"])
def test_shipped_configs_load(profile: str) -> None:
    config = Config.load(ROOT / "configs" / f"{profile}.yaml")
    names = [job.model_id(profile) for job in config.jobs()]
    assert names[0] == "rules"
    assert len(names) == len(set(names))
    assert "seed" not in config.training


def test_a_misspelt_setting_is_refused(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    path = tmp_path / "configs" / "x.yaml"
    path.write_text("profile: smoke\ntraining: {}\nboostrap_samples: 10\n", encoding="utf-8")
    with pytest.raises((ValueError, TypeError), match="boostrap_samples"):
        Config.load(path)
