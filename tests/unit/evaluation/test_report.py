import csv
import re
from pathlib import Path

import pytest

from rebooklab.baselines.rules import RulesPredictor
from rebooklab.contracts.dialogue import Prediction, Slot, TurnInput
from rebooklab.contracts.experiment import EnvironmentInfo, RunManifest, RunMetrics
from rebooklab.contracts.scenario import Split
from rebooklab.data.generate import build_group
from rebooklab.evaluation.gold import GoldPredictor
from rebooklab.evaluation.metrics import (
    Arm,
    Bootstraps,
    compute_metrics,
    confusion_matrices,
    paired_differences,
    reliability_tables,
)
from rebooklab.evaluation.replay import build_replay, write_run
from rebooklab.evaluation.report import render_report
from rebooklab.evaluation.runner import evaluate_interactive, evaluate_scripted

CURVE = {"epochs": [{"epoch": 1, "train_loss": 2.0, "validation_metric": 0.4}]}


def manifest(run_id: str, profile: str, splits: tuple[Split, ...]) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        title="Report <b>checks</b>",
        profile=profile,
        kind="validation",
        config={"threshold": 0.7},
        dataset_fingerprint="dataset",
        split_fingerprints={},
        splits=splits,
        models=(),
        policies=("mandatory",),
        protocol_sha256=None,
        bootstrap_samples=50,
        environment=EnvironmentInfo(python="3.12", platform="test", device="cpu", code_version="test"),
        created_at="2026-01-01T00:00:00Z",
        elapsed_seconds=1,
    )


class DeafToMoney(RulesPredictor):
    """Fails on purpose: it never hears a budget, so the run contains failures to show."""

    def predict(self, turn: TurnInput) -> Prediction:
        prediction = super().predict(turn)
        heard = tuple(c for c in prediction.changeset.changes if c.slot is not Slot.MAX_EXTRA_MINOR)
        return prediction.model_copy(update={"changeset": prediction.changeset.model_copy(update={"changes": heard})})


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    records = [record for index in range(12) for record in build_group(5, Split.VALIDATION, index)[0]]
    rules, gold = DeafToMoney(), GoldPredictor()
    cases = [row for model in (rules, gold) for row in evaluate_interactive(records, model, "mandatory")]
    turns = [row for mode in ("teacher_forced", "rolling") for row in evaluate_scripted(records, rules, mode)]
    boot = Bootstraps([*cases, *turns], samples=50)
    metrics = RunMetrics(
        run_id="r",
        metrics=compute_metrics(cases, turns, boot),
        differences=paired_differences(
            [(Arm(rules.model_id, (rules.model_id,)), Arm(gold.model_id, (gold.model_id,)))], cases, turns, boot
        ),
        reliability=reliability_tables(turns),
        confusion=confusion_matrices(turns),
    )
    by_id = {record.id: record for record in records}
    failed = [case for case in cases if case.model_id == rules.model_id and not case.success][:2]
    replays = [build_replay("r", by_id[case.case_id], rules, "mandatory", case) for case in failed]
    hostile = replays[0].turns[0].turn.model_copy(update={"utterance": "<script>alert(1)</script>"})
    first = replays[0].turns[0].model_copy(update={"turn": hostile})
    replays[0] = replays[0].model_copy(update={"turns": (first, *replays[0].turns[1:])})
    root = tmp_path_factory.mktemp("runs")
    return write_run(root, manifest("r", "smoke", (Split.VALIDATION,)), metrics, cases, turns, replays, {"net": CURVE})


def test_page_is_self_contained_escaped_and_marked_as_smoke(run_dir: Path) -> None:
    page = render_report(run_dir).read_text(encoding="utf-8")
    assert "Smoke profile: checks that the pipeline works, not evidence of quality" in page
    assert "<script" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "Report &lt;b&gt;checks" in page
    assert not re.search(r"https?://|url\(|<link|<img", page)


def test_numbers_on_the_page_come_from_the_run(run_dir: Path) -> None:
    page = render_report(run_dir).read_text(encoding="utf-8")
    metrics = RunMetrics.model_validate_json((run_dir / "metrics.json").read_bytes())
    for row in metrics.metrics:
        if row.metric == "valid_booking_rate" and row.slice == "all":
            assert f"{row.numerator:.0f} of {row.denominator}" in page
            assert row.value is not None and f"{row.value * 100:.1f}%" in page
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == len(metrics.metrics)


def test_missing_measurements_are_named_as_missing(tmp_path: Path) -> None:
    empty = RunMetrics(run_id="empty", metrics=(), differences=())
    page = render_report(write_run(tmp_path, manifest("empty", "full", ()), empty, [], [])).read_text(encoding="utf-8")
    assert "Not run." in page and "Smoke profile" not in page
    assert "0.0%" not in page and "100.0%" not in page
