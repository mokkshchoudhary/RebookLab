from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rebooklab.baselines.features import LinearConfig
from rebooklab.baselines.rules import RulesPredictor
from rebooklab.contracts.dialogue import (
    AirportName,
    Basis,
    BookingFacts,
    ChangeSet,
    Comparison,
    Decision,
    Intent,
    Modality,
    Role,
    Slot,
    SlotOp,
    TurnInput,
)
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.models.calibration import fit_and_save
from rebooklab.models.encoding import Vocabulary
from rebooklab.models.registry import load_predictor
from rebooklab.training import loop as training_loop
from rebooklab.training.examples import TrainingExample
from rebooklab.training.fit_linear import fit_linear
from rebooklab.training.fit_rules import write_rules_manifest
from rebooklab.training.loop import TrainConfig, train


def _records() -> list[SimpleNamespace]:
    records: list[SimpleNamespace] = []
    for index in range(3):
        utterance = f"please help passenger case {index}"
        turn = TurnInput(
            utterance=utterance,
            booking=BookingFacts(origin="ALD", destination="BRK", party_size=1),
            airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
        )
        label = ChangeSet(intent=Intent.OTHER)
        dataset_turn = SimpleNamespace(input=turn, gold=label, candidate_labels=())
        records.append(SimpleNamespace(fingerprint=f"fingerprint-{index}", turns=(dataset_turn,)))
    return records


def test_training_runs_and_resume_matches_uninterrupted_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    root = tmp_path / "training-check"
    records = _records()
    try:
        config = TrainConfig(seed=7, epochs=2, batch_size=3, patience=3, hidden=12, word_dim=16, dropout=0.0)
        uninterrupted = train(config, records, records, root / "full")  # type: ignore[arg-type]
        original_save = training_loop._atomic_checkpoint

        def stop_after_first_epoch(path: Path, state: dict[str, object]) -> None:
            original_save(path, state)  # type: ignore[arg-type]
            if state["epoch"] == 0:
                raise RuntimeError("simulated interruption after atomic checkpoint")

        monkeypatch.setattr(training_loop, "_atomic_checkpoint", stop_after_first_epoch)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(config, records, records, root / "resumed")  # type: ignore[arg-type]
        monkeypatch.setattr(training_loop, "_atomic_checkpoint", original_save)
        changed_record = SimpleNamespace(
            fingerprint=records[0].fingerprint,
            turns=(
                SimpleNamespace(
                    input=records[0].turns[0].input.model_copy(update={"utterance": "changed input data"}),
                    gold=records[0].turns[0].gold,
                    candidate_labels=(),
                ),
            ),
        )
        with pytest.raises(ValueError, match="resume refused"):
            train(replace(config, resume=True), [changed_record, *records[1:]], records, root / "resumed")  # type: ignore[arg-type]
        resumed = train(replace(config, resume=True), records, records, root / "resumed")  # type: ignore[arg-type]
        assert uninterrupted.parameters > 0
        assert uninterrupted.best_validation == resumed.best_validation
        assert (root / "resumed" / "weights.safetensors").read_bytes() == (
            root / "full" / "weights.safetensors"
        ).read_bytes()
    finally:
        shutil.rmtree(root)


def test_vocabulary_fit_does_not_include_validation_records() -> None:
    records = _records()
    vocabulary = Vocabulary.fit([record.turns[0].input for record in records[:1]])
    assert "case" in vocabulary.words
    assert "validationonlytoken" not in vocabulary.words


def test_rule_and_linear_bundles_load_and_accept_calibration(tmp_path: Path) -> None:
    records = _records()
    rule_dir = tmp_path / "rules"
    write_rules_manifest("smoke", rule_dir)
    rule = RulesPredictor()
    turn = records[0].turns[0].input
    rule_prediction = rule.predict(turn)
    fit_and_save(rule, [(rule_prediction, True), (rule_prediction, False)], rule_dir)
    loaded_rule = load_predictor(rule_dir)
    assert loaded_rule.model_id == "rules"
    assert loaded_rule.predict(turn).calibrated

    linear_dir = tmp_path / "linear-smoke-main-s17"
    manifest = fit_linear(records, records, LinearConfig(c_values=(1.0,)), linear_dir)  # type: ignore[arg-type]
    assert manifest.model_id == "linear-smoke-main-s17"
    loaded_linear = load_predictor(linear_dir)
    assert loaded_linear.model_id == manifest.model_id
    assert loaded_linear.predict(turn).changeset == records[0].turns[0].gold
    linear_prediction = loaded_linear.predict(turn)
    fit_and_save(loaded_linear, [(linear_prediction, True), (linear_prediction, False)], linear_dir)
    assert load_predictor(linear_dir).predict(turn).calibrated


def test_varied_32_turn_overfit_diagnostic_is_nonconstant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    turns = []
    for index in range(32):
        question = index % 2 == 1
        text = f"Can I take this route marker{index}?" if question else f"Please help with marker{index}."
        turn = TurnInput(
            utterance=text,
            booking=BookingFacts(origin="ALD", destination="BRK", party_size=1),
            airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
        )
        gold = ChangeSet(intent=Intent.QUESTION if question else Intent.OTHER)
        turns.append(SimpleNamespace(input=turn, gold=gold, candidate_labels=()))
    records = [SimpleNamespace(fingerprint="overfit-32", turns=tuple(turns))]
    manifest = train(
        TrainConfig(
            seed=91,
            epochs=45,
            batch_size=32,
            patience=45,
            learning_rate=0.006,
            hidden=12,
            word_dim=16,
            dropout=0,
        ),
        records,
        records,
        tmp_path / "overfit",
    )  # type: ignore[arg-type]
    predictor = load_predictor(tmp_path / "overfit")
    predicted = [predictor.predict(item.input).changeset.intent for item in turns]
    assert manifest.best_validation is not None and manifest.best_validation >= 0.99
    assert len(set(predicted)) == 2


def test_optional_loss_heads_are_masked_without_matching_labels() -> None:
    import torch

    from rebooklab.training.loop import _losses

    turn = _records()[0].turns[0].input.model_copy(update={"utterance": "by 17:30 and £45"})
    candidates = generate_candidates(turn)
    example = TrainingExample(
        turn=turn,
        gold=ChangeSet(intent=Intent.OTHER),
        roles=tuple(Role.NONE.value for _ in candidates),
        comparisons=tuple(None for _ in candidates),
        bases=tuple(None for _ in candidates),
        candidates=candidates,
    )
    output = {
        "intent": torch.zeros((1, len(Intent))),
        "decision": torch.zeros((1, len(Decision))),
        "operations": torch.zeros((1, len(Slot), len(SlotOp))),
        "modality": torch.zeros((1, len(Modality))),
        "role": torch.zeros((1, len(candidates), len(Role))),
        "comparison": torch.zeros((1, len(candidates), len(Comparison))),
        "basis": torch.zeros((1, len(candidates), len(Basis) + 1)),
    }
    losses = _losses(output, [example], torch.device("cpu"))
    assert losses["comparison"].item() == 0
    assert losses["basis"].item() == 0
    assert losses["modality"].item() == 0
