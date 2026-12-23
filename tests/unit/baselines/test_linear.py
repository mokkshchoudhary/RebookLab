"""Author-written smoke tests for the statistical baseline (not benchmark data)."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import joblib
import pytest

from rebooklab.baselines.features import LinearConfig, TrainingExample
from rebooklab.baselines.linear import LinearPredictor
from rebooklab.contracts.dialogue import (
    AirportName,
    Basis,
    BookingFacts,
    ChangeSet,
    Comparison,
    Decision,
    Intent,
    Role,
    Slot,
    SlotChange,
    SlotOp,
    TurnInput,
)
from rebooklab.dialogue.candidates import generate_candidates


def make_turn(text: str) -> TurnInput:
    return TurnInput(
        utterance=text,
        booking=BookingFacts(origin="ALD", destination="BRK", party_size=2),
        airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
    )


def make_examples(count: int, *, suffix: str = "training") -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for index in range(count):
        is_question = index % 2 == 1
        text = (
            f"Can I take option B {suffix} marker{index}?"
            if is_question
            else f"Please arrive by 17:30 and allow £60 extra {suffix} marker{index}."
        )
        turn = make_turn(text)
        candidates = generate_candidates(turn)
        roles = tuple(
            Role.ARRIVAL_DEADLINE
            if candidate.kind.value == "time"
            else Role.MAX_EXTRA_MINOR
            if candidate.kind.value == "amount"
            else Role.OPTION_REF
            for candidate in candidates
        )
        comparisons = tuple(
            Comparison.INCLUSIVE if candidate.kind.value == "time" else None for candidate in candidates
        )
        bases = tuple(Basis.PARTY if candidate.kind.value == "amount" else None for candidate in candidates)
        gold = (
            ChangeSet(intent=Intent.QUESTION, decision=Decision.NONE, option_ref="B")
            if is_question
            else ChangeSet(
                intent=Intent.REQUEST,
                decision=Decision.NONE,
                changes=(
                    SlotChange(
                        slot=Slot.ARRIVAL_DEADLINE,
                        operation=SlotOp.SET,
                        value="17:30",
                        comparison=Comparison.INCLUSIVE,
                        evidence=next(candidate.evidence for candidate in candidates if candidate.kind.value == "time"),
                    ),
                    SlotChange(
                        slot=Slot.MAX_EXTRA_MINOR,
                        operation=SlotOp.SET,
                        value=6000,
                        basis=Basis.PARTY,
                        evidence=next(
                            candidate.evidence for candidate in candidates if candidate.kind.value == "amount"
                        ),
                    ),
                ),
            )
        )
        examples.append(TrainingExample(turn, gold, roles, comparisons, bases))
    return examples


@pytest.fixture(scope="module")
def fitted() -> tuple[LinearPredictor, list[TrainingExample]]:
    examples = make_examples(60)
    model = LinearPredictor().fit(
        examples,
        make_examples(3, suffix="validationonlyword"),
        LinearConfig(c_values=(0.5, 2.0), max_iter=300),
        model_id="handwritten-test",
    )
    return model, examples


def test_training_examples_overfit_and_predictions_are_valid(
    fitted: tuple[LinearPredictor, list[TrainingExample]],
) -> None:
    model, examples = fitted
    predictions = model.predict_many([example.turn for example in examples[:8]])
    assert all(prediction.changeset == examples[index].gold for index, prediction in enumerate(predictions))
    assert all(0 <= prediction.confidence <= 1 for prediction in predictions)
    assert len({prediction.changeset.intent for prediction in predictions}) == 2
    assert model.model_id == "handwritten-test"


def test_empty_candidates_unseen_text_and_long_text(fitted: tuple[LinearPredictor, list[TrainingExample]]) -> None:
    model, _ = fitted
    no_candidates = model.predict(make_turn("Please help me with this journey."))
    assert no_candidates.candidates == ()
    assert len(no_candidates.heads.candidates) == 0
    unseen = model.predict(make_turn("Zyzzogeton passenger requests a flibbertigibbet."))
    assert unseen.changeset.intent in Intent
    long_turn = model.predict(make_turn("x" * 500))
    assert 0 <= long_turn.confidence <= 1


def test_validation_vocabulary_is_not_fitted(fitted: tuple[LinearPredictor, list[TrainingExample]]) -> None:
    model, _ = fitted
    assert "marker1" in model.vectorizers["turn:words"].vocabulary_
    assert "validationonlyword" not in model.vectorizers["turn:words"].vocabulary_


def test_save_load_parity_and_checksum_rejection(
    fitted: tuple[LinearPredictor, list[TrainingExample]], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, examples = fitted
    files: dict[str, bytes | str] = {}
    target = Path("linear-test-artifact")
    monkeypatch.setattr(Path, "mkdir", lambda self, **kwargs: None)
    monkeypatch.setattr(Path, "write_text", lambda self, data, **kwargs: files.__setitem__(self.name, data))
    monkeypatch.setattr(Path, "read_text", lambda self, **kwargs: str(files[self.name]))
    monkeypatch.setattr(Path, "read_bytes", lambda self: bytes(files[self.name]))
    original_dump = joblib.dump
    original_load = joblib.load

    def dump_memory(value: object, _path: object, **kwargs: object) -> None:
        stream = BytesIO()
        original_dump(value, stream, **kwargs)
        files["model.joblib"] = stream.getvalue()

    def load_memory(_path: object) -> object:
        return original_load(BytesIO(bytes(files["model.joblib"])))

    monkeypatch.setattr(joblib, "dump", dump_memory)
    monkeypatch.setattr(joblib, "load", load_memory)
    model.save(target)
    before = model.predict(examples[0].turn)
    loaded = LinearPredictor.load(target)
    assert loaded.model_id == model.model_id
    assert loaded.predict(examples[0].turn).model_dump_json() == before.model_dump_json()
    metadata = json.loads(str(files["weights.json"]))
    assert metadata["files"]["model.joblib"]
    files["model.joblib"] = b"tampered"
    with pytest.raises(ValueError, match="checksum mismatch"):
        LinearPredictor.load(target)


def test_fit_is_deterministic() -> None:
    examples = make_examples(60)
    config = LinearConfig(c_values=(1.0,), max_iter=300)
    first = LinearPredictor().fit(examples, (), config, model_id="same")
    second = LinearPredictor().fit(examples, (), config, model_id="same")
    text = examples[0].turn
    assert first.predict(text).model_dump_json() == second.predict(text).model_dump_json()
