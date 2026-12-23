from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    AirportName,
    Basis,
    BookingFacts,
    CandidateKind,
    Comparison,
    Decision,
    Intent,
    Modality,
    Role,
    SlotOp,
    TurnInput,
)
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.models.calibration import ConfidenceCalibrator, reliability
from rebooklab.models.encoding import Vocabulary
from rebooklab.models.network import CompactDialogueNet, NetworkConfig
from rebooklab.models.neural import NeuralPredictor
from rebooklab.models.registry import BundleError, load_predictor


def _turn(text: str = "by 17:30 spend £45 each") -> TurnInput:
    return TurnInput(
        utterance=text,
        booking=BookingFacts(origin="ALD", destination="BRK", party_size=2),
        airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
    )


def _model(vocabulary: Vocabulary) -> CompactDialogueNet:
    return CompactDialogueNet(
        NetworkConfig(
            len(vocabulary.words) + 13,
            len(vocabulary.chars) + 1,
            len(Intent),
            len(Decision),
            len(SlotOp),
            len(Modality),
            len(Role),
            len(Comparison),
            len(Basis) + 1,
            word_dim=16,
            char_dim=8,
            char_channels=8,
            hidden=12,
            dropout=0.0,
        )
    )


def test_candidate_offsets_round_trip_and_unknown_validation_words() -> None:
    turn = _turn()
    candidates = generate_candidates(turn)
    encoded = Vocabulary.fit([turn]).encode(turn, candidates)
    for candidate in candidates:
        assert turn.utterance[candidate.evidence.start : candidate.evidence.end] == candidate.evidence.text
    assert any(candidate.kind is CandidateKind.TIME for candidate in candidates)
    assert any(candidate.kind is CandidateKind.AMOUNT for candidate in candidates)
    validation = _turn("rarevalidationword 17:30")
    vocab = Vocabulary.fit([turn])
    assert "rarevalidationword" not in vocab.words
    assert 0 in vocab.encode(validation, generate_candidates(validation)).tokens
    assert len(encoded.tokens) > 0


def test_network_batch_padding_invariance_and_empty_candidates() -> None:
    short = _turn("yes")
    long = _turn("we need to travel by 17:30 and can spend £45 each, please keep the two of us together")
    vocab = Vocabulary.fit([short, long])
    net = _model(vocab).eval()
    predictor = NeuralPredictor(net, vocab)
    one = predictor._forward([vocab.encode(short, ())])
    batch = predictor._forward([vocab.encode(short, ()), vocab.encode(long, generate_candidates(long))])
    for name in ("intent", "decision", "operations", "modality", "dialogue"):
        assert torch.allclose(one[name][0], batch[name][0], atol=1e-6)
    batch_prediction = predictor.predict_batch([short, long])[0]
    single_prediction = predictor.predict(short)
    assert batch_prediction.changeset == single_prediction.changeset
    assert abs(batch_prediction.confidence - single_prediction.confidence) < 1e-5
    assert predictor.predict(short).candidates == ()
    long_prediction = predictor.predict(long)
    for candidate, heads in zip(long_prediction.candidates, long_prediction.heads.candidates, strict=True):
        assert set(heads.role) == set(ROLES_BY_KIND[candidate.kind])


def test_save_load_parity_and_tamper_detection(tmp_path: Path) -> None:
    turn = _turn()
    vocab = Vocabulary.fit([turn])
    predictor = NeuralPredictor(_model(vocab), vocab)
    expected = predictor.predict(turn)
    predictor.save(tmp_path)
    loaded = NeuralPredictor.load(tmp_path)
    actual = loaded.predict(turn)
    assert expected.changeset == actual.changeset
    assert abs(expected.confidence - actual.confidence) < 1e-5
    code = (
        "import socket, sys; "
        "socket.socket.connect = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError('network used')); "
        "from pathlib import Path; "
        "from rebooklab.models.registry import load_predictor; "
        "assert 'rebooklab.training' not in sys.modules; "
        "load_predictor(Path(sys.argv[1]))"
    )
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, timeout=30)
    weights = tmp_path / "weights.safetensors"
    original = weights.read_bytes()
    weights.write_bytes(original + b"x")
    with pytest.raises(ValueError, match="checksum"):
        NeuralPredictor.load(tmp_path)


def test_long_utterance_is_not_truncated() -> None:
    turn = _turn("a" * 500)
    encoded = Vocabulary.fit([turn]).encode(turn, generate_candidates(turn), max_tokens=32)
    assert not encoded.truncated
    assert max(end for _, end in encoded.offsets) == 500


def test_history_ablation_is_applied_at_inference() -> None:
    from rebooklab.contracts.dialogue import HistoryTurn, Speaker

    first = _turn("yes").model_copy(update={"history": (HistoryTurn(speaker=Speaker.AGENT, text="Do you accept?"),)})
    second = first.model_copy(
        update={"history": (HistoryTurn(speaker=Speaker.AGENT, text="Which city should you visit?"),)}
    )
    vocabulary = Vocabulary.fit([first, second])
    model = _model(vocabulary)
    no_history = NeuralPredictor(model, vocabulary, no_history=True)
    assert no_history.predict(first).model_dump_json() == no_history.predict(second).model_dump_json()
    assert vocabulary.encode(first, ()).tokens != vocabulary.encode(second, ()).tokens
    assert vocabulary.encode(first, (), no_history=True).tokens == vocabulary.encode(second, (), no_history=True).tokens


def test_registry_loads_neural_and_refuses_tampered_vocabulary(tmp_path: Path) -> None:
    turn = _turn()
    vocabulary = Vocabulary.fit([turn])
    predictor = NeuralPredictor(_model(vocabulary), vocabulary, model_id="neural-smoke-main-s17")
    predictor.save(tmp_path)
    loaded = load_predictor(tmp_path)
    assert loaded.model_id == predictor.model_id
    vocabulary_path = tmp_path / "vocabulary.json"
    vocabulary_path.write_text(vocabulary_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(BundleError, match="checksum mismatch"):
        load_predictor(tmp_path)


def test_registry_rejects_unknown_kind_and_non_plain_file_name(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"model_id":"mystery","kind":"mystery","files":{}}', encoding="utf-8")
    with pytest.raises(BundleError, match="unknown predictor kind"):
        load_predictor(tmp_path)
    manifest.write_text(
        '{"model_id":"mystery","kind":"neural","files":{"../weights.safetensors":"bad"}}',
        encoding="utf-8",
    )
    with pytest.raises(BundleError, match="non-plain file name"):
        load_predictor(tmp_path)


def test_calibrator_reduces_overconfidence_ece() -> None:
    turn = _turn("irrelevant")
    predictor = NeuralPredictor(_model(Vocabulary.fit([turn])), Vocabulary.fit([turn]))
    base = predictor.predict(turn).model_copy(update={"confidence": 0.95})
    predictions = [base for _ in range(40)]
    labels = [i < 20 for i in range(40)]
    calibration = ConfidenceCalibrator.fit(predictions, labels, steps=500)
    calibrated = [p.model_copy(update={"confidence": calibration.predict(p), "calibrated": True}) for p in predictions]
    before = reliability(predictions, labels)
    after = reliability(calibrated, labels)
    assert after["ece"] < before["ece"]
    assert after["brier"] < before["brier"]
