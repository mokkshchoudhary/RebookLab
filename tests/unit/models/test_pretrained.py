from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from rebooklab.contracts.dialogue import AirportName, BookingFacts, Candidate, CandidateKind, Evidence, TurnInput
from rebooklab.contracts.scenario import Split
from rebooklab.data.generate import build_group
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.models.pretrained import (
    ENCODER_SHA256,
    EncoderUnavailable,
    PretrainedNet,
    PretrainedPredictor,
    _context,
    load_local_encoder,
    verify_encoder,
)
from rebooklab.models.registry import load_predictor
from rebooklab.training.pretrained import PretrainedConfig, _set_stage_trainable, train_pretrained


def _turn(text: str = "by 5:30 pm, we can spend £45 each") -> TurnInput:
    return TurnInput(
        utterance=text,
        booking=BookingFacts(origin="ALD", destination="BRK", party_size=2),
        airports=(AirportName(id="ALD", name="Alder"), AirportName(id="BRK", name="Bracken")),
    )


def _local_encoder():
    try:
        return load_local_encoder()
    except EncoderUnavailable as error:
        pytest.skip(f"pinned local encoder unavailable: {error.reason}")


@pytest.fixture(scope="module")
def predictor() -> PretrainedPredictor:
    encoder, tokenizer = _local_encoder()
    model = PretrainedNet(encoder, encoder.config.hidden_size, 0.0)
    return PretrainedPredictor(model, tokenizer, max_tokens=256)


def test_pinned_hash_and_unavailable_errors(tmp_path: Path) -> None:
    assert len(ENCODER_SHA256) == 64
    with pytest.raises(EncoderUnavailable, match="missing"):
        verify_encoder(tmp_path / "missing")
    directory = tmp_path / "encoder"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"wrong")
    with pytest.raises(EncoderUnavailable, match="sha256"):
        verify_encoder(directory)


def test_offsets_cover_candidate_characters(predictor: PretrainedPredictor) -> None:
    turn = _turn("£45 each, by 5:30 pm, Caféton, Bracke; tyop café").model_copy(
        update={
            "airports": (
                AirportName(id="ALD", name="Caféton"),
                AirportName(id="BRK", name="Bracken"),
            )
        }
    )
    candidates = generate_candidates(turn)
    assert {candidate.evidence.text for candidate in candidates} >= {"£45", "5:30 pm", "Caféton", "Bracke"}
    packed = predictor._encode(turn, candidates)
    encoded = predictor.tokenizer(
        _context(turn)[0], turn.utterance, add_special_tokens=True, return_offsets_mapping=True, truncation=False
    )
    sequence = encoded.sequence_ids()
    for candidate, (start, end) in zip(candidates, packed["spans"], strict=True):
        assert start >= 0 and end > start
        offsets = [
            offset
            for index, offset in enumerate(encoded["offset_mapping"])
            if sequence[index] == 1 and offset[1] > offset[0] and index >= start and index < end
        ]
        assert min(offset[0] for offset in offsets) == candidate.evidence.start
        assert max(offset[1] for offset in offsets) == candidate.evidence.end
        assert turn.utterance[candidate.evidence.start : candidate.evidence.end] == candidate.evidence.text


def test_masked_candidates_empty_candidates_and_padding_invariance(predictor: PretrainedPredictor) -> None:
    turn = _turn("yes now")
    uncovered = Candidate(
        kind=CandidateKind.TIME,
        evidence=Evidence(start=3, end=4, text=" "),
        value="17:30",
    )
    packed = predictor._encode(turn, (uncovered,))
    assert packed["spans"] == [(-1, -1)]
    empty = predictor._forward([predictor._encode(turn, ())])
    from rebooklab.contracts.dialogue import Role

    assert empty["role"].shape == (1, 0, len(Role))
    short = _turn("yes")
    long = _turn("We can leave after lunch, but must arrive by 17:30 and keep all passengers together")
    one = predictor._forward([predictor._encode(short, ())])
    mixed = predictor._forward([predictor._encode(short, ()), predictor._encode(long, generate_candidates(long))])
    assert torch.allclose(one["intent"][0], mixed["intent"][0], atol=1e-4, rtol=0)
    assert torch.allclose(one["decision"][0], mixed["decision"][0], atol=1e-4, rtol=0)


def test_save_load_registry_without_encoder_cache(predictor: PretrainedPredictor, tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    predictor.save(bundle)
    turn = _turn()
    expected = predictor.predict(turn)
    code = """
import os
import sys
from pathlib import Path
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['REBOOKLAB_ENCODER_DIR'] = str(Path(sys.argv[2]))
from rebooklab.models.registry import load_predictor
from rebooklab.contracts.dialogue import AirportName, BookingFacts, TurnInput
predictor = load_predictor(Path(sys.argv[1]))
turn = TurnInput(
    utterance='by 5:30 pm, we can spend £45 each',
    booking=BookingFacts(origin='ALD', destination='BRK', party_size=2),
    airports=(AirportName(id='ALD', name='Alder'), AirportName(id='BRK', name='Bracken')),
)
print(predictor.predict(turn).model_dump_json())
"""
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", code, str(bundle), str(tmp_path / "not-a-cache")],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert completed.returncode == 0, completed.stderr
    from rebooklab.contracts.dialogue import Prediction

    actual = Prediction.model_validate_json(completed.stdout.strip())
    assert actual.changeset == expected.changeset
    assert actual.confidence == pytest.approx(expected.confidence, abs=1e-4)


def test_freeze_then_unfreeze_only_final_layers() -> None:
    encoder, _ = _local_encoder()
    model = PretrainedNet(encoder, encoder.config.hidden_size, 0.0)
    layers = list(model.encoder.encoder.layer)
    before = {name: value.detach().clone() for name, value in model.encoder.state_dict().items()}
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    model.encoder.eval()
    assert all(not parameter.requires_grad for parameter in model.encoder.parameters())
    assert all(torch.equal(before[name], value) for name, value in model.encoder.state_dict().items())
    _set_stage_trainable(model, 2)
    trainable = {name for name, parameter in model.encoder.named_parameters() if parameter.requires_grad}
    assert trainable
    assert all(any(name.startswith(f"encoder.layer.{i}.") for i in (4, 5)) for name in trainable)
    assert all(not parameter.requires_grad for parameter in layers[0].parameters())


@pytest.mark.slow
def test_tiny_two_stage_training_bundle(tmp_path: Path) -> None:
    _local_encoder()
    records = [build_group(29, Split.TRAIN, index)[0][0] for index in range(12)]
    validation = [build_group(31, Split.VALIDATION, 0)[0][0]]
    manifest = train_pretrained(
        PretrainedConfig(
            profile="smoke",
            seed=3,
            epochs_stage1=1,
            epochs_stage2=1,
            batch_size=32,
            patience=1,
            device="cpu",
            dropout=0.0,
        ),
        records,
        validation,
        tmp_path / "trained",
    )
    loaded = load_predictor(tmp_path / "trained", "cpu")
    assert loaded.model_id == manifest.model_id
    assert manifest.kind == "pretrained"
    assert manifest.parameters > 0
