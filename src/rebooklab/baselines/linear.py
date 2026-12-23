"""Classical TF-IDF and multinomial logistic dialogue predictor."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from rebooklab.baselines.features import LinearConfig, TrainingExample, last_words, turn_flags, typed_text
from rebooklab.contracts.dialogue import (
    ROLES_BY_KIND,
    Candidate,
    CandidateHeads,
    CandidateKind,
    Comparison,
    HeadOutputs,
    Modality,
    Prediction,
    Role,
    Slot,
    SlotOp,
    TurnInput,
)
from rebooklab.dialogue.candidates import generate_candidates
from rebooklab.dialogue.decoder import decode, raw_confidence

Label = TypeVar("Label", bound=str)


@dataclass
class _Head(Generic[Label]):
    labels: tuple[Label, ...]
    constant: Label | None
    estimator: LogisticRegression | None
    selected_c: float | None


def _candidate_text(turn: TurnInput, candidate: Candidate, all_candidates: tuple[Candidate, ...]) -> str:
    tokens = list(re.finditer(r"\S+", turn.utterance))
    center_i = next((i for i, token in enumerate(tokens) if token.end() > candidate.evidence.start), len(tokens))
    start_i = max(0, center_i - 6)
    end_i = min(len(tokens), center_i + 7)
    selected = tokens[start_i:end_i]
    words = [f"POS_{index - center_i}:{token.group()}" for index, token in enumerate(selected, start_i)]
    same_kind = sum(item.kind is candidate.kind for item in all_candidates)
    quote = turn.active_quote
    prior = turn.state.slots
    value = candidate.value
    bucket = "other"
    if candidate.kind is CandidateKind.AMOUNT and isinstance(value, int):
        prior_budget = prior.get(Slot.MAX_EXTRA_MINOR)
        reference = quote.total_extra_minor if quote else int(prior_budget.value) if prior_budget else 0
        bucket = "equal" if value == reference else "below" if value < reference else "above"
    elif candidate.kind is CandidateKind.TIME and quote and isinstance(value, str):
        minutes = int(value[:2]) * 60 + int(value[3:])
        bucket = (
            "before_quote" if minutes < quote.arrives else "at_quote" if minutes == quote.arrives else "after_quote"
        )
    elif candidate.kind is CandidateKind.COUNT:
        bucket = "equal_party" if value == turn.booking.party_size else "other_count"
    elif candidate.kind is CandidateKind.OPTION:
        bucket = "active_quote" if quote and value == quote.label else "other_option"
    return " ".join(
        [
            *words,
            f"KIND_{candidate.kind.value}",
            f"VALUE_BUCKET_{bucket}",
            f"POSITION_{candidate.evidence.start // 12}",
            f"SAME_KIND_{same_kind}",
        ]
    )


class LinearPredictor:
    """Trainable sklearn baseline implementing the shared Predictor contract."""

    def __init__(self) -> None:
        self.model_id = "linear-unfitted"
        self.config = LinearConfig()
        self.without_history = False
        self.vectorizers: dict[str, TfidfVectorizer | DictVectorizer] = {}
        self.heads: dict[str, _Head[Any]] = {}
        self.feature_counts: dict[str, int] = {}

    def _turn_matrix(self, turns: list[TurnInput], candidates: list[tuple[Candidate, ...]], *, fit: bool) -> Any:
        history = not self.without_history
        columns: dict[str, list[Any]] = {
            "words": [typed_text(turn, found) for turn, found in zip(turns, candidates, strict=True)],
            "chars": [turn.utterance for turn in turns],
            "flags": [turn_flags(turn, include_history=history) for turn in turns],
        }
        if history:  # separate vocabularies, so that what the agent said is not taken for the passenger's words
            columns["agent"] = [last_words(turn, "agent") for turn in turns]
            columns["passenger"] = [last_words(turn, "passenger") for turn in turns]
        return self._matrix("turn", columns, fit=fit)

    def _candidate_matrix(self, rows: list[tuple[TurnInput, Candidate, tuple[Candidate, ...]]], *, fit: bool) -> Any:
        history = not self.without_history
        columns: dict[str, list[Any]] = {
            "words": [_candidate_text(turn, candidate, candidates) for turn, candidate, candidates in rows],
            "left": [turn.utterance[max(0, item.evidence.start - 32) : item.evidence.start] for turn, item, _ in rows],
            "right": [turn.utterance[item.evidence.end : item.evidence.end + 32] for turn, item, _ in rows],
            "flags": [
                turn_flags(turn, include_history=history) | {f"kind={item.kind.value}": "1"} for turn, item, _ in rows
            ],
        }
        return self._matrix("candidate", columns, fit=fit)

    def _matrix(self, prefix: str, columns: dict[str, list[Any]], *, fit: bool) -> Any:
        blocks = []
        for name, values in columns.items():
            key = f"{prefix}:{name}"
            if not fit and key not in self.vectorizers:
                continue
            if fit:
                if not any(values):  # for example no history anywhere in a tiny training set
                    continue
                rare = 1 if len(values) < 1000 else 2  # n-grams seen once only slow down a large fit
                self.vectorizers[key] = (
                    DictVectorizer(dtype=np.float32)
                    if name == "flags"
                    else TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(2, 5), min_df=rare, sublinear_tf=True, dtype=np.float32
                    )
                    if name in ("chars", "left", "right")
                    else TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=rare,
                        sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b",
                        dtype=np.float32,
                    )
                )
                blocks.append(self.vectorizers[key].fit_transform(values))
            else:
                blocks.append(self.vectorizers[key].transform(values))
        return hstack(blocks, format="csr")

    def _fit_head(
        self, name: str, matrix: Any, labels: list[Any], validation_matrix: Any, validation_labels: list[Any]
    ) -> _Head[Any]:
        distinct = tuple(sorted(set(labels), key=str))
        if len(distinct) == 1:
            result = _Head(distinct, distinct[0], None, None)
            self.heads[name] = result
            return result
        best: tuple[float, float, LogisticRegression] | None = None
        estimator = LogisticRegression(
            class_weight=self.config.class_weight,
            max_iter=self.config.max_iter,
            random_state=self.config.random_state,
            solver="lbfgs",
            warm_start=True,  # from strong to weak regularisation, each fit starts at the previous solution
        )
        for c_value in sorted(self.config.c_values):
            estimator.set_params(alpha=1.0 / c_value)
            estimator.fit(matrix, labels)
            score = (
                float(np.mean(estimator.predict(validation_matrix) == np.asarray(validation_labels)))
                if validation_labels
                else 0.0
            )
            if best is None or score > best[0]:
                best = (score, c_value, copy.deepcopy(estimator))
        assert best is not None
        result = _Head(distinct, None, best[2], best[1])
        self.heads[name] = result
        return result

    def fit(
        self,
        train: list[TrainingExample] | tuple[TrainingExample, ...],
        validation: list[TrainingExample] | tuple[TrainingExample, ...],
        config: LinearConfig | None = None,
        *,
        model_id: str = "linear",
        predict_without_history: bool = False,
    ) -> LinearPredictor:
        if not train:
            raise ValueError("training data must not be empty")
        self.config = config or LinearConfig()
        if not self.config.c_values or any(value <= 0 for value in self.config.c_values):
            raise ValueError("c_values must contain positive values")
        self.model_id = model_id
        self.without_history = predict_without_history
        train_candidates = [generate_candidates(item.turn) for item in train]
        validation_candidates = [generate_candidates(item.turn) for item in validation]
        train_matrix = self._turn_matrix([item.turn for item in train], train_candidates, fit=True)
        validation_matrix = (
            self._turn_matrix([item.turn for item in validation], validation_candidates, fit=False)
            if validation
            else train_matrix[:0]
        )

        intent_labels = [item.gold.intent for item in train]
        decision_labels = [item.gold.decision for item in train]
        validation_intents = [item.gold.intent for item in validation]
        validation_decisions = [item.gold.decision for item in validation]
        self._fit_head("intent", train_matrix, intent_labels, validation_matrix, validation_intents)
        self._fit_head("decision", train_matrix, decision_labels, validation_matrix, validation_decisions)
        for slot in Slot:
            slot_ops = [change.operation if (change := item.gold.change(slot)) else SlotOp.KEEP for item in train]
            val_ops = [change.operation if (change := item.gold.change(slot)) else SlotOp.KEEP for item in validation]
            self._fit_head(f"slot_op:{slot.value}", train_matrix, slot_ops, validation_matrix, val_ops)
        nonstop_labels = [
            change.modality or Modality.SOFT if (change := item.gold.change(Slot.NONSTOP)) else Modality.SOFT
            for item in train
        ]
        val_nonstop = [
            change.modality or Modality.SOFT if (change := item.gold.change(Slot.NONSTOP)) else Modality.SOFT
            for item in validation
        ]
        self._fit_head("nonstop_modality", train_matrix, nonstop_labels, validation_matrix, val_nonstop)

        train_rows: list[tuple[TurnInput, Candidate, tuple[Candidate, ...]]] = []
        validation_rows: list[tuple[TurnInput, Candidate, tuple[Candidate, ...]]] = []
        targets: dict[str, list[Any]] = {"role": [], "comparison": [], "basis": []}
        validation_targets: dict[str, list[Any]] = {"role": [], "comparison": [], "basis": []}
        row_indexes: dict[str, list[int]] = {"role": [], "comparison": [], "basis": []}
        validation_indexes: dict[str, list[int]] = {"role": [], "comparison": [], "basis": []}

        def collect(
            examples: list[TrainingExample] | tuple[TrainingExample, ...],
            candidate_sets: list[tuple[Candidate, ...]],
            rows: list[tuple[TurnInput, Candidate, tuple[Candidate, ...]]],
            label_map: dict[str, list[Any]],
            index_map: dict[str, list[int]],
        ) -> None:
            for example, candidates in zip(examples, candidate_sets, strict=True):
                if len(example.candidate_roles) != len(candidates):
                    raise ValueError("candidate_roles must align with generated candidates")
                if example.candidate_comparisons and len(example.candidate_comparisons) != len(candidates):
                    raise ValueError("candidate_comparisons must align with generated candidates")
                if example.candidate_bases and len(example.candidate_bases) != len(candidates):
                    raise ValueError("candidate_bases must align with generated candidates")
                for index, candidate in enumerate(candidates):
                    row_index = len(rows)
                    rows.append((example.turn, candidate, candidates))
                    role = example.candidate_roles[index]
                    if role not in ROLES_BY_KIND[candidate.kind]:
                        raise ValueError(f"illegal role {role} for {candidate.kind}")
                    index_map["role"].append(row_index)
                    label_map["role"].append(role)
                    if candidate.kind is CandidateKind.TIME and example.candidate_comparisons:
                        index_map["comparison"].append(row_index)
                        label_map["comparison"].append(example.candidate_comparisons[index] or Comparison.INCLUSIVE)
                    if (
                        candidate.kind is CandidateKind.AMOUNT
                        and example.candidate_bases
                        and example.candidate_bases[index] is not None
                    ):
                        index_map["basis"].append(row_index)
                        label_map["basis"].append(example.candidate_bases[index])

        collect(train, train_candidates, train_rows, targets, row_indexes)
        collect(validation, validation_candidates, validation_rows, validation_targets, validation_indexes)
        candidate_matrix = self._candidate_matrix(train_rows, fit=True) if train_rows else None
        validation_matrix_candidates = self._candidate_matrix(validation_rows, fit=False) if validation_rows else None
        if candidate_matrix is not None:
            # Separate role heads ensure illegal roles never enter a candidate's probability map.
            for kind in CandidateKind:
                train_idx = [i for i in row_indexes["role"] if train_rows[i][1].kind is kind]
                valid_idx = [i for i in validation_indexes["role"] if validation_rows[i][1].kind is kind]
                if train_idx:
                    self._fit_head(
                        f"role:{kind.value}",
                        candidate_matrix[train_idx],
                        [targets["role"][i] for i in train_idx],
                        validation_matrix_candidates[valid_idx]
                        if valid_idx and validation_matrix_candidates is not None
                        else candidate_matrix[train_idx],
                        [validation_targets["role"][i] for i in valid_idx]
                        if valid_idx
                        else [targets["role"][i] for i in train_idx],
                    )
            for key in ("comparison", "basis"):
                idx = row_indexes[key]
                val_idx = validation_indexes[key]
                if idx:
                    self._fit_head(
                        key,
                        candidate_matrix[idx],
                        targets[key],
                        validation_matrix_candidates[val_idx]
                        if val_idx and validation_matrix_candidates is not None
                        else candidate_matrix[idx],
                        validation_targets[key] if val_idx else targets[key],
                    )
        self.feature_counts = {name: len(item.vocabulary_) for name, item in self.vectorizers.items()}
        return self

    def _head_scores(self, key: str, matrix: Any, values: tuple[Any, ...] | list[Any]) -> list[dict[Any, float]]:
        head = self.heads.get(key)
        if head is None:
            return [{} for _ in values]
        if head.constant is not None:
            return [{head.constant: 1.0} for _ in values]
        assert head.estimator is not None
        predictions = head.estimator.predict_proba(matrix)
        label_by_text = {str(label): label for label in head.labels}
        return [
            {label_by_text[str(label)]: float(row[position]) for position, label in enumerate(head.estimator.classes_)}
            for row in predictions
        ]

    def predict(self, turn: TurnInput) -> Prediction:
        return self.predict_many([turn])[0]

    def predict_many(self, turns: list[TurnInput] | tuple[TurnInput, ...]) -> list[Prediction]:
        if not self.heads:
            raise RuntimeError("predictor has not been fitted")
        candidate_sets = [generate_candidates(turn) for turn in turns]
        matrix = self._turn_matrix(list(turns), candidate_sets, fit=False)
        intent = self._head_scores("intent", matrix, turns)
        decision = self._head_scores("decision", matrix, turns)
        ops = {slot: self._head_scores(f"slot_op:{slot.value}", matrix, turns) for slot in Slot}
        modalities = self._head_scores("nonstop_modality", matrix, turns)
        output: list[Prediction] = []
        for row, (turn, candidates) in enumerate(zip(turns, candidate_sets, strict=True)):
            candidate_rows = [(turn, candidate, candidates) for candidate in candidates]
            candidate_matrix = (
                self._candidate_matrix(candidate_rows, fit=False)
                if candidate_rows and "candidate:words" in self.vectorizers
                else None
            )
            candidate_heads: list[CandidateHeads] = []
            for i, candidate in enumerate(candidates):
                scores = self._head_scores(
                    f"role:{candidate.kind.value}",
                    candidate_matrix[i] if candidate_matrix is not None else matrix[:1],
                    [candidate],
                )[0]
                scores = {role: scores.get(role, 0.0) for role in Role if role in ROLES_BY_KIND[candidate.kind]}
                comparison = (
                    self._head_scores(
                        "comparison", candidate_matrix[i] if candidate_matrix is not None else matrix[:1], [candidate]
                    )[0]
                    if candidate.kind is CandidateKind.TIME
                    else {}
                )
                basis = (
                    self._head_scores(
                        "basis", candidate_matrix[i] if candidate_matrix is not None else matrix[:1], [candidate]
                    )[0]
                    if candidate.kind is CandidateKind.AMOUNT
                    else {}
                )
                candidate_heads.append(CandidateHeads(role=scores, comparison=comparison, basis=basis))
            heads = HeadOutputs(
                intent=intent[row],
                decision=decision[row],
                slot_ops={slot: ops[slot][row] for slot in Slot},
                nonstop_modality=modalities[row],
                candidates=tuple(candidate_heads),
            )
            changeset = decode(turn, candidates, heads)
            output.append(
                Prediction(changeset=changeset, candidates=candidates, heads=heads, confidence=raw_confidence(heads))
            )
        return output

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        model_path = path / "model.joblib"
        joblib.dump(self, model_path, compress=3)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        metadata = {
            "model_id": self.model_id,
            "files": {model_path.name: digest},
            "label_maps": {name: [str(label) for label in head.labels] for name, head in self.heads.items()},
            "constant_heads": {
                name: str(head.constant) for name, head in self.heads.items() if head.constant is not None
            },
            "selected_c": {name: head.selected_c for name, head in self.heads.items()},
            "feature_counts": self.feature_counts,
            "parameter_count": sum(
                int(head.estimator.coef_.size + head.estimator.intercept_.size)
                for head in self.heads.values()
                if head.estimator is not None
            ),
            "config": asdict(self.config),
            "history_ablation": self.without_history,
        }
        (path / "weights.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> LinearPredictor:
        path = Path(directory)
        metadata = json.loads((path / "weights.json").read_text(encoding="utf-8"))
        for filename, expected in metadata["files"].items():
            actual = hashlib.sha256((path / filename).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"checksum mismatch for {filename}")
        loaded = joblib.load(path / "model.joblib")
        if not isinstance(loaded, cls):
            raise ValueError("saved object is not a LinearPredictor")
        return loaded
