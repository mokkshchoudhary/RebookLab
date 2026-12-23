"""Compact multi-head contextual encoder. No data or training dependencies live here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from rebooklab.contracts.dialogue import Slot
from rebooklab.models.encoding import EncodedTurn


@dataclass(frozen=True)
class NetworkConfig:
    vocab_size: int
    char_vocab_size: int
    intent_count: int
    decision_count: int
    op_count: int
    modality_count: int
    role_count: int
    comparison_count: int
    basis_count: int
    word_dim: int = 96
    char_dim: int = 24
    char_channels: int = 32
    hidden: int = 128
    dropout: float = 0.2
    max_chars: int = 16
    slot_count: int = len(Slot)

    def to_dict(self) -> dict[str, int | float]:
        return self.__dict__.copy()


class CompactDialogueNet(nn.Module):
    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        self.config = config
        self.word = nn.Embedding(config.vocab_size, config.word_dim, padding_idx=0)
        self.char = nn.Embedding(config.char_vocab_size, config.char_dim, padding_idx=0)
        self.char_conv = nn.Conv1d(config.char_dim, config.char_channels, kernel_size=3, padding=1)
        self.segment = nn.Embedding(6, 12, padding_idx=0)
        feature_dim = config.word_dim + config.char_channels + 12
        self.dropout = nn.Dropout(config.dropout)
        self.gru = nn.GRU(feature_dim, config.hidden, batch_first=True, bidirectional=True)
        dim = config.hidden * 2
        self.attention = nn.Linear(dim, 1)
        self.intent = nn.Linear(dim, config.intent_count)
        self.decision = nn.Linear(dim, config.decision_count)
        self.operations = nn.Linear(dim, config.slot_count * config.op_count)
        self.modality = nn.Linear(dim, config.modality_count)
        self.kind = nn.Embedding(5, 12)
        self.candidate_attention = nn.Linear(dim, 1)
        cand_dim = dim * 5 + 12
        self.role = nn.Linear(cand_dim, config.role_count)
        self.comparison = nn.Linear(cand_dim, config.comparison_count)
        self.basis = nn.Linear(cand_dim, config.basis_count)

    def forward(
        self,
        words: Tensor,
        chars: Tensor,
        segments: Tensor,
        lengths: Tensor,
        cand_spans: Tensor,
        cand_kinds: Tensor,
        cand_mask: Tensor,
    ) -> dict[str, Tensor]:
        batch, steps = words.shape
        char_embed = self.char(chars)
        char_embed = char_embed.reshape(batch * steps, chars.shape[-1], self.config.char_dim).transpose(1, 2)
        char_activations = torch.relu(self.char_conv(char_embed))
        char_lengths = chars.ne(0).sum(dim=-1).reshape(batch * steps)
        char_positions = torch.arange(chars.shape[-1], device=chars.device)[None, :]
        char_mask = char_positions < char_lengths[:, None]
        char_activations = char_activations.masked_fill(~char_mask[:, None, :], 0.0)
        char_features = char_activations.amax(dim=2).reshape(batch, steps, -1)
        features = self.dropout(torch.cat((self.word(words), char_features, self.segment(segments)), dim=-1))
        packed = nn.utils.rnn.pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        states, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=steps)
        token_mask = torch.arange(steps, device=words.device)[None, :] < lengths[:, None]
        attention_logits = self.attention(states).squeeze(-1)
        segment_vectors = []
        segment_present = []
        for segment_id in range(1, 6):
            segment_mask = token_mask & (segments == segment_id)
            segment_weights = attention_logits.masked_fill(~segment_mask, -1e4).softmax(dim=1)
            segment_weights = segment_weights * segment_mask.to(segment_weights.dtype)
            segment_weights = segment_weights / segment_weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
            segment_vectors.append(torch.sum(states * segment_weights.unsqueeze(-1), dim=1))
            segment_present.append(segment_mask.any(dim=1))
        pooled_segments = torch.stack(segment_vectors, dim=1)
        present = torch.stack(segment_present, dim=1).to(states.dtype)
        dialogue = torch.sum(pooled_segments * present.unsqueeze(-1), dim=1) / present.sum(dim=1, keepdim=True).clamp(
            min=1
        )
        ops = self.operations(dialogue).reshape(batch, self.config.slot_count, self.config.op_count)
        result = {
            "intent": self.intent(dialogue),
            "decision": self.decision(dialogue),
            "operations": ops,
            "modality": self.modality(dialogue),
            "dialogue": dialogue,
        }
        if cand_spans.shape[1] == 0:
            result.update(
                {
                    "role": states.new_zeros((batch, 0, self.config.role_count)),
                    "comparison": states.new_zeros((batch, 0, self.config.comparison_count)),
                    "basis": states.new_zeros((batch, 0, self.config.basis_count)),
                }
            )
            return result
        start = cand_spans[..., 0].clamp(min=0, max=steps - 1)
        end = cand_spans[..., 1].clamp(min=1, max=steps)
        bidx = torch.arange(batch, device=words.device)[:, None]
        first = states[bidx, start]
        last = states[bidx, (end - 1).clamp(min=0)]
        positions = torch.arange(steps, device=words.device)[None, None, :]
        local_mask = (
            (positions >= (start - 6).clamp(min=0).unsqueeze(-1))
            & (positions < (end + 6).clamp(max=steps).unsqueeze(-1))
            & token_mask[:, None, :]
        )
        local_scores = self.candidate_attention(states).squeeze(-1)[:, None, :].expand(-1, cand_spans.shape[1], -1)
        local_scores = local_scores.masked_fill(~local_mask, -1e4).softmax(dim=-1)
        local = torch.bmm(local_scores, states)
        mean_mask = ((positions >= start.unsqueeze(-1)) & (positions < end.unsqueeze(-1)) & token_mask[:, None, :]).to(
            states.dtype
        )
        mean = torch.bmm(mean_mask, states) / mean_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        kinds = self.kind(cand_kinds.clamp(min=0, max=4))
        expanded = dialogue[:, None, :].expand(-1, cand_spans.shape[1], -1)
        cand = torch.cat((first, last, mean, local, kinds, expanded), dim=-1)
        mask = cand_mask.unsqueeze(-1).to(cand.dtype)
        result.update(
            {
                "role": self.role(cand) * mask,
                "comparison": self.comparison(cand) * mask,
                "basis": self.basis(cand) * mask,
            }
        )
        return result


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def collate(
    items: list[EncodedTurn], device: torch.device | str = "cpu", char_width: int | None = None
) -> tuple[Tensor, ...]:
    """Pad encoded turns and candidate spans. Arrays are filled on the CPU and moved once."""
    if not items:
        raise ValueError("cannot collate an empty batch")
    batch, steps = len(items), max(len(item.tokens) for item in items)
    max_candidates = max(len(item.candidates) for item in items)
    char_width = char_width or max((len(chars) for item in items for chars in item.chars), default=1)
    words = np.zeros((batch, steps), dtype=np.int64)
    chars = np.zeros((batch, steps, char_width), dtype=np.int64)
    segments = np.zeros((batch, steps), dtype=np.int64)
    spans = np.full((batch, max_candidates, 2), -1, dtype=np.int64)
    kinds = np.zeros((batch, max_candidates), dtype=np.int64)
    mask = np.zeros((batch, max_candidates), dtype=np.bool_)
    for row, item in enumerate(items):
        words[row, : len(item.tokens)] = item.tokens
        segments[row, : len(item.tokens)] = item.segments
        for column, values in enumerate(item.chars):
            chars[row, column, : len(values)] = values
        for column, candidate in enumerate(item.candidates):
            spans[row, column] = candidate.start, candidate.end
            kinds[row, column] = candidate.kind
            mask[row, column] = candidate.start >= 0
    lengths = np.array([len(item.tokens) for item in items], dtype=np.int64)
    arrays = (words, chars, segments, lengths, spans, kinds, mask)
    return tuple(torch.from_numpy(array).to(device) for array in arrays)
