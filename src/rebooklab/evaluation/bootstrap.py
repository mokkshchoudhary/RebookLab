"""Cluster bootstrap over whole scenario groups, so that siblings and paraphrases never count as separate trials."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

MIN_GROUPS = 20  # below this a slice is reported but flagged as too small for a conclusion

Interval = tuple[float | None, float | None]


class GroupBootstrap:
    """Resampled weights for a fixed list of groups. Sharing one instance keeps comparisons paired."""

    def __init__(self, groups: Iterable[str], samples: int = 2000, seed: int = 17) -> None:
        self.index = {group: i for i, group in enumerate(sorted(set(groups)))}
        size = len(self.index)
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(size, np.full(size, 1 / size), size=samples) if size else np.zeros((samples, 0))
        self.weights: NDArray[np.float32] = counts.astype(np.float32)

    def ratio(self, groups: list[str], numerators: list[float], denominators: list[float]) -> Interval:
        """95 percent percentile interval for sum(numerators) / sum(denominators)."""
        top, bottom = self._totals(groups, numerators), self._totals(groups, denominators)
        usable = bottom > 0
        return _percentiles(top[usable] / bottom[usable])

    def difference(self, groups: list[str], deltas: list[float]) -> Interval:
        """The same for the mean of per-case differences between two models on the same cases."""
        return self.ratio(groups, deltas, [1.0] * len(deltas))

    def macro_f1(self, groups: list[str], gold: list[str], predicted: list[str]) -> Interval:
        if not gold:
            return None, None
        labels = {label: i for i, label in enumerate(sorted(set(gold) | set(predicted)))}
        counts = np.zeros((3, len(self.index), len(labels)), dtype=np.float32)  # true, false positive, false negative
        for group, actual, guess in zip(groups, gold, predicted, strict=True):
            row = self.index[group]
            if actual == guess:
                counts[0, row, labels[actual]] += 1
            else:
                counts[1, row, labels[guess]] += 1
                counts[2, row, labels[actual]] += 1
        hit, wrong, missed = (self.weights @ table for table in counts)
        seen = 2 * hit + wrong + missed
        f1 = np.divide(2 * hit, seen, out=np.zeros_like(hit), where=seen > 0)
        # A label that a resample does not contain is left out of that resample's average.
        return _percentiles(f1.sum(axis=1) / np.maximum((seen > 0).sum(axis=1), 1))

    def _totals(self, groups: list[str], values: list[float]) -> NDArray[np.float32]:
        per_group = np.zeros(len(self.index), dtype=np.float32)
        np.add.at(per_group, [self.index[group] for group in groups], np.asarray(values, dtype=np.float32))
        result: NDArray[np.float32] = self.weights @ per_group
        return result


def _percentiles(draws: NDArray[np.float32]) -> Interval:
    if not draws.size:
        return None, None
    low, high = np.quantile(draws, (0.025, 0.975))
    return float(low), float(high)
