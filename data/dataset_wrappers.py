from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import Dataset


def _clone_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, (tuple, list)):
        cloned = [_clone_tree(item) for item in value]
        return type(value)(cloned)
    if isinstance(value, dict):
        return {key: _clone_tree(item) for key, item in value.items()}
    return value


class OverfitSingleSampleDataset(Dataset[Any]):
    """
    Dataset wrapper that repeats a single example.

    Intended for "overfit a single sample" debugging runs. The underlying sample
    is cached by default to ensure the returned tensors stay fixed even if the
    base dataset is stochastic.
    """

    def __init__(
        self,
        dataset: Dataset[Any],
        *,
        index: int = 0,
        length: int = 100_000,
        cache: bool = True,
        clone: bool = True,
    ) -> None:
        if length <= 0:
            raise ValueError("length must be positive.")
        self.dataset = dataset
        self.index = int(index)
        self.length = int(length)
        self.cache = bool(cache)
        self.clone = bool(clone)
        self._cached: Any | None = None
        if self.cache:
            self._cached = dataset[self.index]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return self.length

    def __getitem__(self, idx: int) -> Any:
        sample = self._cached if self.cache else self.dataset[self.index]
        if self.clone:
            return _clone_tree(sample)
        return sample
