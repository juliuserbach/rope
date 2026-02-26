from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
import pandas as pd

_DEFAULT_DATA_ROOT = (
    Path(__file__).resolve().parent
    / "data"
    / "sudoku_data"
    / "datasets"
    / "mnist_sudoku"
)


@dataclass(frozen=True)
class SimpleSudokuSample:
    image: torch.Tensor
    digits: torch.Tensor


class SimpleMnistSudokuDataset(Dataset[SimpleSudokuSample]):
    """Minimal dataset that stitches 9x9 MNIST sudokus on the fly."""

    def __init__(
        self,
        data_root: str | Path | None = None,
        split: str = "train",
        test_size: int = 10_000,
        givens_range: Sequence[int] | None = (0, 81),
        deterministic_eval: bool = True,
        mnist_resize: int = 28,
        seed: int = 0,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        data_root = Path(data_root) if data_root is not None else _DEFAULT_DATA_ROOT
        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        self.data_root = data_root
        self.split = split
        self.test_size = test_size
        self.givens_range = tuple(givens_range) if givens_range is not None else None
        self.deterministic_eval = deterministic_eval
        self.seed = seed
        self.transform = transform

        sudokus = np.load(self.data_root / "sudokus.npy")
        if split == "train":
            sudokus = sudokus[:-test_size] if test_size else sudokus
        else:
            sudokus = sudokus[-test_size:]
        self.sudokus = torch.from_numpy(sudokus.astype(np.int64))
        # prepare MNIST digits and optionally resize them
        mnist = MNIST(root=self.data_root, train=True, download=True)
        digits = mnist.data.unsqueeze(1).float()
        if mnist_resize != 28:
            digits = F.interpolate(
                digits,
                size=(mnist_resize, mnist_resize),
                mode="bilinear",
                align_corners=False,
            )
        digits = digits.squeeze(1)
        self.digits_by_label = self.get_chosen_mnist_images(digits, mnist.targets)
        self.grid_shape = (9, 9)
        self.tile_size = (mnist_resize, mnist_resize)
        self.cell_count = self.grid_shape[0] * self.grid_shape[1]

    def get_chosen_mnist_images(self, digits, labels) -> torch.Tensor:


            top_images_df = pd.read_csv(self.data_root / "top_5000_values.csv")

            digits_by_label = []
            for target_label in range(10):  # 0-9
                selected_indices_df = top_images_df[top_images_df.label == target_label]
                
                selected_indices_df.sort_values(by="confidence", ascending=False, inplace=True)
                selected_indices_df = selected_indices_df

                selected_indices = selected_indices_df["image_index"].values

                all_label_images = digits[labels == target_label]
                selected_images = all_label_images[selected_indices]

                # assert len(selected_images) == self.cfg.top_n
                digits_by_label.append(selected_images)

            return digits_by_label

    def __len__(self) -> int:
        return len(self.sudokus)

    def _rng_for_index(self, idx: int) -> np.random.Generator:
        if self.split == "test" and self.deterministic_eval:
            return np.random.default_rng(self.seed + idx)
        return np.random.default_rng()

    def _sample_digit(self, digit: int, rng: np.random.Generator) -> torch.Tensor:
        bucket = self.digits_by_label[digit]
        choice = int(rng.integers(0, len(bucket)))
        return bucket[choice]

    def _sample_givens_mask(self, rng: np.random.Generator) -> torch.Tensor | None:
        if self.givens_range is None:
            return None
        low, high = self.givens_range
        if high < low:
            raise ValueError(f"Invalid givens_range: {self.givens_range}")
        num_givens = int(rng.integers(low, high + 1)) if high > low else int(low)
        num_givens = max(min(num_givens, self.cell_count), 0)
        mask_flat = torch.zeros(self.cell_count, dtype=torch.bool)
        if num_givens:
            chosen = rng.choice(self.cell_count, size=num_givens, replace=False)
            mask_flat[torch.from_numpy(chosen).long()] = True
        return mask_flat.view(*self.grid_shape)

    def __getitem__(self, idx: int) -> SimpleSudokuSample:
        grid = self.sudokus[idx % len(self.sudokus)]
        rng = self._rng_for_index(idx)

        tiles: list[torch.Tensor] = [
            self._sample_digit(int(digit.item()), rng) for digit in grid.view(-1)
        ]
        tiles_tensor = torch.stack(tiles).float() 
        tiles_tensor = tiles_tensor.view(
            self.grid_shape[0], self.grid_shape[1], *self.tile_size
        )
        # Arrange tiles into a single (1, H, W) tensor
        image = (
            tiles_tensor.permute(0, 2, 1, 3)
            .reshape(1, self.grid_shape[0] * self.tile_size[0], -1)
            .contiguous()
        )
        image = (image / 255.0).mul(2.0).sub_(1.0)
        if self.transform is not None:
            image = self.transform(image)

        givens_mask = self._sample_givens_mask(rng)
        return image, grid
