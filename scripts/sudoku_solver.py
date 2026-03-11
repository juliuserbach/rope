"""Utility functions for solving and generating standard 9x9 Sudoku puzzles.

This module exposes two high level entry points:

```
solve_puzzle(puzzle: str | Grid) -> Grid
    Solve a Sudoku puzzle defined as an 81 character string or a 9x9 grid.

generate_puzzle(difficulty: str = "medium", clues: int | None = None,
                max_attempts: int = 1000) -> tuple[Grid, Grid]
    Create a puzzle/solution pair while ensuring the puzzle has a unique
    solution by repeatedly removing digits from a fully solved grid.
```

Both functions rely on the same backtracking search that uses a simple heuristic:
fill the cell with the fewest available candidates next. The generator calls the
solver twice – first to produce a random, fully solved board and then repeatedly
to make sure the puzzle remains uniquely solvable after removing clues.

The file can also be executed as a small CLI program:

```
python scripts/sudoku_solver.py --puzzle "..53.7...."  # solve an input puzzle
python scripts/sudoku_solver.py --generate hard --seed 0 --show-solution
```

If you want to inspect how hard a puzzle was for the search, create a
``SolveStats`` instance and pass it to ``solve_grid`` or ``solve_puzzle``. For
puzzle generation you can optionally pull fully solved boards from the provided
numpy dataset in ``data/sudoku_data/datasets/mnist_sudoku/sudokus.npy`` instead
of sampling them procedurally.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import sys

import numpy as np

Grid = List[List[int]]
GRID_SIZE = 9
BOX_SIZE = 3
DIGITS = tuple(range(1, GRID_SIZE + 1))
DEFAULT_DATASET_PATH = Path("data/sudoku_data/datasets/mnist_sudoku/sudokus.npy")


@dataclass
class Cell:
    row: int
    col: int
    candidates: Sequence[int]


@dataclass
class SolveStats:
    """Bookkeeping information collected while solving a puzzle."""

    max_guess_depth: int = 0  # highest number of nested speculative guesses
    assignments: int = 0  # total value assignments attempted
    backtracks: int = 0  # how many times the solver rewound to a previous guess


def copy_grid(grid: Grid) -> Grid:
    return [row[:] for row in grid]


def parse_puzzle(text: str) -> Grid:
    """Parse a Sudoku puzzle definition into a numeric 9x9 grid."""
    digits: list[int] = []
    for char in text.strip():
        if char in {".", "0", "_"}:
            digits.append(0)
        elif char.isdigit():
            digits.append(int(char))
        elif char.isspace():
            continue
        else:
            raise ValueError(f"Unexpected character in puzzle description: {char!r}")
    if len(digits) != GRID_SIZE * GRID_SIZE:
        raise ValueError(
            "A puzzle needs exactly 81 characters (digits or '.' for blanks)."
        )
    grid = [digits[i : i + GRID_SIZE] for i in range(0, len(digits), GRID_SIZE)]
    if not is_valid_grid(grid):
        raise ValueError("Puzzle contains conflicting digits.")
    return grid


def load_filled_grids(path: Path = DEFAULT_DATASET_PATH, *, mmap: bool = True) -> np.ndarray:
    """Load a dataset of solved Sudoku boards stored as a numpy array."""
    if not path.exists():
        raise FileNotFoundError(path)
    mode = "r" if mmap else None
    array = np.load(path, mmap_mode=mode)
    if array.ndim != 3 or array.shape[1:] != (GRID_SIZE, GRID_SIZE):
        raise ValueError(
            f"Expected dataset with shape (N, 9, 9); got {array.shape} from {path}"
        )
    return array


def _maybe_load_dataset(path: Optional[Path]) -> Optional[np.ndarray]:
    """Try to load a dataset, falling back to None on failure."""
    if path is None:
        return None
    try:
        return load_filled_grids(path)
    except (OSError, ValueError, EOFError) as exc:
        print(f"[sudoku_solver] Warning: failed to load dataset {path}: {exc}", file=sys.stderr)
        return None


def _grid_from_numpy(board: np.ndarray) -> Grid:
    """Convert a numpy 9x9 array into the Grid type."""
    return [[int(cell) for cell in row] for row in board.tolist()]


def sample_solution_from_dataset(dataset: np.ndarray) -> Grid:
    """Return a random solved board from a dataset."""
    if len(dataset) == 0:
        raise ValueError("Dataset is empty, cannot sample a board.")
    idx = random.randrange(len(dataset))
    board = dataset[idx]
    return _grid_from_numpy(board)


def grid_to_line(grid: Grid) -> str:
    """Return the board as an 81 character string."""
    return "".join(str(value or ".") for row in grid for value in row)


def grid_to_pretty_string(grid: Grid) -> str:
    """Return a nice representation that mirrors standard Sudoku layouts."""
    sections: list[str] = []
    horizontal = "+".join(["-" * (BOX_SIZE * 2 + BOX_SIZE - 1)] * BOX_SIZE)
    for r, row in enumerate(grid):
        pieces: list[str] = []
        for c, value in enumerate(row):
            char = str(value) if value else "."
            pieces.append(char)
            if (c + 1) % BOX_SIZE == 0 and c + 1 < GRID_SIZE:
                pieces.append("|")
            else:
                pieces.append(" ")
        sections.append("".join(pieces).rstrip())
        if (r + 1) % BOX_SIZE == 0 and r + 1 < GRID_SIZE:
            sections.append(horizontal)
    return "\n".join(sections)


def is_valid_grid(grid: Grid) -> bool:
    """Return True if the given grid has no row/column/box conflicts."""
    def no_duplicates(values: Iterable[int]) -> bool:
        seen: set[int] = set()
        for value in values:
            if value == 0:
                continue
            if value in seen:
                return False
            seen.add(value)
        return True

    for idx in range(GRID_SIZE):
        if not no_duplicates(grid[idx]):
            return False
        if not no_duplicates(grid[r][idx] for r in range(GRID_SIZE)):
            return False

    for row in range(0, GRID_SIZE, BOX_SIZE):
        for col in range(0, GRID_SIZE, BOX_SIZE):
            block = (
                grid[r][c]
                for r in range(row, row + BOX_SIZE)
                for c in range(col, col + BOX_SIZE)
            )
            if not no_duplicates(block):
                return False
    return True


def _row_values(grid: Grid, row: int) -> set[int]:
    return {value for value in grid[row] if value}


def _col_values(grid: Grid, col: int) -> set[int]:
    return {grid[row][col] for row in range(GRID_SIZE) if grid[row][col]}


def _box_values(grid: Grid, row: int, col: int) -> set[int]:
    start_row = row - row % BOX_SIZE
    start_col = col - col % BOX_SIZE
    values = set()
    for r in range(start_row, start_row + BOX_SIZE):
        for c in range(start_col, start_col + BOX_SIZE):
            value = grid[r][c]
            if value:
                values.add(value)
    return values


def _find_least_candidates_cell(grid: Grid) -> Optional[Cell]:
    best_cell: Optional[Cell] = None
    best_count = GRID_SIZE + 1
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if grid[row][col]:
                continue
            used = _row_values(grid, row) | _col_values(grid, col) | _box_values(
                grid, row, col
            )
            candidates = [value for value in DIGITS if value not in used]
            if not candidates:
                return Cell(row, col, [])
            if len(candidates) < best_count:
                best_count = len(candidates)
                best_cell = Cell(row, col, candidates)
                if best_count == 1:
                    return best_cell
    return best_cell


def solve_grid(
    grid: Grid, *, randomize: bool = False, stats: Optional[SolveStats] = None
) -> bool:
    """In-place solver. Returns True if a solution was found."""

    def _solve(guess_depth: int) -> bool:
        if stats:
            stats.max_guess_depth = max(stats.max_guess_depth, guess_depth)
        cell = _find_least_candidates_cell(grid)
        if cell is None:
            return True
        if not cell.candidates:
            if stats:
                stats.backtracks += 1
            return False
        values = list(cell.candidates)
        if randomize:
            random.shuffle(values)
        is_guess = len(values) > 1
        next_guess_depth = guess_depth + (1 if is_guess else 0)
        for value in values:
            grid[cell.row][cell.col] = value
            if stats:
                stats.assignments += 1
            if _solve(next_guess_depth):
                return True
            grid[cell.row][cell.col] = 0
        if stats:
            stats.backtracks += 1
        return False

    return _solve(0)


def solve_puzzle(puzzle: str | Grid, *, stats: Optional[SolveStats] = None) -> Grid:
    """Return a solved copy of the given puzzle."""
    grid = copy_grid(puzzle) if isinstance(puzzle, list) else parse_puzzle(puzzle)
    solved_grid = copy_grid(grid)
    if not solve_grid(solved_grid, randomize=False, stats=stats):
        raise ValueError("Puzzle has no valid solution.")
    return solved_grid


def _count_solutions(grid: Grid, limit: int) -> int:
    cell = _find_least_candidates_cell(grid)
    if cell is None:
        return 1
    if not cell.candidates:
        return 0
    total = 0
    for value in cell.candidates:
        grid[cell.row][cell.col] = value
        total += _count_solutions(grid, limit)
        if total >= limit:
            break
    grid[cell.row][cell.col] = 0
    return total


def count_solutions(grid: Grid, limit: int = 2) -> int:
    """Return how many solutions exist (early exit after hitting *limit*)."""
    grid_copy = copy_grid(grid)
    return _count_solutions(grid_copy, limit)


DIFFICULTY_TO_CLUES = {
    "easy": 36,
    "medium": 32,
    "hard": 28,
    "expert": 24,
}


def generate_puzzle(
    *,
    difficulty: str = "medium",
    clues: Optional[int] = None,
    max_attempts: int = 1000,
    dataset: Optional[np.ndarray] = None,
    dataset_path: Optional[Path] = None,
    gt_stats: Optional[SolveStats] = None,
) -> Tuple[Grid, Grid]:
    """Generate a Sudoku puzzle and its solution.

    Args:
        difficulty: Named difficulty level controlling how many clues remain.
        clues: Optional manual override for the number of clues.
        max_attempts: Number of removal attempts before we stop to avoid loops.
        dataset: Optional numpy array holding solved boards to sample from.
        dataset_path: Optional path that will be loaded lazily if dataset is None.
        gt_stats: Optional stats instance filled when we have to solve for a GT board
            (ignored when using a pre-computed dataset).

    Returns:
        (puzzle_grid, solution_grid)
    """

    if clues is None:
        if difficulty not in DIFFICULTY_TO_CLUES:
            raise ValueError(
                f"Unknown difficulty '{difficulty}'. Valid options: {sorted(DIFFICULTY_TO_CLUES)}"
            )
        clues = DIFFICULTY_TO_CLUES[difficulty]
    if not 17 <= clues <= GRID_SIZE * GRID_SIZE:
        raise ValueError("Clues must be between 17 (minimum for uniqueness) and 81.")

    dataset_array = dataset
    if dataset_array is None and dataset_path is not None:
        dataset_array = load_filled_grids(dataset_path)

    if dataset_array is not None:
        solution = sample_solution_from_dataset(dataset_array)
    else:
        base_grid: Grid = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        if not solve_grid(base_grid, randomize=True, stats=gt_stats):
            raise RuntimeError("Failed to generate a fully solved board.")
        solution = copy_grid(base_grid)
    puzzle = copy_grid(solution)

    cells = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
    random.shuffle(cells)
    attempts = 0
    filled = GRID_SIZE * GRID_SIZE
    while cells and filled > clues and attempts < max_attempts:
        row, col = cells.pop()
        backup = puzzle[row][col]
        puzzle[row][col] = 0
        attempts += 1
        if count_solutions(puzzle, limit=2) == 1:
            filled -= 1
        else:
            puzzle[row][col] = backup
    return puzzle, solution


def _load_puzzle_from_file(path: Path) -> Grid:
    text = path.read_text().strip()
    return parse_puzzle(text)


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--puzzle",
        type=str,
        help="81 character string, use '.' or '0' for blanks",
    )
    group.add_argument("--file", type=Path, help="Path to a text file with a puzzle string")
    group.add_argument(
        "--generate",
        choices=sorted(DIFFICULTY_TO_CLUES),
        help="Generate a puzzle at the provided difficulty",
    )
    parser.add_argument(
        "--clues",
        type=int,
        help="Override the number of clues when using --generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed the random generator for reproducible puzzles",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help=(
            "Path to a .npy file with solved Sudoku grids (default is "
            f"{DEFAULT_DATASET_PATH}). Only used together with --generate."
        ),
    )
    parser.add_argument(
        "--show-solution",
        action="store_true",
        help="Display the solved board after solving or generating",
    )

    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    if args.generate:
        dataset_path = args.dataset
        if dataset_path is None and DEFAULT_DATASET_PATH.exists():
            dataset_path = DEFAULT_DATASET_PATH
        dataset_array = _maybe_load_dataset(dataset_path)
        gt_stats = SolveStats()
        puzzle, solution = generate_puzzle(
            difficulty=args.generate,
            clues=args.clues,
            dataset=dataset_array,
            gt_stats=gt_stats,
        )
        print("Generated puzzle:\n")
        print(grid_to_pretty_string(puzzle))
        if args.show_solution:
            print("\nSolution:\n")
            print(grid_to_pretty_string(solution))
        if gt_stats.assignments > 0:
            print(
                "\nGT generation stats:\n"
                f"- Max guess depth: {gt_stats.max_guess_depth}\n"
                f"- Assignments tried: {gt_stats.assignments}\n"
                f"- Backtracks: {gt_stats.backtracks}"
            )
        return

    grid = parse_puzzle(args.puzzle) if args.puzzle else _load_puzzle_from_file(args.file)
    solved = copy_grid(grid)
    stats = SolveStats()
    solved_exists = solve_grid(solved, stats=stats)
    if not solved_exists:
        raise SystemExit("Puzzle has no solution.")

    print("Input puzzle:\n")
    print(grid_to_pretty_string(grid))
    print("\nSolution:\n")
    print(grid_to_pretty_string(solved))
    print(
        "\nSolver stats:\n"
        f"- Max guess depth: {stats.max_guess_depth}\n"
        f"- Assignments tried: {stats.assignments}\n"
        f"- Backtracks: {stats.backtracks}"
    )
    if args.show_solution:
        print("\nLinear format:\n")
        print(grid_to_line(solved))


if __name__ == "__main__":
    _cli()
