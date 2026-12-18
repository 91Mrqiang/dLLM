"""Sudoku parsing, legality checks and exact reward."""

from __future__ import annotations

from collections.abc import Sequence

SIZE = 9
EMPTY = 0


def parse_grid(text: str) -> list[list[int]]:
    digits = [int(char) for char in text if "0" <= char <= "9"]
    if len(digits) != SIZE * SIZE:
        raise ValueError(f"Expected {SIZE * SIZE} digits, got {len(digits)}")
    return [digits[row * SIZE : (row + 1) * SIZE] for row in range(SIZE)]


def is_complete(grid: Sequence[Sequence[int]]) -> bool:
    return len(grid) == SIZE and all(
        len(row) == SIZE and all(1 <= int(value) <= SIZE for value in row) for row in grid
    )


def is_valid_solution(grid: Sequence[Sequence[int]]) -> bool:
    if not is_complete(grid):
        return False
    expected = set(range(1, SIZE + 1))
    if any(set(row) != expected for row in grid):
        return False
    if any({grid[row][col] for row in range(SIZE)} != expected for col in range(SIZE)):
        return False
    for box_row in range(0, SIZE, 3):
        for box_col in range(0, SIZE, 3):
            values = {
                grid[row][col]
                for row in range(box_row, box_row + 3)
                for col in range(box_col, box_col + 3)
            }
            if values != expected:
                return False
    return True


def matches_solution(grid: Sequence[Sequence[int]], solution: Sequence[Sequence[int]]) -> bool:
    return all(a == b for row_a, row_b in zip(grid, solution) for a, b in zip(row_a, row_b))


def sudoku_reward(response: str, solution: Sequence[Sequence[int]]) -> float:
    try:
        grid = parse_grid(response)
    except ValueError:
        return 0.0
    return float(is_valid_solution(grid) and matches_solution(grid, solution))
