"""Deterministic, task-balanced mixture used by each post-training round."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")
TASK_ORDER = ("gsm8k", "math500", "countdown", "sudoku")


@dataclass(frozen=True)
class MixtureItem:
    task: str
    source_index: int
    payload: Any


def _stable_seed(seed: int, round_index: int, task: str) -> int:
    digest = hashlib.sha256(f"{seed}:{round_index}:{task}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def build_balanced_mixture(
    pools: Mapping[str, Sequence[T]],
    samples_per_task: int,
    seed: int = 42,
    round_index: int = 0,
    task_order: Sequence[str] = TASK_ORDER,
) -> list[MixtureItem]:
    """Sample the same number of prompts from every task.

    Each task has an independently shuffled cyclic order. This lets MATH500 and
    synthetic tasks wrap while ensuring GSM8K is traversed over many rounds.
    """

    if samples_per_task <= 0:
        raise ValueError("samples_per_task must be positive")
    missing = [task for task in task_order if task not in pools]
    if missing:
        raise KeyError(f"Missing task pools: {missing}")

    result: list[MixtureItem] = []
    for task in task_order:
        pool = pools[task]
        if len(pool) == 0:
            raise ValueError(f"Task pool is empty: {task}")
        rng = np.random.default_rng(_stable_seed(seed, round_index, task))
        order = rng.permutation(len(pool))
        offset = (round_index * samples_per_task) % len(pool)
        selected = order[(np.arange(samples_per_task) + offset) % len(pool)]
        result.extend(
            MixtureItem(task=task, source_index=int(index), payload=pool[int(index)])
            for index in selected
        )
    return result


def write_manifest(
    path: str | Path,
    items: Sequence[MixtureItem],
    *,
    version: str = "mixture_v1.0",
    seed: int = 42,
    round_index: int = 0,
) -> None:
    """Version a round mixture without copying the original datasets."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "version": version,
        "seed": seed,
        "round_index": round_index,
        "samples_per_task": {
            task: sum(item.task == task for item in items) for task in TASK_ORDER
        },
        "items": [asdict(item) for item in items],
    }
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
