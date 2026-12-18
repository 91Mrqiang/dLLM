"""Dataset loading and task-dispatched reward evaluation for mixture_v1.0."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..rewards.countdown import countdown_reward
from ..rewards.math import exact_match_reward
from ..rewards.sudoku import sudoku_reward
from .mixture import TASK_ORDER

DEFAULT_DATA_DIR = Path("data/mixture_v1.0")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_task_pools(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    split: str = "train",
    tasks: tuple[str, ...] = TASK_ORDER,
) -> dict[str, list[dict[str, Any]]]:
    """Load the four-task JSONL pools from ``data/mixture_v1.0``."""

    root = Path(data_dir)
    pools: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        file_path = root / f"{task}_{split}.jsonl"
        if not file_path.is_file():
            raise FileNotFoundError(
                f"Dataset split not found: {file_path}. "
                "Run `python scripts/prepare_datasets.py` first."
            )
        pools[task] = load_jsonl(file_path)
    return pools


def extract_countdown_expression(response: str) -> str:
    """Extract an arithmetic expression from common LLM response formats."""

    answer_tag = re.findall(r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL | re.IGNORECASE)
    if answer_tag:
        candidate = answer_tag[-1].strip()
    else:
        boxed = re.findall(r"\\boxed\s*\{([^{}]+)\}", response)
        if boxed:
            candidate = boxed[-1].strip()
        else:
            hashes = [
                line.strip()
                for match in re.findall(r"####\s*(.+)", response)
                for line in match.splitlines()
                if line.strip()
            ]
            if hashes:
                candidate = hashes[-1]
            else:
                lines = [ln.strip() for ln in response.strip().splitlines() if ln.strip()]
                candidate = lines[-1] if lines else ""

    if "=" in candidate:
        lhs, rhs = candidate.split("=", 1)
        # Prefer whichever side contains an arithmetic operator
        candidate = lhs.strip() if any(op in lhs for op in "+-*/") else rhs.strip()
    return candidate.strip().rstrip(".")


def score_response(task: str, response: str, record: dict[str, Any]) -> float:
    """Evaluate a model response using the task-specific exact reward."""

    if task in {"gsm8k", "math500"}:
        return exact_match_reward(response, str(record["reference"]))
    if task == "countdown":
        expr = extract_countdown_expression(response)
        return countdown_reward(expr, record["target"], record["numbers"])
    if task == "sudoku":
        return sudoku_reward(response, record["solution"])
    raise ValueError(f"Unsupported task: {task}")
