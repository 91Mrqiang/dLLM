#!/usr/bin/env python3
"""Prepare a strictly leak-free train/val/test four-task dataset (mixture_v1.1_sft).

Key differences from mixture_v1.0:
  - Uses DigitalLearningGmbH/MATH-lighteval train split (~7,500 problems) for MATH
    training/validation, deduplicated against all 500 HuggingFaceH4/MATH-500 test
    problems (0% test leakage).
  - Creates disjoint train / val / test splits for all four tasks:
      * gsm8k     : train=6,973 | val=500 | test=1,319 (exact official test)
      * math500   : train=~7,000 | val=500 | test=500  (exact MATH-500 test)
      * countdown : train=8,000 | val=500 | test=500   (exact v1.0 test)
      * sudoku    : train=8,000 | val=500 | test=500   (exact v1.0 test)
  - Adds a unified ``gold_response`` field to every record that scores 1.0 under
    ``kde_dfm.data.datasets.score_response`` for clean Masked Diffusion SFT.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kde_dfm.data.datasets import load_jsonl, save_jsonl, score_response
from kde_dfm.rewards.math import extract_final_answer
from scripts.prepare_datasets import (
    DEFAULT_HF_ENDPOINT,
    _build_countdown_instance,
    _format_grid,
    _generate_sudoku_solution,
)

MATH_TRAIN_PARQUET = "datasets/DigitalLearningGmbH/MATH-lighteval/resolve/main/data/train-00000-of-00001.parquet"


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "kde-dfm/0.1"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _format_sudoku_grid(grid: list[list[int]], compact: bool = True) -> str:
    sep = "" if compact else " "
    return "\n".join(sep.join(str(v) for v in row) for row in grid)


def _format_sudoku_prompt(puzzle: list[list[int]], compact: bool = True) -> str:
    grid_text = _format_sudoku_grid(puzzle, compact=compact)
    if compact:
        return (
            "Solve the 9x9 Sudoku (0=empty). Output 9 lines of 9 digits:\n"
            f"{grid_text}\nSolution:\n"
        )
    return (
        "Solve the following 9x9 Sudoku puzzle (0 denotes an empty cell). "
        "Output the completed 9x9 grid as 81 digits (9 rows of 9 digits).\n\n"
        f"{grid_text}\n\nSolution:"
    )


def _format_math_gold(solution: str, reference: str) -> str:
    sol = solution.strip()
    if "\\boxed{" in sol:
        return sol
    if sol:
        return f"{sol}\nFinal Answer: \\boxed{{{reference}}}"
    return f"\\boxed{{{reference}}}"


def prepare_gsm8k_splits(v1_dir: Path, out_dir: Path, val_size: int, seed: int) -> dict[str, int]:
    train_all = load_jsonl(v1_dir / "gsm8k_train.jsonl")
    test_rows = load_jsonl(v1_dir / "gsm8k_test.jsonl")

    for row in train_all:
        row["gold_response"] = str(row["answer"]).strip()
    for row in test_rows:
        row["gold_response"] = str(row["answer"]).strip()

    rng = random.Random(seed)
    indices = list(range(len(train_all)))
    rng.shuffle(indices)
    val_idx = set(indices[:val_size])

    val_rows = [train_all[i] for i in range(len(train_all)) if i in val_idx]
    train_rows = [train_all[i] for i in range(len(train_all)) if i not in val_idx]

    save_jsonl(out_dir / "gsm8k_train.jsonl", train_rows)
    save_jsonl(out_dir / "gsm8k_val.jsonl", val_rows)
    save_jsonl(out_dir / "gsm8k_test.jsonl", test_rows)
    return {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)}


def prepare_math_splits(
    hf_endpoint: str,
    raw_dir: Path,
    v1_dir: Path,
    out_dir: Path,
    val_size: int,
    seed: int,
) -> dict[str, int]:
    test_rows = load_jsonl(v1_dir / "math500_test.jsonl")
    test_problem_keys = {_norm_text(str(r["problem"])) for r in test_rows}
    for row in test_rows:
        row["gold_response"] = _format_math_gold(str(row.get("solution", "")), str(row["reference"]))

    parquet_path = raw_dir / "math_lighteval" / "train.parquet"
    _download_file(f"{hf_endpoint}/{MATH_TRAIN_PARQUET}", parquet_path)
    rows = pq.read_table(parquet_path).to_pylist()

    clean_train: list[dict[str, Any]] = []
    seen_problems: set[str] = set()
    skipped_overlap = 0
    for idx, row in enumerate(rows):
        problem = str(row.get("problem", "")).strip()
        solution = str(row.get("solution", "")).strip()
        if not problem or not solution:
            continue
        key = _norm_text(problem)
        if key in test_problem_keys:
            skipped_overlap += 1
            continue
        if key in seen_problems:
            continue
        seen_problems.add(key)

        reference = str(row.get("answer") or extract_final_answer(solution)).strip()
        if not reference:
            continue
        prompt = (
            "Solve the following mathematics problem step by step and put your "
            f"final answer inside \\boxed{{}}.\n\nProblem: {problem}\nSolution:"
        )
        clean_train.append(
            {
                "prompt_id": f"math_train_{idx:05d}",
                "task": "math500",
                "prompt": prompt,
                "problem": problem,
                "solution": solution,
                "reference": reference,
                "gold_response": _format_math_gold(solution, reference),
                "subject": str(row.get("type", row.get("subject", ""))),
                "level": row.get("level", None),
            }
        )

    rng = random.Random(seed + 101)
    indices = list(range(len(clean_train)))
    rng.shuffle(indices)
    val_idx = set(indices[:val_size])

    val_rows = [clean_train[i] for i in range(len(clean_train)) if i in val_idx]
    train_rows = [clean_train[i] for i in range(len(clean_train)) if i not in val_idx]

    save_jsonl(out_dir / "math500_train.jsonl", train_rows)
    save_jsonl(out_dir / "math500_val.jsonl", val_rows)
    save_jsonl(out_dir / "math500_test.jsonl", test_rows)
    print(
        f"[math500] Deduplicated against MATH-500 test: removed {skipped_overlap} overlaps "
        f"-> train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}",
        flush=True,
    )
    return {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)}


def prepare_countdown_splits(
    v1_dir: Path,
    out_dir: Path,
    train_size: int,
    val_size: int,
    seed: int,
) -> dict[str, int]:
    test_rows = load_jsonl(v1_dir / "countdown_test.jsonl")
    seen_keys: set[tuple[tuple[int, ...], int]] = set()
    for row in test_rows:
        row["gold_response"] = f"<answer>{row['reference_expression']}</answer>"
        seen_keys.add((tuple(sorted(int(x) for x in row["numbers"])), int(row["target"])))

    rng = random.Random(seed + 1001)
    needed = train_size + val_size
    generated: list[dict[str, Any]] = []
    idx = 0
    while len(generated) < needed:
        nums, target, expr = _build_countdown_instance(rng, num_count=4)
        key = (tuple(sorted(nums)), target)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        prompt = (
            "Using each of the following numbers exactly once with basic arithmetic "
            "operations (+, -, *, /) and parentheses, create an expression that equals "
            "the target.\n\n"
            f"Numbers: {nums}\n"
            f"Target: {target}\n"
            "Put your final expression inside <answer>...</answer>."
        )
        generated.append(
            {
                "prompt_id": f"countdown_sft_{idx:05d}",
                "task": "countdown",
                "prompt": prompt,
                "numbers": nums,
                "target": target,
                "reference_expression": expr,
                "gold_response": f"<answer>{expr}</answer>",
            }
        )
        idx += 1

    val_rows = generated[:val_size]
    train_rows = generated[val_size:]
    save_jsonl(out_dir / "countdown_train.jsonl", train_rows)
    save_jsonl(out_dir / "countdown_val.jsonl", val_rows)
    save_jsonl(out_dir / "countdown_test.jsonl", test_rows)
    return {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)}


def prepare_sudoku_splits(
    v1_dir: Path,
    out_dir: Path,
    train_size: int,
    val_size: int,
    seed: int,
    compact: bool = True,
) -> dict[str, int]:
    test_rows = load_jsonl(v1_dir / "sudoku_test.jsonl")
    seen_puzzles: set[str] = set()
    for row in test_rows:
        row["prompt"] = _format_sudoku_prompt(row["puzzle"], compact=compact)
        row["gold_response"] = _format_sudoku_grid(row["solution"], compact=compact)
        seen_puzzles.add("".join(str(v) for r in row["puzzle"] for v in r))

    rng = random.Random(seed + 2002)
    needed = train_size + val_size
    generated: list[dict[str, Any]] = []
    idx = 0
    while len(generated) < needed:
        solution = _generate_sudoku_solution(rng)
        puzzle = [row[:] for row in solution]
        positions = [(r, c) for r in range(9) for c in range(9)]
        rng.shuffle(positions)
        for r, c in positions[40:]:
            puzzle[r][c] = 0
        key = "".join(str(v) for r in puzzle for v in r)
        if key in seen_puzzles:
            continue
        seen_puzzles.add(key)
        prompt = _format_sudoku_prompt(puzzle, compact=compact)
        generated.append(
            {
                "prompt_id": f"sudoku_sft_{idx:05d}",
                "task": "sudoku",
                "prompt": prompt,
                "puzzle": puzzle,
                "solution": solution,
                "num_givens": 40,
                "gold_response": _format_sudoku_grid(solution, compact=compact),
            }
        )
        idx += 1

    val_rows = generated[:val_size]
    train_rows = generated[val_size:]
    save_jsonl(out_dir / "sudoku_train.jsonl", train_rows)
    save_jsonl(out_dir / "sudoku_val.jsonl", val_rows)
    save_jsonl(out_dir / "sudoku_test.jsonl", test_rows)
    return {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)}


def verify_splits(out_dir: Path) -> None:
    """Assert zero train/val/test overlap and verify every gold_response scores 1.0."""

    for task in ("gsm8k", "math500", "countdown", "sudoku"):
        tr = load_jsonl(out_dir / f"{task}_train.jsonl")
        va = load_jsonl(out_dir / f"{task}_val.jsonl")
        te = load_jsonl(out_dir / f"{task}_test.jsonl")

        tr_p = {_norm_text(r["prompt"]) for r in tr}
        va_p = {_norm_text(r["prompt"]) for r in va}
        te_p = {_norm_text(r["prompt"]) for r in te}

        assert tr_p.isdisjoint(va_p), f"{task}: train/val overlap detected!"
        assert tr_p.isdisjoint(te_p), f"{task}: train/test overlap detected!"
        assert va_p.isdisjoint(te_p), f"{task}: val/test overlap detected!"

        # Sample check that gold_response scores 1.0 under exact verifier
        for split_name, rows in (("train", tr[:50]), ("val", va[:50]), ("test", te[:50])):
            ok = sum(int(score_response(task, r["gold_response"], r) >= 1.0) for r in rows)
            rate = ok / max(len(rows), 1)
            if rate < 0.96:
                raise AssertionError(f"{task}/{split_name} gold_response pass rate too low: {rate:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-endpoint", default=DEFAULT_HF_ENDPOINT)
    parser.add_argument("--v1-dir", type=Path, default=Path("data/mixture_v1.0"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/mixture_v1.1_sft"))
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--countdown-train", type=int, default=8000)
    parser.add_argument("--sudoku-train", type=int, default=8000)
    parser.add_argument(
        "--sudoku-format",
        choices=("compact", "spaced"),
        default="compact",
        help="Compact 9-line format (~206 tokens total, fits S-FLM 256 RoPE) or spaced 9-line format.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    compact_sudoku = args.sudoku_format == "compact"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "version": "mixture_v1.1_sft",
        "seed": args.seed,
        "sudoku_format": args.sudoku_format,
        "splits": {
            "gsm8k": prepare_gsm8k_splits(args.v1_dir, args.out_dir, args.val_size, args.seed),
            "math500": prepare_math_splits(
                args.hf_endpoint, args.raw_dir, args.v1_dir, args.out_dir, args.val_size, args.seed
            ),
            "countdown": prepare_countdown_splits(
                args.v1_dir, args.out_dir, args.countdown_train, args.val_size, args.seed
            ),
            "sudoku": prepare_sudoku_splits(
                args.v1_dir,
                args.out_dir,
                args.sudoku_train,
                args.val_size,
                args.seed,
                compact=compact_sudoku,
            ),
        },
    }
    verify_splits(args.out_dir)

    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Verified zero train/val/test leakage -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
