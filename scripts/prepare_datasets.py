"""Download GSM8K & MATH500 and synthesize Countdown & Sudoku for mixture_v1.0.

Usage:
    python scripts/prepare_datasets.py
    python scripts/prepare_datasets.py --hf-endpoint https://huggingface.co
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import urllib.request
from fractions import Fraction
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kde_dfm.data.datasets import save_jsonl
from kde_dfm.data.mixture import TASK_ORDER, build_balanced_mixture, write_manifest
from kde_dfm.rewards.countdown import countdown_reward
from kde_dfm.rewards.math import extract_final_answer
from kde_dfm.rewards.sudoku import is_valid_solution, sudoku_reward

DEFAULT_HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

GSM8K_FILES = {
    "train": "datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
    "test": "datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
}
MATH500_FILE = "datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"


def _download_file(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size:,} bytes)")
        return dest
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "kde-dfm/0.1"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"[done] {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_gsm8k(hf_endpoint: str, raw_dir: Path, out_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split, rel_url in GSM8K_FILES.items():
        parquet_path = raw_dir / "gsm8k" / f"{split}.parquet"
        _download_file(f"{hf_endpoint}/{rel_url}", parquet_path)
        table = pq.read_table(parquet_path)
        rows = table.to_pylist()
        records: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            question = str(row["question"]).strip()
            answer = str(row["answer"]).strip()
            reference = extract_final_answer(answer)
            prompt = (
                "Solve the following math problem step by step and put your final "
                f"numeric answer after ####.\n\nQuestion: {question}\nAnswer:"
            )
            records.append(
                {
                    "prompt_id": f"gsm8k_{split}_{idx:05d}",
                    "task": "gsm8k",
                    "prompt": prompt,
                    "question": question,
                    "answer": answer,
                    "reference": reference,
                }
            )
        save_jsonl(out_dir / f"gsm8k_{split}.jsonl", records)
        counts[split] = len(records)
    return counts


def prepare_math500(hf_endpoint: str, raw_dir: Path, out_dir: Path) -> dict[str, int]:
    raw_path = raw_dir / "math500" / "test.jsonl"
    _download_file(f"{hf_endpoint}/{MATH500_FILE}", raw_path)
    records: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            problem = str(row["problem"]).strip()
            solution = str(row.get("solution", "")).strip()
            reference = str(row["answer"]).strip()
            prompt = (
                "Solve the following mathematics problem step by step and put your "
                f"final answer inside \\boxed{{}}.\n\nProblem: {problem}\nSolution:"
            )
            records.append(
                {
                    "prompt_id": f"math500_{idx:04d}",
                    "task": "math500",
                    "prompt": prompt,
                    "problem": problem,
                    "solution": solution,
                    "reference": reference,
                    "subject": row.get("subject", ""),
                    "level": row.get("level", None),
                }
            )
    # Per experiment design: MATH500 (500) is cycled in train pool and evaluated on full 500.
    save_jsonl(out_dir / "math500_train.jsonl", records)
    save_jsonl(out_dir / "math500_test.jsonl", records)
    return {"train": len(records), "test": len(records)}


def _build_countdown_instance(rng: random.Random, num_count: int = 4) -> tuple[list[int], int, str]:
    ops = ("+", "-", "*", "/")
    while True:
        nums = [rng.randint(1, 50) for _ in range(num_count)]
        # Build a random binary expression tree over all `num_count` numbers.
        items: list[tuple[Fraction, str]] = [(Fraction(n), str(n)) for n in nums]
        rng.shuffle(items)
        valid = True
        while len(items) > 1:
            a_val, a_expr = items.pop()
            b_val, b_expr = items.pop()
            op = rng.choice(ops)
            if op == "+":
                val, expr = a_val + b_val, f"({a_expr} + {b_expr})"
            elif op == "-":
                if a_val < b_val:
                    a_val, b_val = b_val, a_val
                    a_expr, b_expr = b_expr, a_expr
                val, expr = a_val - b_val, f"({a_expr} - {b_expr})"
            elif op == "*":
                val, expr = a_val * b_val, f"({a_expr} * {b_expr})"
            else:
                if b_val == 0 or a_val % b_val != 0:
                    valid = False
                    break
                val, expr = a_val / b_val, f"({a_expr} / {b_expr})"
            items.append((val, expr))
            rng.shuffle(items)
        if not valid:
            continue
        target_val, expr = items[0]
        if target_val.denominator == 1 and 10 <= int(target_val) <= 200:
            target = int(target_val)
            if countdown_reward(expr, target, nums) == 1.0:
                return nums, target, expr


def prepare_countdown(out_dir: Path, train_size: int, test_size: int, seed: int) -> dict[str, int]:
    rng = random.Random(seed + 101)
    seen: set[tuple[tuple[int, ...], int]] = set()

    def _gen_split(split: str, count: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        while len(records) < count:
            nums, target, expr = _build_countdown_instance(rng)
            key = (tuple(sorted(nums)), target)
            if key in seen:
                continue
            seen.add(key)
            prompt = (
                "Using each of the following numbers exactly once with basic arithmetic "
                "operations (+, -, *, /) and parentheses, create an expression that equals "
                f"the target.\n\nNumbers: {nums}\nTarget: {target}\n"
                "Put your final expression inside <answer>...</answer>."
            )
            records.append(
                {
                    "prompt_id": f"countdown_{split}_{len(records):05d}",
                    "task": "countdown",
                    "prompt": prompt,
                    "numbers": nums,
                    "target": target,
                    "reference_expression": expr,
                }
            )
        return records

    train_records = _gen_split("train", train_size)
    test_records = _gen_split("test", test_size)
    save_jsonl(out_dir / "countdown_train.jsonl", train_records)
    save_jsonl(out_dir / "countdown_test.jsonl", test_records)
    return {"train": len(train_records), "test": len(test_records)}


def _generate_sudoku_solution(rng: random.Random) -> list[list[int]]:
    base = 3
    side = base * base

    def pattern(r: int, c: int) -> int:
        return (base * (r % base) + r // base + c) % side

    def shuffle_groups() -> list[int]:
        groups = [0, 1, 2]
        rng.shuffle(groups)
        order: list[int] = []
        for g in groups:
            inner = [0, 1, 2]
            rng.shuffle(inner)
            order.extend(g * base + i for i in inner)
        return order

    rows = shuffle_groups()
    cols = shuffle_groups()
    digits = list(range(1, side + 1))
    rng.shuffle(digits)
    grid = [[digits[pattern(r, c)] for c in cols] for r in rows]
    if rng.random() < 0.5:
        grid = [list(col) for col in zip(*grid)]
    return grid


def _format_grid(grid: list[list[int]]) -> str:
    return "\n".join(" ".join(str(cell) for cell in row) for row in grid)


def prepare_sudoku(
    out_dir: Path,
    train_size: int,
    test_size: int,
    seed: int,
    num_givens: int = 40,
) -> dict[str, int]:
    rng = random.Random(seed + 202)
    seen: set[str] = set()

    def _gen_split(split: str, count: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        while len(records) < count:
            solution = _generate_sudoku_solution(rng)
            assert is_valid_solution(solution)
            puzzle = [row[:] for row in solution]
            positions = [(r, c) for r in range(9) for c in range(9)]
            rng.shuffle(positions)
            for r, c in positions[num_givens:]:
                puzzle[r][c] = 0
            key = "".join(str(v) for row in puzzle for v in row)
            if key in seen:
                continue
            seen.add(key)
            solution_flat = "".join(str(v) for row in solution for v in row)
            assert sudoku_reward(solution_flat, solution) == 1.0
            prompt = (
                "Solve the following 9x9 Sudoku puzzle (0 denotes an empty cell). "
                "Output the completed 9x9 grid as 81 digits (9 rows of 9 digits).\n\n"
                f"{_format_grid(puzzle)}\n\nSolution:"
            )
            records.append(
                {
                    "prompt_id": f"sudoku_{split}_{len(records):05d}",
                    "task": "sudoku",
                    "prompt": prompt,
                    "puzzle": puzzle,
                    "solution": solution,
                    "num_givens": num_givens,
                }
            )
        return records

    train_records = _gen_split("train", train_size)
    test_records = _gen_split("test", test_size)
    save_jsonl(out_dir / "sudoku_train.jsonl", train_records)
    save_jsonl(out_dir / "sudoku_test.jsonl", test_records)
    return {"train": len(train_records), "test": len(test_records)}


def build_round_manifests(out_dir: Path, seed: int, rounds: int = 3, samples_per_task: int = 100) -> None:
    pools = {}
    for task in TASK_ORDER:
        with (out_dir / f"{task}_train.jsonl").open("r", encoding="utf-8") as handle:
            pools[task] = [json.loads(line)["prompt_id"] for line in handle if line.strip()]
    for round_index in range(rounds):
        items = build_balanced_mixture(
            pools,
            samples_per_task=samples_per_task,
            seed=seed,
            round_index=round_index,
        )
        write_manifest(
            out_dir / f"round_{round_index}_manifest.json",
            items,
            version="mixture_v1.0",
            seed=seed,
            round_index=round_index,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-endpoint", default=DEFAULT_HF_ENDPOINT)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/mixture_v1.0"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-train-size", type=int, default=2000)
    parser.add_argument("--synthetic-test-size", type=int, default=500)
    args = parser.parse_args()

    summary: dict[str, Any] = {"version": "mixture_v1.0", "seed": args.seed, "tasks": {}}
    summary["tasks"]["gsm8k"] = prepare_gsm8k(args.hf_endpoint, args.raw_dir, args.out_dir)
    summary["tasks"]["math500"] = prepare_math500(args.hf_endpoint, args.raw_dir, args.out_dir)
    summary["tasks"]["countdown"] = prepare_countdown(
        args.out_dir, args.synthetic_train_size, args.synthetic_test_size, args.seed
    )
    summary["tasks"]["sudoku"] = prepare_sudoku(
        args.out_dir, args.synthetic_train_size, args.synthetic_test_size, args.seed
    )
    build_round_manifests(args.out_dir, seed=args.seed, rounds=3, samples_per_task=100)

    files_meta = {}
    for file_path in sorted(args.out_dir.glob("*.jsonl")):
        files_meta[file_path.name] = {
            "bytes": file_path.stat().st_size,
            "sha256": _sha256_file(file_path),
        }
    summary["files"] = files_meta
    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDataset preparation complete! Manifest written to: {manifest_path}")
    print(json.dumps(summary["tasks"], indent=2))


if __name__ == "__main__":
    main()
