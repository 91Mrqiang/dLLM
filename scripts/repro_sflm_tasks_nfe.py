#!/usr/bin/env python3
"""Zero-Shot S-FLM TinyGSM MDLM Evaluation Across NFE and Max Length on Remaining Tasks.

Module role:
    Evaluates the pretrained S-FLM TinyGSM MDLM checkpoint (``mdlm.ckpt``, EMA weights,
    NO fine-tuning) zero-shot across multiple tasks (default: ``math500``, ``countdown``,
    ``sudoku``), sequence canvas lengths (default: ``256 512``), and denoising NFE steps
    (default: ``32 64 128``) to identify the optimal ``(max_length, NFE)`` decoding group.

Inputs:
    - ``--checkpoint``: Path to pretrained ``mdlm.ckpt``.
    - ``--data-dir``: Directory containing ``<task>_test.jsonl`` files
      (default: ``data/mixture_v1.1_sft``).
    - ``--tasks``: Task list to evaluate (default: ``math500 countdown sudoku``).
    - ``--lengths``: Total canvas lengths to sweep (default: ``256 512``).
    - ``--nfes``: Denoising step budgets (NFE) to sweep (default: ``32 64 128``).
    - ``--gsm8k-summary``: Optional path to prior GSM8K ``results_summary.json`` so the
      final summary table and 2x2 overview plot include all 4 benchmark tasks.
    - ``--batch-size``: Inference batch size on GPU (default: ``64``).

Outputs (saved under ``--out-dir``):
    - ``results_summary.json``: Structured metrics for every ``(task, total_length, nfe)``.
    - ``summary.md``: Markdown report with per-task grids, combined 4-task table, and
      best parameter group summary.
    - ``samples_<task>_len<L>_nfe<N>.jsonl``: First 20 decoded examples per setting.
    - ``three_tasks_nfe_curves.png``: 300 DPI accuracy & format-validity curves for the
      evaluated tasks across ``max_length`` and ``NFE``.
    - ``four_tasks_overview.png``: 300 DPI 2x2 benchmark overview (when GSM8K summary
      is available) comparing ``256`` vs ``512`` over the swept NFEs.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from kde_dfm.data.datasets import extract_countdown_expression
from kde_dfm.rewards.countdown import countdown_reward
from kde_dfm.rewards.math import exact_match_reward, extract_final_answer, normalize_answer
from kde_dfm.rewards.sudoku import parse_grid, sudoku_reward
from scripts.repro_sflm_gsm8k_nfe import (
    _extract_code,
    _extract_text_answer,
    _safe_exec,
    _time_limit,
    _to_number,
    _Timeout,
    decode_generated_suffix,
    load_sflm_mdlm,
    sample_mdlm_ancestral_batch,
    sample_mdlm_low_confidence_batch,
)


# ==============================================================================
# 1. Task-Specific Prompt Construction & Zero-Shot Verifiers
# ==============================================================================


def _parse_math_reference_numeric(ref: str) -> float | None:
    """Parse common numeric MATH500 LaTeX references (ints, decimals, \\frac{a}{b}, degrees).

    Args:
        ref: Ground-truth ``reference`` string from MATH500.

    Returns:
        Floating-point numeric value when ``ref`` represents a pure scalar number, else ``None``.
    """

    s = str(ref).strip()
    if not s:
        return None
    # Strip common harmless LaTeX wrappers such as $...$, \text{...}, ^\circ, \%, commas
    s = s.replace("$", "").replace("\\,", "").replace(",", "").strip()
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}|\^\s*\\circ", "", s)
    s = s.replace("\\%", "").strip()
    if s.startswith("(") and s.endswith(")"):
        return None  # Coordinate tuple, not a single scalar

    # Simple \frac{num}{den} or -\frac{num}{den}
    frac_m = re.fullmatch(
        r"([-+]?)\s*\\(?:d|t)?frac\s*\{\s*([-+]?\d+)\s*\}\s*\{\s*([-+]?\d+)\s*\}",
        s,
    )
    if frac_m:
        sign = -1 if frac_m.group(1) == "-" else 1
        num = int(frac_m.group(2))
        den = int(frac_m.group(3))
        if den != 0:
            return float(sign * Fraction(num, den))

    # Plain fraction a/b
    slash_m = re.fullmatch(r"([-+]?\d+)\s*/\s*([-+]?\d+)", s)
    if slash_m:
        den = int(slash_m.group(2))
        if den != 0:
            return float(Fraction(int(slash_m.group(1)), den))

    # Plain integer or decimal
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
        try:
            return float(s)
        except ValueError:
            return None
    return None


def evaluate_math500_response(sample: str, reference: str, timeout_s: float = 1.0) -> dict[str, Any]:
    """Evaluate one zero-shot MATH500 response via both Python execution and text matching.

    Args:
        sample: Decoded model completion string.
        reference: Ground-truth MATH500 answer string.
        timeout_s: Per-sample Python execution timeout in seconds.

    Returns:
        Dictionary with keys ``correct``, ``format_valid``, ``code_valid``, ``code_correct``,
        ``text_correct``, and ``predicted``.
    """

    text_ok = exact_match_reward(sample, reference) >= 1.0
    code_ok = False
    code_valid = False
    pred_val: Any = None

    code = _extract_code(sample)
    if code:
        try:
            import contextlib
            import io

            with _time_limit(timeout_s):
                ns = _safe_exec(code)
                fn = ns.get("simple_math_problem", None)
                if fn is None:
                    callables = [
                        v for k, v in ns.items() if callable(v) and k not in {"__builtins__", "math"}
                    ]
                    fn = callables[0] if callables else None
                if fn is not None:
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                        out = fn()
                    pred_val = _to_number(out)
                    if pred_val is None:
                        pred_val = _extract_text_answer(stdout.getvalue())
                    code_valid = pred_val is not None
        except (_Timeout, Exception):
            code_valid = False

    if code_valid and pred_val is not None:
        if isinstance(pred_val, int) and pred_val.bit_length() > 1000:
            code_ok = False
            pred_val = f"<huge_int:{pred_val.bit_length()}bits>"
        else:
            ref_num = _parse_math_reference_numeric(reference)
            if ref_num is not None:
                try:
                    pf = float(pred_val)
                    code_ok = math.isfinite(pf) and abs(pf - ref_num) <= 1e-3
                except (OverflowError, ValueError, TypeError):
                    code_ok = False
            else:
                try:
                    code_ok = normalize_answer(str(pred_val)) == normalize_answer(reference)
                except ValueError:
                    code_ok = False

    extracted_text = extract_final_answer(sample)
    format_valid = bool(code_valid or (extracted_text and any(ch.isdigit() for ch in extracted_text)))
    return {
        "correct": bool(code_ok or text_ok),
        "format_valid": format_valid,
        "code_valid": code_valid,
        "code_correct": code_ok,
        "text_correct": text_ok,
        "predicted": pred_val if code_valid else extracted_text,
    }


def evaluate_countdown_response(sample: str, record: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one zero-shot Countdown response against target and source numbers.

    Args:
        sample: Decoded model completion string.
        record: Dataset item containing ``target`` and ``numbers``.

    Returns:
        Dictionary with keys ``correct``, ``format_valid``, and ``predicted``.
    """

    expr = extract_countdown_expression(sample)
    ok = countdown_reward(expr, record["target"], record["numbers"]) >= 1.0
    fmt_valid = bool(expr and any(op in expr for op in "+-*/") and any(ch.isdigit() for ch in expr))
    return {
        "correct": ok,
        "format_valid": fmt_valid,
        "predicted": expr,
    }


def evaluate_sudoku_response(sample: str, record: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one zero-shot 9x9 Sudoku response for exact validity and 81-digit format.

    Args:
        sample: Decoded model completion string.
        record: Dataset item containing ground-truth 9x9 ``solution`` grid.

    Returns:
        Dictionary with keys ``correct``, ``format_valid``, ``cell_acc``, and ``predicted``.
    """

    solution = record["solution"]
    ok = sudoku_reward(sample, solution) >= 1.0
    fmt_valid = False
    cell_acc = 0.0
    try:
        grid = parse_grid(sample)
        fmt_valid = True
        matches = sum(
            1
            for r in range(9)
            for c in range(9)
            if int(grid[r][c]) == int(solution[r][c])
        )
        cell_acc = matches / 81.0
    except ValueError:
        fmt_valid = False

    digits_preview = "".join(ch for ch in sample if ch.isdigit())[:81]
    return {
        "correct": ok,
        "format_valid": fmt_valid,
        "cell_acc": cell_acc,
        "predicted": digits_preview,
    }


def build_task_prefixes(
    task: str,
    records: list[dict[str, Any]],
    tokenizer,
    *,
    math_separator: str = "\\n",
) -> tuple[list[list[int]], str]:
    """Tokenize zero-shot prompt prefixes tailored to each task and S-FLM's pretraining format.

    Args:
        task: One of ``"math500"``, ``"countdown"``, ``"sudoku"``.
        records: Loaded JSONL test records.
        tokenizer: SmolLM-135M tokenizer matching ``mdlm.ckpt``.
        math_separator: Official TinyGSM prompt-to-code separator (literal ``\\n`` -> ``[76, 94]``).

    Returns:
        Tuple ``(prefix_id_lists, prompt_format_description)``.
    """

    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0)
    if task == "math500":
        sep_ids = tokenizer(math_separator, add_special_tokens=False).input_ids
        prefixes = [
            [bos_id] + tokenizer(str(rec["problem"]).strip(), add_special_tokens=False).input_ids + sep_ids
            for rec in records
        ]
        desc = f"[BOS] + problem.strip() + {math_separator!r} (TinyGSM native, sep_ids={sep_ids})"
        return prefixes, desc

    nl_ids = tokenizer("\n", add_special_tokens=False).input_ids
    prefixes = [
        [bos_id] + tokenizer(str(rec["prompt"]).strip(), add_special_tokens=False).input_ids + nl_ids
        for rec in records
    ]
    desc = f"[BOS] + prompt.strip() + '\\n' (standard task prompt, nl_ids={nl_ids})"
    return prefixes, desc


# ==============================================================================
# 2. Plotting Utilities (300 DPI Agg)
# ==============================================================================


TASK_LABELS = {
    "gsm8k": "GSM8K (N=1319)",
    "math500": "MATH500 (N=500)",
    "countdown": "Countdown (N=500)",
    "sudoku": "Sudoku (N=500)",
}

LEN_PALETTE = {
    256: "#D95F02",
    512: "#1B9E77",
    384: "#7570B3",
}


def plot_three_tasks_curves(summary_rows: list[dict[str, Any]], tasks: list[str], out_path: Path) -> Path:
    """Generate a 2-row x N-task figure plotting Accuracy (top) and Format Valid Rate (bottom)."""

    n_tasks = len(tasks)
    fig, axes = plt.subplots(2, n_tasks, figsize=(4.8 * n_tasks, 7.6), dpi=300, squeeze=False)
    nfes_all = sorted({int(r["nfe"]) for r in summary_rows})
    lengths_all = sorted({int(r["total_length"]) for r in summary_rows})

    for col_idx, task in enumerate(tasks):
        task_rows = [r for r in summary_rows if r["task"] == task]
        ax_acc = axes[0, col_idx]
        ax_fmt = axes[1, col_idx]

        for length in lengths_all:
            sub = sorted([r for r in task_rows if int(r["total_length"]) == length], key=lambda x: x["nfe"])
            if not sub:
                continue
            xs = [int(r["nfe"]) for r in sub]
            ys_acc = [float(r["accuracy"]) * 100.0 for r in sub]
            ys_fmt = [float(r["format_valid_rate"]) * 100.0 for r in sub]
            col = LEN_PALETTE.get(length, "#4C566A")

            ax_acc.plot(xs, ys_acc, marker="o", ms=6, lw=2.2, color=col, label=f"max_length={length}")
            for x, y in zip(xs, ys_acc):
                ax_acc.annotate(
                    f"{y:.2f}%",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8,
                    color=col,
                    fontweight="bold",
                )

            ax_fmt.plot(xs, ys_fmt, marker="s", ms=6, lw=2.2, color=col, label=f"max_length={length}")
            for x, y in zip(xs, ys_fmt):
                ax_fmt.annotate(
                    f"{y:.1f}%",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8,
                    color=col,
                )

        title_base = TASK_LABELS.get(task, task.upper())
        for ax, title, ylabel in [
            (ax_acc, f"{title_base} — Accuracy", "Accuracy (%)"),
            (ax_fmt, f"{title_base} — Format / Exec Valid", "Format / Exec Valid (%)"),
        ]:
            ax.set_xscale("log", base=2)
            ax.set_xticks(nfes_all)
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("NFE (Denoising Steps)", fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_ylim(bottom=-0.5)
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle(
        "Zero-Shot S-FLM TinyGSM MDLM (EMA, No Fine-Tuning): NFE × max_length Sweep",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_four_tasks_overview(
    all_rows: list[dict[str, Any]],
    nfes: list[int],
    lengths: list[int],
    out_path: Path,
) -> Path:
    """Generate a 2x2 accuracy overview plot across GSM8K, MATH500, Countdown, and Sudoku."""

    order = ["gsm8k", "math500", "countdown", "sudoku"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    axes_flat = axes.ravel()

    for idx, task in enumerate(order):
        ax = axes_flat[idx]
        task_rows = [
            r
            for r in all_rows
            if r["task"] == task and int(r["nfe"]) in nfes and int(r["total_length"]) in lengths
        ]
        for length in sorted(lengths):
            sub = sorted([r for r in task_rows if int(r["total_length"]) == length], key=lambda x: x["nfe"])
            if not sub:
                continue
            xs = [int(r["nfe"]) for r in sub]
            ys = [float(r["accuracy"]) * 100.0 for r in sub]
            col = LEN_PALETTE.get(length, "#4C566A")
            ax.plot(xs, ys, marker="o", ms=6.5, lw=2.3, color=col, label=f"max_length={length}")
            for x, y in zip(xs, ys):
                ax.annotate(
                    f"{y:.2f}%",
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8.5,
                    color=col,
                    fontweight="bold",
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(nfes))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(TASK_LABELS.get(task, task), fontsize=11, fontweight="bold")
        ax.set_xlabel("NFE (Denoising Steps)", fontsize=9.5)
        ax.set_ylabel("Zero-Shot Accuracy (%)", fontsize=9.5)
        ax.set_ylim(bottom=-0.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle(
        "Zero-Shot S-FLM MDLM (EMA): 4-Task Parameter Grid (NFE ∈ {32, 64, 128} × max_length ∈ {256, 512})",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# 3. Main Sweep Runner
# ==============================================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/base/sflm/tinygsm/mdlm.ckpt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/mixture_v1.1_sft"))
    parser.add_argument("--tasks", type=str, nargs="+", default=["math500", "countdown", "sudoku"])
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--nfes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full test split per task")
    parser.add_argument("--sampler", type=str, default="low_confidence", choices=["low_confidence", "ancestral"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--gsm8k-summary",
        type=Path,
        default=Path("runs/repro_sflm_gsm8k/results_summary.json"),
        help="Optional prior GSM8K results_summary.json to merge into combined 4-task overview.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/repro_sflm_3tasks"))
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=SyntaxWarning)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_sflm_mdlm(args.checkpoint, use_ema=not args.no_ema, device=device)

    summary_rows: list[dict[str, Any]] = []
    prompt_notes: dict[str, str] = {}

    for task in args.tasks:
        data_path = args.data_dir / f"{task}_test.jsonl"
        records = [json.loads(ln) for ln in data_path.open("r", encoding="utf-8") if ln.strip()]
        if args.max_samples > 0:
            records = records[: args.max_samples]
        prefixes, prompt_desc = build_task_prefixes(task, records, tokenizer)
        prompt_notes[task] = prompt_desc
        print(f"\n[Task={task}] Loaded {len(records)} samples from {data_path} | {prompt_desc}", flush=True)

        for total_len in args.lengths:
            for nfe in args.nfes:
                torch.manual_seed(args.seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(args.seed)
                t0 = time.time()

                correct = 0
                fmt_valid = 0
                code_valid = 0
                cell_acc_sum = 0.0
                sample_logs: list[dict[str, Any]] = []

                for start in range(0, len(records), args.batch_size):
                    end = min(len(records), start + args.batch_size)
                    batch_prefixes = prefixes[start:end]
                    if args.sampler == "low_confidence":
                        xt = sample_mdlm_low_confidence_batch(
                            model,
                            batch_prefixes,
                            total_length=total_len,
                            nfe=nfe,
                            temperature=args.temperature,
                            device=device,
                        )
                    else:
                        xt = sample_mdlm_ancestral_batch(
                            model,
                            batch_prefixes,
                            total_length=total_len,
                            nfe=nfe,
                            temperature=args.temperature if args.temperature > 0 else 1.0,
                            device=device,
                        )

                    xt_cpu = xt.cpu().tolist()
                    for offset, seq in enumerate(xt_cpu):
                        rec = records[start + offset]
                        plen = min(len(batch_prefixes[offset]), total_len - 1)
                        resp = decode_generated_suffix(seq[plen:], tokenizer)

                        if task == "math500":
                            res = evaluate_math500_response(resp, str(rec["reference"]), timeout_s=1.0)
                            code_valid += int(res["code_valid"])
                        elif task == "countdown":
                            res = evaluate_countdown_response(resp, rec)
                        elif task == "sudoku":
                            res = evaluate_sudoku_response(resp, rec)
                            cell_acc_sum += float(res.get("cell_acc", 0.0))
                        else:
                            raise ValueError(f"Unsupported task: {task}")

                        correct += int(res["correct"])
                        fmt_valid += int(res["format_valid"])
                        if len(sample_logs) < 20:
                            sample_logs.append(
                                {
                                    "prompt_id": rec.get("prompt_id"),
                                    "task": task,
                                    "reference": rec.get("reference", rec.get("target", "sudoku_grid")),
                                    "predicted": res.get("predicted"),
                                    "format_valid": res["format_valid"],
                                    "correct": res["correct"],
                                    "response": resp,
                                }
                            )

                elapsed = time.time() - t0
                n_total = max(len(records), 1)
                row: dict[str, Any] = {
                    "task": task,
                    "total_length": total_len,
                    "nfe": nfe,
                    "num_samples": len(records),
                    "num_correct": correct,
                    "accuracy": round(correct / n_total, 6),
                    "format_valid_rate": round(fmt_valid / n_total, 6),
                    "elapsed_sec": round(elapsed, 2),
                    "use_ema": not args.no_ema,
                    "sampler": args.sampler,
                    "temperature": args.temperature,
                }
                if task == "math500":
                    row["exec_valid_rate"] = round(code_valid / n_total, 6)
                if task == "sudoku":
                    row["mean_cell_acc"] = round(cell_acc_sum / n_total, 6)

                summary_rows.append(row)
                extra = ""
                if task == "math500":
                    extra = f" | exec_valid={row['exec_valid_rate'] * 100:5.2f}%"
                elif task == "sudoku":
                    extra = f" | cell_acc={row['mean_cell_acc'] * 100:5.2f}%"
                print(
                    f"[{task:9s} | len={total_len:3d} | NFE={nfe:3d}] "
                    f"acc={row['accuracy'] * 100:5.2f}% ({correct}/{len(records)}) "
                    f"| fmt_valid={row['format_valid_rate'] * 100:5.2f}%{extra} | time={elapsed:.1f}s",
                    flush=True,
                )

                sample_file = args.out_dir / f"samples_{task}_len{total_len}_nfe{nfe}.jsonl"
                with sample_file.open("w", encoding="utf-8") as f:
                    for item in sample_logs:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Save raw JSON summary
    (args.out_dir / "results_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Optionally merge GSM8K zero-shot summary for combined 4-task macro table & 2x2 plot
    combined_rows = list(summary_rows)
    has_gsm8k = False
    if args.gsm8k_summary and args.gsm8k_summary.is_file():
        gsm_raw = json.loads(args.gsm8k_summary.read_text(encoding="utf-8"))
        for r in gsm_raw:
            item = dict(r)
            item["task"] = "gsm8k"
            item.setdefault("format_valid_rate", item.get("exec_valid_rate", 0.0))
            combined_rows.append(item)
        has_gsm8k = True

    # Write Markdown report
    md_lines = [
        "# Zero-Shot S-FLM TinyGSM MDLM Sweep (MATH500 / Countdown / Sudoku)",
        "",
        f"- **Checkpoint**: `{args.checkpoint}` (EMA={not args.no_ema}, NO fine-tuning)",
        f"- **Sampler**: `{args.sampler}` (`temperature={args.temperature}`, `seed={args.seed}`)",
        f"- **Grid**: `max_length ∈ {args.lengths}` × `NFE ∈ {args.nfes}`",
        "",
        "## Prompt Formats",
    ]
    for task in args.tasks:
        md_lines.append(f"- **{task}**: `{prompt_notes[task]}`")

    for task in args.tasks:
        md_lines.extend(
            [
                "",
                f"## {TASK_LABELS.get(task, task.upper())}",
                "",
                "| `max_length` | `NFE` | Accuracy | Correct / Total | Format / Exec Valid | Time (s) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in [x for x in summary_rows if x["task"] == task]:
            md_lines.append(
                f"| {r['total_length']} | {r['nfe']} | **{r['accuracy']*100:.2f}%** "
                f"| {r['num_correct']}/{r['num_samples']} | {r['format_valid_rate']*100:.2f}% | {r['elapsed_sec']:.1f} |"
            )

    # Combined grid table across all available tasks
    grid_tasks = (["gsm8k"] if has_gsm8k else []) + list(args.tasks)
    lookup = {(r["task"], int(r["total_length"]), int(r["nfe"])): r for r in combined_rows}
    md_lines.extend(
        [
            "",
            "## Combined Parameter Group Comparison",
            "",
            "| `max_length` | `NFE` | " + " | ".join(t.upper() for t in grid_tasks) + " | Macro Avg |",
            "|---:|---:|" + "---:|" * (len(grid_tasks) + 1),
        ]
    )
    best_macro = (-1.0, None, None)
    for length in args.lengths:
        for nfe in args.nfes:
            vals = []
            cells = []
            for t in grid_tasks:
                row = lookup.get((t, length, nfe))
                if row is not None:
                    acc_pct = float(row["accuracy"]) * 100.0
                    vals.append(acc_pct)
                    cells.append(f"{acc_pct:.2f}%")
                else:
                    cells.append("—")
            macro = sum(vals) / max(len(vals), 1)
            if macro > best_macro[0]:
                best_macro = (macro, length, nfe)
            md_lines.append(f"| {length} | {nfe} | " + " | ".join(cells) + f" | **{macro:.2f}%** |")

    md_lines.extend(
        [
            "",
            f"**Best Macro Parameter Group**: `max_length={best_macro[1]}`, `NFE={best_macro[2]}` "
            f"(Macro Avg = **{best_macro[0]:.2f}%**)",
        ]
    )
    (args.out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate plots
    p1 = plot_three_tasks_curves(summary_rows, args.tasks, args.out_dir / "three_tasks_nfe_curves.png")
    print(f"\nSaved plot: {p1}", flush=True)
    if has_gsm8k:
        p2 = plot_four_tasks_overview(
            combined_rows,
            nfes=args.nfes,
            lengths=args.lengths,
            out_path=args.out_dir / "four_tasks_overview.png",
        )
        print(f"Saved plot: {p2}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
