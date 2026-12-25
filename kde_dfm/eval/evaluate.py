"""Evaluate S-FLM / LLaDA on the four-task benchmark and save metrics + case study.

Outputs saved under ``--output-dir`` (default ``runs/eval_sflm_baseline``):
  - ``metrics.json``       : Full per-task and overall metrics + runtime/VRAM stats
  - ``summary.md``         : Markdown summary table of all metrics
  - ``predictions.jsonl``  : Every evaluated sample with prompt, response, reward
  - ``case_study_20.jsonl``: 20 balanced examples (5 per task) in JSONL
  - ``case_study_20.md``   : 20 readable case-study examples in Markdown
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import math
import os
import re
import signal
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..data.datasets import (
    DEFAULT_DATA_DIR,
    extract_countdown_expression,
    load_task_pools,
    save_jsonl,
    score_response,
)
from ..data.mixture import TASK_ORDER
from ..models.sflm import SFLMConfig, SFLMMDLMAdapter
from ..rewards.math import extract_final_answer, normalize_answer
from ..rewards.sudoku import parse_grid


def pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Unbiased pass@k estimator used for diversity/collapse checks."""

    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if not 0 <= num_correct <= num_samples:
        raise ValueError("num_correct must be in [0, num_samples]")
    if k <= 0 or k > num_samples:
        raise ValueError("k must be in [1, num_samples]")
    if num_samples - num_correct < k:
        return 1.0
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k)


def _safe_eval_ast_expr(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return float(env[node.id])
    if isinstance(node, ast.UnaryOp):
        val = _safe_eval_ast_expr(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
    if isinstance(node, ast.BinOp):
        left = _safe_eval_ast_expr(node.left, env)
        right = _safe_eval_ast_expr(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div) and right != 0:
            return left / right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        if isinstance(node.op, ast.Mod) and right != 0:
            return left % right
        if isinstance(node.op, ast.Pow) and abs(right) <= 12:
            return left**right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        args = [_safe_eval_ast_expr(a, env) for a in node.args]
        if fn == "abs" and len(args) == 1:
            return abs(args[0])
        if fn == "round" and len(args) in (1, 2):
            return float(round(args[0], int(args[1])) if len(args) == 2 else round(args[0]))
        if fn == "int" and len(args) == 1:
            return float(int(args[0]))
        if fn == "float" and len(args) == 1:
            return float(args[0])
        if fn in ("min", "max") and args:
            return float(min(args) if fn == "min" else max(args))
    raise ValueError("Unsupported AST expression")


class _ExecTimeout(Exception):
    """Raised when sandboxed TinyGSM Python execution exceeds timeout."""


def _exec_timeout_handler(signum, frame):
    raise _ExecTimeout()


@contextlib.contextmanager
def _sandbox_time_limit(timeout_s: float):
    """Apply POSIX SIGALRM execution timeout on Linux (no-op on Windows)."""

    has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    old_handler = None
    if has_alarm:
        old_handler = signal.signal(signal.SIGALRM, _exec_timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)


def _extract_sandbox_code(text: str) -> str:
    """Extract executable TinyGSM Python function and trim trailing syntax errors."""

    fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    idx = text.find("def ")
    if idx != -1:
        text = text[idx:]
    text = text.strip()
    if not text or "\x00" in text:
        return ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            compile(text, "<sample>", "exec")
            return text
        except (SyntaxError, ValueError, RecursionError) as err:
            lineno = getattr(err, "lineno", None)
            if lineno is None or lineno <= 1:
                return ""
            candidate = "\n".join(text.splitlines()[: lineno - 1]).strip()
            if not candidate:
                return ""
            try:
                compile(candidate, "<sample>", "exec")
                return candidate
            except (SyntaxError, ValueError, RecursionError):
                return ""


def _sandbox_exec_tinygsm(code_text: str, timeout_s: float = 1.0) -> str | None:
    """Execute generated ``def simple_math_problem()`` safely (matching official s-flm sandbox)."""

    code = _extract_sandbox_code(code_text)
    if not code:
        return None
    safe_builtins: dict[str, Any] = {
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "round": round,
        "list": list,
        "tuple": tuple,
        "print": print,
    }

    def _limited_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "math":
            return __import__(name, globals, locals, fromlist, level)
        raise ImportError(f"Blocked import: {name}")

    safe_builtins["__import__"] = _limited_import
    ns: dict[str, Any] = {"__builtins__": safe_builtins, "math": math}
    stdout = io.StringIO()
    try:
        with _sandbox_time_limit(timeout_s):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    exec(code, ns, ns)
            fn = ns.get("simple_math_problem")
            if fn is None:
                callables = [
                    v for k, v in ns.items() if callable(v) and k not in {"__builtins__", "math"}
                ]
                fn = callables[0] if callables else None
            if fn is None:
                return None
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                out = fn()
    except (_ExecTimeout, Exception):
        return None

    if isinstance(out, bool) or out is None:
        return None
    if isinstance(out, (int, np.integer)):
        iv = int(out)
        return None if iv.bit_length() > 1000 else str(iv)
    if isinstance(out, (float, np.floating)):
        fv = float(out)
        if not math.isfinite(fv):
            return None
        return str(int(round(fv))) if abs(fv - round(fv)) < 1e-6 else f"{fv:.6g}"
    if isinstance(out, str):
        m = re.search(r"[-+]?\$?\d[\d,]*\.?\d*", out)
        if not m:
            return None
        s = m.group(0).replace(",", "").replace("$", "")
        try:
            fv = float(s)
        except ValueError:
            return None
        if not math.isfinite(fv):
            return None
        return str(int(round(fv))) if abs(fv - round(fv)) < 1e-6 else f"{fv:.6g}"
    return None


def safe_eval_tinygsm_python(code_text: str) -> str | None:
    """Safely evaluate TinyGSM Python snippets via restricted sandbox with AST fallback.

    Args:
        code_text: Generated model response containing a Python math function or body.

    Returns:
        Normalized numeric answer string if executable and finite, otherwise ``None``.
    """

    snippet = code_text.strip()
    if not snippet or "\x00" in snippet:
        return None

    if "def " in snippet:
        sandbox_ans = _sandbox_exec_tinygsm(snippet, timeout_s=1.0)
        if sandbox_ans is not None:
            return sandbox_ans

    # Wrap indented body inside a dummy function if needed (supports body-only snippets)
    if not snippet.startswith("def "):
        indented = "\n".join("    " + line if line.strip() else "" for line in snippet.splitlines())
        candidate = f"def _f():\n{indented}\n"
    else:
        candidate = snippet
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(candidate)
    except (SyntaxError, ValueError, RecursionError):
        return None

    func_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_nodes:
        return None

    env: dict[str, float] = {}
    ret_val: float | None = None
    try:
        for stmt in func_nodes[0].body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue  # docstring
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                env[stmt.targets[0].id] = _safe_eval_ast_expr(stmt.value, env)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                cur = env[stmt.target.id]
                rhs = _safe_eval_ast_expr(stmt.value, env)
                if isinstance(stmt.op, ast.Add):
                    env[stmt.target.id] = cur + rhs
                elif isinstance(stmt.op, ast.Sub):
                    env[stmt.target.id] = cur - rhs
                elif isinstance(stmt.op, ast.Mult):
                    env[stmt.target.id] = cur * rhs
                elif isinstance(stmt.op, ast.Div) and rhs != 0:
                    env[stmt.target.id] = cur / rhs
                else:
                    return None
            elif isinstance(stmt, ast.Return) and stmt.value is not None:
                ret_val = _safe_eval_ast_expr(stmt.value, env)
                break
    except Exception:
        return None

    if ret_val is None or not math.isfinite(ret_val):
        return None
    if abs(ret_val - round(ret_val)) < 1e-6:
        return str(int(round(ret_val)))
    return f"{ret_val:.6g}"


def format_prompt_for_sflm(task: str, record: dict[str, Any]) -> str:
    """Format prompt to match official ``jdeschena/s-flm`` TinyGSM MDLM pretraining format.

    Uses the literal two-character separator ``\\n`` (token IDs ``[76, 94]`` from official
    single-quoted YAML ``separator: '\\n'``) so ``mdlm.ckpt`` natively generates
    ``def simple_math_problem() -> int: ...``.
    """

    if task == "gsm8k":
        return f'{str(record["question"]).strip()}\\n'
    if task == "math500":
        return f'{str(record["problem"]).strip()}\\n'
    return str(record["prompt"])


def evaluate_prediction(task: str, response: str, record: dict[str, Any]) -> dict[str, Any]:
    """Compute text reward, safe Python-AST reward (for math), and format validity."""

    text_reward = float(score_response(task, response, record))
    code_answer: str | None = None
    code_reward = 0.0
    extracted = ""
    format_valid = False

    if task in {"gsm8k", "math500"}:
        extracted = extract_final_answer(response)
        code_answer = safe_eval_tinygsm_python(response)
        ref = str(record["reference"])
        if code_answer is not None:
            ref_clean = ref.replace(",", "").replace("$", "").strip()
            try:
                code_reward = float(abs(float(code_answer) - float(ref_clean)) <= 1e-3)
            except (ValueError, OverflowError):
                code_reward = float(normalize_answer(code_answer) == normalize_answer(ref))
            format_valid = True
        elif extracted and any(ch.isdigit() for ch in extracted):
            format_valid = True
        combined_reward = max(text_reward, code_reward)
    elif task == "countdown":
        extracted = extract_countdown_expression(response)
        format_valid = bool(extracted and any(op in extracted for op in "+-*/"))
        combined_reward = text_reward
    elif task == "sudoku":
        try:
            parse_grid(response)
            format_valid = True
        except ValueError:
            format_valid = False
        extracted = "".join(ch for ch in response if ch.isdigit())[:81]
        combined_reward = text_reward
    else:
        combined_reward = text_reward

    return {
        "reward": combined_reward,
        "text_reward": text_reward,
        "code_reward": code_reward,
        "code_answer": code_answer,
        "extracted_answer": extracted,
        "format_valid": format_valid,
    }


def select_case_study_examples(
    predictions_by_task: dict[str, list[dict[str, Any]]],
    total_cases: int = 20,
) -> list[dict[str, Any]]:
    """Select balanced case-study examples (5 per task, mixing successes & failures)."""

    tasks = [t for t in TASK_ORDER if t in predictions_by_task and predictions_by_task[t]]
    if not tasks:
        return []
    per_task = max(1, total_cases // len(tasks))
    selected: list[dict[str, Any]] = []
    for task in tasks:
        rows = predictions_by_task[task]
        correct = [r for r in rows if r["reward"] >= 1.0]
        wrong = [r for r in rows if r["reward"] < 1.0]
        # Take up to 3 correct + remaining wrong (or vice versa) so both behaviors show up
        take_correct = correct[: min(3, per_task)]
        take_wrong = wrong[: per_task - len(take_correct)]
        chosen = take_correct + take_wrong
        if len(chosen) < per_task:
            seen_ids = {r["prompt_id"] for r in chosen}
            chosen.extend([r for r in rows if r["prompt_id"] not in seen_ids][: per_task - len(chosen)])
        selected.extend(chosen[:per_task])
    return selected[:total_cases]


def write_summary_markdown(metrics: dict[str, Any], path: Path) -> None:
    adapter_note = (
        f" + adapter `{metrics['model']['adapter_path']}`"
        if metrics["model"].get("adapter_path")
        else ""
    )
    world_size = int(metrics["runtime"].get("world_size", 1))
    title = (
        "# S-FLM Flow-GRPO Evaluation Report"
        if metrics["model"].get("adapter_path")
        else "# S-FLM Baseline Evaluation Report"
    )
    lines = [
        title,
        "",
        f"- **Model**: `{metrics['model']['checkpoint']}`{adapter_note} "
        f"({metrics['model']['dtype']}, `{metrics['model']['gpu_name']}` x {world_size})",
        f"- **Sampling**: `denoising_steps={metrics['sampling']['denoising_steps']}`, "
        f"`max_new_tokens={metrics['sampling']['max_new_tokens']}`, "
        f"`remasking={metrics['sampling']['remasking']}`, `batch_size={metrics['sampling']['batch_size']}`",
        f"- **Peak VRAM**: `{metrics['runtime']['peak_vram_mb']:.1f} MB` | "
        f"**Total Wall Time**: `{metrics['runtime']['total_sec']:.1f} s`",
        "",
        "## Per-Task Metrics",
        "",
        "| Task | N | pass@1 | text_pass@1 | code_exec_pass@1 | pass@4 (stoch) | format_valid | avg_tokens | latency (s/sample) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, m in metrics["tasks"].items():
        p4 = f"{m['pass_at_4']:.4f}" if m.get("pass_at_4") is not None else "—"
        lines.append(
            f"| **{task}** | {m['num_samples']} | {m['pass_at_1']:.4f} | "
            f"{m['text_pass_at_1']:.4f} | {m['code_exec_pass_at_1']:.4f} | {p4} | "
            f"{m['format_valid_rate']:.4f} | {m['avg_response_tokens']:.1f} | "
            f"{m['avg_latency_sec']:.2f} |"
        )
    ov = metrics["overall"]
    p4_ov = f"{ov['pass_at_4']:.4f}" if ov.get("pass_at_4") is not None else "—"
    lines.append(
        f"| **Macro Avg** | {ov['total_samples']} | **{ov['pass_at_1']:.4f}** | "
        f"{ov['text_pass_at_1']:.4f} | {ov['code_exec_pass_at_1']:.4f} | {p4_ov} | "
        f"{ov['format_valid_rate']:.4f} | {ov['avg_response_tokens']:.1f} | "
        f"{ov['avg_latency_sec']:.2f} |"
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_case_study_markdown(cases: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# S-FLM Baseline Case Study (20 Examples)",
        "",
        "Each example shows the task prompt, ground-truth reference, S-FLM model output, "
        "extracted/executed answer, and exact reward.",
        "",
    ]
    for idx, c in enumerate(cases, start=1):
        status = "PASS" if c["reward"] >= 1.0 else "FAIL"
        lines.extend(
            [
                f"## Case {idx:02d} — `{c['task']}` | `{c['prompt_id']}` | **{status}** (reward={c['reward']:.1f})",
                "",
                "**Prompt:**",
                "```text",
                c["prompt_used"].strip(),
                "```",
                "",
                "**Model Response:**",
                "```text",
                c["response"].strip() or "<empty>",
                "```",
                "",
                f"- **Reference**: `{c['reference_display']}`",
                f"- **Extracted (text)**: `{c['extracted_answer']}`",
                f"- **Executed (Python AST)**: `{c['code_answer']}`",
                f"- **Format Valid**: `{c['format_valid']}` | **Text Reward**: `{c['text_reward']:.1f}` | **Code Reward**: `{c['code_reward']:.1f}`",
                "",
                "---",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _init_eval_distributed() -> tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0, 1, 0

    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if world_size <= 1:
        return rank, 1, local_rank
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return rank, world_size, local_rank


def evaluate(config: dict[str, Any]) -> dict[str, Any]:
    import torch

    rank, world_size, local_rank = _init_eval_distributed()
    is_main = rank == 0

    t_start = time.time()
    torch.manual_seed(int(config.get("seed", 42)) + rank)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(local_rank)

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    dtype = str(config.get("torch_dtype", "bfloat16" if torch.cuda.is_available() else "float32"))
    checkpoint = str(config.get("checkpoint", "checkpoints/base/sflm/tinygsm/mdlm.ckpt"))
    adapter_path = config.get("adapter_path", None)
    data_dir = Path(config.get("data_dir", DEFAULT_DATA_DIR))
    split = str(config.get("split", "test"))
    output_dir = Path(config.get("output_dir", "runs/eval_sflm_baseline"))
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = tuple(config.get("benchmarks", TASK_ORDER))
    samples_per_task = int(config.get("samples_per_task", 50))
    batch_size = int(config.get("batch_size", 8))
    denoising_steps = int(config.get("denoising_steps", 64))
    max_new_tokens = int(config.get("max_new_tokens", 192))
    task_max_new_tokens = {
        str(k): int(v) for k, v in (config.get("task_max_new_tokens") or {}).items()
    }
    block_length = config.get("block_length", None)
    temperature = float(config.get("temperature", 0.0))
    remasking = str(config.get("remasking", "random"))
    use_tinygsm_format = bool(config.get("use_tinygsm_format", True))
    pass_k_prompts = int(config.get("pass_at_k_prompts", 10))
    pass_k_samples = int(config.get("pass_at_k_samples", 4))
    case_study_count = int(config.get("case_study_count", 20))

    pools = load_task_pools(data_dir=data_dir, split=split, tasks=benchmarks)

    use_ema = bool(config.get("use_ema", False))
    prepend_bos = bool(config.get("prepend_bos", False))
    max_total_length = int(config.get("max_total_length", 512))

    adapter = SFLMMDLMAdapter(
        SFLMConfig(
            checkpoint=checkpoint,
            adapter_path=adapter_path,
            lora_enabled=False,
            torch_dtype=dtype,
            device=device,
            use_ema=use_ema,
            prepend_bos=prepend_bos,
            max_total_length=max_total_length,
        )
    )
    t_load = time.time()
    adapter.load()
    load_sec = time.time() - t_load
    if is_main:
        adapter_info = f" + adapter={adapter_path}" if adapter_path else ""
        print(
            f"[S-FLM] Loaded {checkpoint}{adapter_info} on {device} ({dtype}, world_size={world_size}) "
            f"in {load_sec:.2f}s",
            flush=True,
        )

    all_predictions: list[dict[str, Any]] = []
    predictions_by_task: dict[str, list[dict[str, Any]]] = {}
    task_metrics: dict[str, dict[str, Any]] = {}

    for task in benchmarks:
        pool = pools[task]
        subset = pool[:samples_per_task] if samples_per_task > 0 else pool
        indexed_subset = list(enumerate(subset))
        rank_subset = indexed_subset[rank::world_size]
        # Length-sort per-rank shard so batches have minimal prompt padding, then restore order
        rank_subset.sort(
            key=lambda pair: len(
                format_prompt_for_sflm(task, pair[1])
                if use_tinygsm_format
                else str(pair[1]["prompt"])
            )
        )
        task_new_tokens = int(task_max_new_tokens.get(task, max_new_tokens))
        local_task_preds: list[tuple[int, dict[str, Any]]] = []
        t_task = time.time()

        for start in range(0, len(rank_subset), batch_size):
            batch_pairs = rank_subset[start : start + batch_size]
            batch_indices = [idx for idx, _ in batch_pairs]
            batch_records = [rec for _, rec in batch_pairs]
            batch_prompts = [
                format_prompt_for_sflm(task, r) if use_tinygsm_format else str(r["prompt"])
                for r in batch_records
            ]
            outputs = adapter.generate_batch(
                batch_prompts,
                max_new_tokens=task_new_tokens,
                denoising_steps=denoising_steps,
                block_length=block_length,
                temperature=temperature,
                remasking=remasking,
            )
            for orig_idx, rec, prompt_used, out in zip(
                batch_indices, batch_records, batch_prompts, outputs
            ):
                scored = evaluate_prediction(task, out["response_text"], rec)
                ref_display = (
                    rec.get("reference")
                    or rec.get("reference_expression")
                    or (f"target={rec['target']}" if "target" in rec else "9x9_grid")
                )
                pred_row = {
                    "task": task,
                    "prompt_id": rec["prompt_id"],
                    "prompt_used": prompt_used,
                    "response": out["response_text"],
                    "response_token_count": len(out["response_token_ids"]),
                    "reference_display": str(ref_display),
                    **scored,
                }
                local_task_preds.append((orig_idx, pred_row))

        # Stochastic pass@k on a subset of prompts (also sharded across GPUs)
        local_pass4: list[float] = []
        local_stoch_p1: list[float] = []
        if pass_k_prompts > 0 and pass_k_samples >= 4:
            pk_slice = subset[:pass_k_prompts][rank::world_size]
            for rec in pk_slice:
                prompt_used = (
                    format_prompt_for_sflm(task, rec) if use_tinygsm_format else str(rec["prompt"])
                )
                stoch_outs = adapter.generate_batch(
                    [prompt_used] * pass_k_samples,
                    max_new_tokens=task_new_tokens,
                    denoising_steps=denoising_steps,
                    block_length=block_length,
                    temperature=1.0,
                    remasking=remasking,
                )
                correct_cnt = sum(
                    int(evaluate_prediction(task, o["response_text"], rec)["reward"] >= 1.0)
                    for o in stoch_outs
                )
                local_pass4.append(pass_at_k(pass_k_samples, correct_cnt, 4))
                local_stoch_p1.append(pass_at_k(pass_k_samples, correct_cnt, 1))

        if world_size > 1:
            import torch.distributed as dist

            gathered_preds: list[list[tuple[int, dict[str, Any]]]] = [None] * world_size  # type: ignore[list-item]
            gathered_p4: list[list[float]] = [None] * world_size  # type: ignore[list-item]
            gathered_sp1: list[list[float]] = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(gathered_preds, local_task_preds)
            dist.all_gather_object(gathered_p4, local_pass4)
            dist.all_gather_object(gathered_sp1, local_stoch_p1)
            merged_pairs = [pair for shard in gathered_preds for pair in shard]
            merged_pairs.sort(key=lambda pair: pair[0])
            task_preds = [row for _, row in merged_pairs]
            pass4_scores = [v for shard in gathered_p4 for v in shard]
            stoch_p1_scores = [v for shard in gathered_sp1 for v in shard]
        else:
            local_task_preds.sort(key=lambda pair: pair[0])
            task_preds = [row for _, row in local_task_preds]
            pass4_scores = local_pass4
            stoch_p1_scores = local_stoch_p1

        task_elapsed = time.time() - t_task
        all_predictions.extend(task_preds)
        predictions_by_task[task] = task_preds
        n = len(task_preds)
        avg_tokens = float(np.mean([p["response_token_count"] for p in task_preds])) if n else 0.0
        tm = {
            "num_samples": n,
            "pass_at_1": float(np.mean([p["reward"] for p in task_preds])) if n else 0.0,
            "text_pass_at_1": float(np.mean([p["text_reward"] for p in task_preds])) if n else 0.0,
            "code_exec_pass_at_1": float(np.mean([p["code_reward"] for p in task_preds])) if n else 0.0,
            "format_valid_rate": float(np.mean([float(p["format_valid"]) for p in task_preds])) if n else 0.0,
            "stochastic_pass_at_1": float(np.mean(stoch_p1_scores)) if stoch_p1_scores else None,
            "pass_at_4": float(np.mean(pass4_scores)) if pass4_scores else None,
            "pass_at_k_prompts": len(pass4_scores),
            "avg_response_tokens": avg_tokens,
            "elapsed_sec": round(task_elapsed, 2),
            "avg_latency_sec": round(task_elapsed / max(n, 1), 3),
            "throughput_tok_per_sec": round((avg_tokens * n) / max(task_elapsed, 1e-6), 1),
        }
        task_metrics[task] = tm
        if is_main:
            print(
                f"[{task}] N={n} | pass@1={tm['pass_at_1']:.4f} "
                f"(text={tm['text_pass_at_1']:.4f}, code={tm['code_exec_pass_at_1']:.4f}) | "
                f"pass@4={tm['pass_at_4']} | fmt={tm['format_valid_rate']:.3f} | "
                f"{tm['elapsed_sec']}s",
                flush=True,
            )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(local_rank) / 1e6)
        if torch.cuda.is_available()
        else 0.0
    )
    total_sec = time.time() - t_start

    p4_vals = [m["pass_at_4"] for m in task_metrics.values() if m["pass_at_4"] is not None]
    overall = {
        "total_samples": sum(m["num_samples"] for m in task_metrics.values()),
        "pass_at_1": float(np.mean([m["pass_at_1"] for m in task_metrics.values()])),
        "text_pass_at_1": float(np.mean([m["text_pass_at_1"] for m in task_metrics.values()])),
        "code_exec_pass_at_1": float(
            np.mean([m["code_exec_pass_at_1"] for m in task_metrics.values()])
        ),
        "format_valid_rate": float(
            np.mean([m["format_valid_rate"] for m in task_metrics.values()])
        ),
        "pass_at_4": float(np.mean(p4_vals)) if p4_vals else None,
        "avg_response_tokens": float(
            np.mean([m["avg_response_tokens"] for m in task_metrics.values()])
        ),
        "avg_latency_sec": float(
            np.mean([m["avg_latency_sec"] for m in task_metrics.values()])
        ),
    }

    report = {
        "model": {
            "family": "sflm_mdlm",
            "checkpoint": checkpoint,
            "adapter_path": str(adapter_path) if adapter_path else None,
            "device": device,
            "gpu_name": torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu",
            "dtype": dtype,
        },
        "sampling": {
            "split": split,
            "samples_per_task": samples_per_task,
            "batch_size": batch_size,
            "denoising_steps": denoising_steps,
            "max_new_tokens": max_new_tokens,
            "block_length": block_length,
            "temperature": temperature,
            "remasking": remasking,
            "use_tinygsm_format": use_tinygsm_format,
            "pass_at_k_prompts": pass_k_prompts,
            "pass_at_k_samples": pass_k_samples,
        },
        "runtime": {
            "world_size": world_size,
            "load_sec": round(load_sec, 2),
            "total_sec": round(total_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        },
        "tasks": task_metrics,
        "overall": overall,
    }

    if is_main:
        (output_dir / "metrics.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        write_summary_markdown(report, output_dir / "summary.md")
        save_jsonl(output_dir / "predictions.jsonl", all_predictions)

        cases = select_case_study_examples(predictions_by_task, total_cases=case_study_count)
        save_jsonl(output_dir / "case_study_20.jsonl", cases)
        write_case_study_markdown(cases, output_dir / "case_study_20.md")

        print(f"\nSaved evaluation report to: {output_dir}", flush=True)

    if world_size > 1:
        import torch.distributed as dist

        dist.barrier()
        dist.destroy_process_group()

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval/sflm_sft_a30.yaml"),
        help="Evaluation YAML config",
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--samples-per-task", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--denoising-steps", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--remasking", type=str, default=None)
    parser.add_argument("--use-tinygsm-format", dest="use_tinygsm_format", action="store_true", default=None)
    parser.add_argument("--no-tinygsm-format", dest="use_tinygsm_format", action="store_false")
    parser.add_argument("--pass-at-k-prompts", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if args.checkpoint is not None:
        config["checkpoint"] = str(args.checkpoint)
    if args.adapter_path is not None:
        config["adapter_path"] = str(args.adapter_path)
    if args.split is not None:
        config["split"] = args.split
    if args.samples_per_task is not None:
        config["samples_per_task"] = args.samples_per_task
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.denoising_steps is not None:
        config["denoising_steps"] = args.denoising_steps
    if args.max_new_tokens is not None:
        config["max_new_tokens"] = args.max_new_tokens
    if args.temperature is not None:
        config["temperature"] = args.temperature
    if args.remasking is not None:
        config["remasking"] = args.remasking
    if args.use_tinygsm_format is not None:
        config["use_tinygsm_format"] = args.use_tinygsm_format
    if args.pass_at_k_prompts is not None:
        config["pass_at_k_prompts"] = args.pass_at_k_prompts
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)

    if args.dry_run:
        print(f"Evaluation config OK: {args.config}")
        return 0
    evaluate(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
