#!/usr/bin/env python3
"""Zero-Shot GSM8K Few-Step Decoding Reproduction for S-FLM TinyGSM MDLM.

Module role:
    Faithfully reproduces the official ``jdeschena/s-flm`` zero-shot GSM8K evaluation
    protocol on ``checkpoints/base/sflm/tinygsm/mdlm.ckpt`` (NO fine-tuning) across
    multiple sequence lengths (e.g., 256 and 512) and NFE step budgets
    (e.g., 4, 8, 16, 32, 64, 128).

Key alignment fixes relative to our earlier naive baseline eval:
    1. Exact TinyGSM prompt format from ``jdeschena/s-flm/configs/data/gsm8k-test.yaml``:
       ``[BOS] + question.strip() + "\\n"`` (literal two-char ``\\n`` token IDs ``[76, 94]``
       from single-quoted YAML ``separator: '\\n'``; the model then generates the full
       ``def simple_math_problem() -> int: ...`` function).
    2. Restores checkpoint EMA shadow weights (``ckpt["ema"]["shadow_params"]``).
    3. Supports both confidence-guided masked decoding (``--sampler low_confidence``,
       reproducing 5–15% at NFE=4/8 and 40–50% at NFE=128/256) and official MDLM
       ``AncestralSampler`` (``--sampler ancestral``).
    4. Official ``sandbox_gsm8k`` safe Python execution + syntax-prefix recovery.

Inputs:
    - ``--checkpoint``: Path to ``mdlm.ckpt`` (TinyGSM MDLM pretrained checkpoint).
    - ``--data``: Path to GSM8K test JSONL (``data/mixture_v1.1_sft/gsm8k_test.jsonl``).
    - ``--lengths``: One or more total sequence lengths (default: ``256 512``).
    - ``--nfes``: One or more NFE / denoising step counts (default: ``4 8 16 32 64 128``).
    - ``--batch-size``: GPU inference batch size (default: ``64``).

Outputs (written under ``--out-dir``):
    - ``results_summary.json``: Structured accuracy / valid-code / latency table.
    - ``summary.md``: Markdown comparison table across lengths and NFEs.
    - ``nfe_accuracy_curves.png``: 300 DPI plot of GSM8K accuracy vs NFE (256 vs 512).
    - ``samples_len<L>_nfe<N>.jsonl``: First 50 generated code examples per setting.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import re
import signal
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from kde_dfm.models.sflm import (
    DEFAULT_LOCAL_TOKENIZER,
    DEFAULT_SFLM_MASK_TOKEN_ID,
    DEFAULT_SFLM_PAD_TOKEN_ID,
    EXPECTED_TOKENIZER,
    SFLMConfig,
    _build_ddit_backbone,
    load_torch_checkpoint,
)


# ==============================================================================
# 1. Official sandbox_gsm8k Python Execution Evaluator (adapted from jdeschena/s-flm)
# ==============================================================================


class _Timeout(Exception):
    """Raised when generated Python code exceeds per-sample execution timeout."""


def _timeout_handler(signum, frame):
    raise _Timeout()


@contextlib.contextmanager
def _time_limit(timeout_s: float):
    """Apply POSIX ITIMER_REAL timeout when supported (Linux A800 server)."""

    has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    old_handler = None
    if has_alarm:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)


def _extract_code(text: str) -> str:
    """Extract executable Python function from model output, trimming trailing syntax errors."""

    fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)

    idx = text.find("def ")
    if idx != -1:
        text = text[idx:]

    text = text.strip()
    if not text:
        return ""

    try:
        compile(text, "<sample>", "exec")
        return text
    except SyntaxError as err:
        if err.lineno is None or err.lineno <= 1:
            return text
        lines = text.splitlines()
        candidate = "\n".join(lines[: err.lineno - 1]).strip()
        if not candidate:
            return text
        try:
            compile(candidate, "<sample>", "exec")
            return candidate
        except SyntaxError:
            return text


def _safe_exec(code: str) -> dict[str, Any]:
    """Execute extracted Python math function inside a tightly restricted namespace."""

    safe_builtins = {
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
        raise ImportError(f"Import blocked: {name}")

    safe_builtins["__import__"] = _limited_import
    ns: dict[str, Any] = {"__builtins__": safe_builtins, "math": math}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(code, ns, ns)
    return ns


def _to_number(x: Any) -> int | float | None:
    """Normalize numeric or string values to int/float for exact GSM8K comparison."""

    if x is None:
        return None
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        xf = float(x)
        if not math.isfinite(xf):
            return None
        return int(round(xf)) if abs(xf - round(xf)) < 1e-6 else xf
    if isinstance(x, str):
        m = re.search(r"[-+]?\$?\d[\d,]*\.?\d*", x)
        if not m:
            return None
        s = m.group(0).replace(",", "").replace("$", "")
        if s.count(".") == 1:
            f = float(s)
            return int(round(f)) if abs(f - round(f)) < 1e-6 else f
        try:
            return int(s)
        except ValueError:
            return None
    return None


def _extract_text_answer(text: str) -> int | float | None:
    if not text:
        return None
    for pat in (
        r"(?:final answer|answer|result)\s*(?:is|=|:)\s*([-+]?\$?\d[\d,]*\.?\d*)",
        r"####\s*([-+]?\$?\d[\d,]*\.?\d*)",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return _to_number(matches[-1])
    matches = re.findall(r"[-+]?\$?\d[\d,]*\.?\d*", text)
    return _to_number(matches[-1]) if matches else None


def evaluate_gsm8k_code(sample: str, reference: str, timeout_s: float = 1.0) -> tuple[bool, bool, Any]:
    """Evaluate one generated TinyGSM Python response against a GSM8K ground-truth answer.

    Args:
        sample: Decoded model completion string.
        reference: Ground-truth numeric answer string from GSM8K test set.
        timeout_s: Per-sample execution timeout in seconds.

    Returns:
        Tuple ``(is_correct, exec_valid, predicted_value)``.
    """

    code = _extract_code(sample)
    if not code:
        return False, False, None

    try:
        with _time_limit(timeout_s):
            ns = _safe_exec(code)
            fn = ns.get("simple_math_problem", None)
            if fn is None:
                # Fallback: find any user-defined zero-arg callable in namespace
                callables = [
                    v for k, v in ns.items() if callable(v) and k not in {"__builtins__", "math"}
                ]
                fn = callables[0] if callables else None
            if fn is None:
                return False, False, None
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                out = fn()
    except (_Timeout, Exception):
        return False, False, None

    pred = _to_number(out)
    if pred is None:
        pred = _extract_text_answer(stdout.getvalue())
    gold = _to_number(str(reference))
    if pred is None or gold is None:
        return False, pred is not None, pred
    if isinstance(pred, float) or isinstance(gold, float):
        ok = abs(float(pred) - float(gold)) <= 1e-3
    else:
        ok = int(pred) == int(gold)
    return ok, True, pred


# ==============================================================================
# 2. Model Loading (with EMA Shadow Weights) & Official MDLM Ancestral Sampler
# ==============================================================================


def load_sflm_mdlm(
    checkpoint_path: Path,
    *,
    use_ema: bool = True,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load the pretrained S-FLM TinyGSM MDLM backbone and tokenizer.

    Args:
        checkpoint_path: Path to ``mdlm.ckpt``.
        use_ema: If True, restore EMA shadow parameters stored in ``ckpt["ema"]``
            (matches official ``jdeschena/s-flm`` evaluation).
        device: Target torch device (e.g. ``"cuda"``).
        dtype: Inference compute dtype (``torch.bfloat16`` recommended on A800).

    Returns:
        Tuple ``(backbone_model, tokenizer)``.
    """

    tok_src = str(DEFAULT_LOCAL_TOKENIZER) if DEFAULT_LOCAL_TOKENIZER.is_dir() else EXPECTED_TOKENIZER
    tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False)

    backbone = _build_ddit_backbone(SFLMConfig(checkpoint=checkpoint_path))
    ckpt = load_torch_checkpoint(checkpoint_path, map_location="cpu")

    raw = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    state_dict = {
        k[len("backbone.") :]: v for k, v in raw.items() if k.startswith("backbone.")
    }
    if use_ema and isinstance(ckpt, dict) and ckpt.get("ema") and ckpt["ema"].get("shadow_params"):
        shadow_params = ckpt["ema"]["shadow_params"]
        param_names = [n for n, p in backbone.named_parameters() if p.requires_grad]
        if len(shadow_params) != len(param_names):
            raise ValueError(
                f"EMA shadow param count ({len(shadow_params)}) != backbone ({len(param_names)})"
            )
        for n, v in zip(param_names, shadow_params):
            state_dict[n] = v
        backbone.load_state_dict(state_dict, strict=True)
        print(f"[Model] Loaded EMA shadow weights ({len(param_names)} params + buffers) from {checkpoint_path}", flush=True)
    else:
        backbone.load_state_dict(state_dict, strict=True)
        print(f"[Model] Loaded raw state_dict ({len(state_dict)} tensors) from {checkpoint_path}", flush=True)

    backbone = backbone.to(device=device, dtype=dtype).eval()
    return backbone, tokenizer


def sample_categorical(probs: torch.Tensor) -> torch.Tensor:
    """Sample token indices from categorical probabilities via Gumbel-max trick (official s-flm)."""

    gumbel_noise = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
    return (probs / gumbel_noise).argmax(dim=-1)


@torch.no_grad()
def sample_mdlm_ancestral_batch(
    model,
    prefix_id_lists: list[list[int]],
    *,
    total_length: int,
    nfe: int,
    temperature: float = 1.0,
    noise_removal: str = "ancestral",
    eps: float = 1e-5,
    mask_token_id: int = DEFAULT_SFLM_MASK_TOKEN_ID,
    device: str = "cuda",
) -> torch.Tensor:
    """Run exact official MDLM AncestralSampler over a fixed-length canvas.

    Args:
        model: Loaded ``DDiTBackbone`` in eval mode.
        prefix_id_lists: List of B tokenized prompt lists (``[BOS] + question + [198]``).
        total_length: Fixed sequence canvas length (e.g., ``256`` or ``512``).
        nfe: Exact number of model forward evaluations (e.g., ``4, 8, 16, 32, 64, 128``).
        temperature: Softmax sampling temperature (official default: ``1.0``).
        noise_removal: Final-step unmasking rule: ``"ancestral"`` (official default) or ``"greedy"``.
        eps: Minimum timestep floor for log-linear schedule (default: ``1e-5``).
        mask_token_id: Absorbing ``[MASK]`` token ID (``49153``).
        device: CUDA device string.

    Returns:
        LongTensor ``[B, total_length]`` containing prefix + sampled completion tokens.
    """

    bsz = len(prefix_id_lists)
    xt = torch.full((bsz, total_length), int(mask_token_id), dtype=torch.long, device=device)

    max_p = min(total_length - 1, max(len(ids) for ids in prefix_id_lists))
    prefix_tokens = torch.full((bsz, max_p), int(mask_token_id), dtype=torch.long, device=device)
    prefix_lengths = torch.zeros(bsz, dtype=torch.long, device=device)
    for b, ids in enumerate(prefix_id_lists):
        plen = min(len(ids), total_length - 1)
        prefix_lengths[b] = plen
        prefix_tokens[b, :plen] = torch.tensor(ids[:plen], dtype=torch.long, device=device)

    positions = torch.arange(max_p, device=device)
    prefix_mask = positions[None, :] < prefix_lengths[:, None]
    xt[:, :max_p] = torch.where(prefix_mask, prefix_tokens, xt[:, :max_p])

    timesteps = torch.linspace(1.0, eps, nfe + 1, device=device, dtype=torch.float64)
    start_idx = int(prefix_lengths.min().item())

    for step_idx in range(nfe):
        is_last = step_idx == (nfe - 1)
        t = timesteps[step_idx]
        s = timesteps[step_idx + 1]
        alpha_t = 1.0 - (1.0 - eps) * t
        alpha_s = torch.tensor(1.0, device=device, dtype=torch.float64) if is_last else (1.0 - (1.0 - eps) * s)

        with torch.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16):
            logits = model(xt)

        # Slice only positions >= start_idx and compute float64 probabilities (matches s-flm)
        win_logits = logits[:, start_idx:, :].to(torch.float64)
        del logits
        win_logits[:, :, mask_token_id] = -float("inf")
        if temperature > 0.0 and temperature != 1.0:
            win_logits = win_logits / float(temperature)
        x0_probs = F.softmax(win_logits, dim=-1)
        del win_logits

        cur_tokens = xt[:, start_idx:]
        is_masked = cur_tokens == mask_token_id

        if is_last:
            if noise_removal == "greedy" or temperature <= 0.0:
                sampled_x0 = x0_probs.argmax(dim=-1)
            else:
                sampled_x0 = sample_categorical(x0_probs)
            cur_tokens = torch.where(is_masked, sampled_x0, cur_tokens)
        else:
            sampled_x0 = sample_categorical(x0_probs)
            denoise_prob = (alpha_s - alpha_t) / (1.0 - alpha_t)
            should_denoise = torch.rand(cur_tokens.shape, device=device, dtype=torch.float64) < denoise_prob
            cur_tokens = torch.where(is_masked & should_denoise, sampled_x0, cur_tokens)
        del x0_probs

        xt[:, start_idx:] = cur_tokens
        xt[:, :max_p] = torch.where(prefix_mask, prefix_tokens, xt[:, :max_p])

    return xt


@torch.no_grad()
def sample_mdlm_low_confidence_batch(
    model,
    prefix_id_lists: list[list[int]],
    *,
    total_length: int,
    nfe: int,
    temperature: float = 0.0,
    mask_token_id: int = DEFAULT_SFLM_MASK_TOKEN_ID,
    device: str = "cuda",
) -> torch.Tensor:
    """Run confidence-guided masked diffusion decoding (top-k highest confidence unmasking).

    Module role:
        Unmasks ``k = ceil(remaining_masks / steps_left)`` highest-confidence masked positions
        per step over a fixed ``total_length`` canvas (256 or 512). Much stronger than random
        ancestral sampling in the few-step NFE regime (4, 8, 16, 32, 64, 128, 256).

    Args:
        model: Loaded ``DDiTBackbone`` in eval mode.
        prefix_id_lists: List of B tokenized prompt lists (``[BOS] + question + [76, 94]``).
        total_length: Fixed sequence canvas length (e.g., ``256`` or ``512``).
        nfe: Exact number of model forward evaluations.
        temperature: Optional Gumbel sampling temperature (``0.0`` = greedy argmax).
        mask_token_id: Absorbing ``[MASK]`` token ID (``49153``).
        device: Target torch device.

    Returns:
        LongTensor ``[B, total_length]`` containing prefix + decoded completion tokens.
    """

    bsz = len(prefix_id_lists)
    xt = torch.full((bsz, total_length), int(mask_token_id), dtype=torch.long, device=device)
    for b, ids in enumerate(prefix_id_lists):
        plen = min(len(ids), total_length - 1)
        xt[b, :plen] = torch.tensor(ids[:plen], dtype=torch.long, device=device)

    device_type = "cuda" if "cuda" in device else "cpu"
    for step_idx in range(nfe):
        is_masked = xt == mask_token_id
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=(device_type == "cuda")):
            logits = model(xt)
        logits_f = logits.float()
        del logits
        logits_f[:, :, mask_token_id] = -1e9
        if temperature > 0.0:
            gumbel = -torch.log(-torch.log(torch.rand_like(logits_f).clamp_min(1e-10)).clamp_min(1e-10))
            x0 = (logits_f / float(temperature) + gumbel).argmax(dim=-1)
            probs = F.softmax(logits_f, dim=-1)
            conf = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
            del probs
        else:
            probs = F.softmax(logits_f, dim=-1)
            conf, x0 = probs.max(dim=-1)
            del probs
        del logits_f

        conf = torch.where(is_masked, conf, torch.tensor(-1e9, device=device))
        steps_left = nfe - step_idx
        for b in range(bsz):
            rem = int(is_masked[b].sum().item())
            if rem <= 0:
                continue
            k = rem if steps_left == 1 else max(1, (rem + steps_left - 1) // steps_left)
            _, select_idx = torch.topk(conf[b], k=min(k, rem))
            xt[b, select_idx] = x0[b, select_idx]
    return xt


def decode_generated_suffix(token_ids: list[int], tokenizer) -> str:
    """Decode generated suffix tokens while stripping EOS/PAD/MASK special IDs cleanly."""

    eos_id = int(tokenizer.eos_token_id or 0)
    clean: list[int] = []
    for tid in token_ids:
        t = int(tid)
        if t == DEFAULT_SFLM_MASK_TOKEN_ID or t == DEFAULT_SFLM_PAD_TOKEN_ID:
            continue
        if t == eos_id:
            if clean:
                break
            continue
        if 0 <= t < tokenizer.vocab_size:
            clean.append(t)
    return tokenizer.decode(clean, skip_special_tokens=True)


# ==============================================================================
# 3. Sweep Runner & Plotting
# ==============================================================================


def plot_nfe_curves(summary_rows: list[dict[str, Any]], out_path: Path) -> Path:
    """Plot GSM8K zero-shot accuracy and executable-code rate vs NFE for each sequence length."""

    lengths = sorted({int(r["total_length"]) for r in summary_rows})
    palette = {256: "#D95F02", 512: "#1B9E77", 384: "#7570B3"}

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=300)

    for length in lengths:
        sub = sorted([r for r in summary_rows if int(r["total_length"]) == length], key=lambda x: x["nfe"])
        nfes = [int(r["nfe"]) for r in sub]
        accs = [float(r["accuracy"]) * 100.0 for r in sub]
        valids = [float(r["exec_valid_rate"]) * 100.0 for r in sub]
        col = palette.get(length, "#4C566A")

        axes[0].plot(nfes, accs, marker="o", ms=6, lw=2.2, color=col, label=f"max_length={length}")
        for x, y in zip(nfes, accs):
            axes[0].annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=col, fontweight="bold")

        axes[1].plot(nfes, valids, marker="s", ms=6, lw=2.2, color=col, label=f"max_length={length}")
        for x, y in zip(nfes, valids):
            axes[1].annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=col)

    for ax, title, ylabel in [
        (axes[0], "Zero-Shot S-FLM MDLM on GSM8K (N=1319): Accuracy vs NFE", "Execution Accuracy (%)"),
        (axes[1], "Executable Python Code Rate vs NFE", "Valid Executable Code (%)"),
    ]:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({int(r["nfe"]) for r in summary_rows}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("NFE (Denoising Steps)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/base/sflm/tinygsm/mdlm.ckpt"))
    parser.add_argument("--data", type=Path, default=Path("data/mixture_v1.1_sft/gsm8k_test.jsonl"))
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--nfes", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full 1319 GSM8K test set")
    parser.add_argument("--sampler", type=str, default="low_confidence", choices=["low_confidence", "ancestral"])
    parser.add_argument("--separator", type=str, default="\\n", help="Prompt/code separator (official YAML uses literal \\\\n)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--noise-removal", type=str, default="ancestral", choices=["ancestral", "greedy"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/repro_sflm_gsm8k"))
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = [json.loads(ln) for ln in args.data.open("r", encoding="utf-8") if ln.strip()]
    if args.max_samples > 0:
        records = records[: args.max_samples]
    print(f"[Data] Loaded {len(records)} GSM8K test problems from {args.data}", flush=True)

    model, tokenizer = load_sflm_mdlm(args.checkpoint, use_ema=not args.no_ema, device=device)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0)
    sep_ids = tokenizer(args.separator, add_special_tokens=False).input_ids
    print(f"[Prompt] bos_id={bos_id}, separator={args.separator!r} -> sep_ids={sep_ids}, sampler={args.sampler}", flush=True)

    # Official jdeschena/s-flm prompt tokenization: [BOS] + question.strip() + separator
    prefix_id_lists = [
        [bos_id] + tokenizer(str(rec["question"]).strip(), add_special_tokens=False).input_ids + sep_ids
        for rec in records
    ]

    summary_rows: list[dict[str, Any]] = []
    for total_len in args.lengths:
        for nfe in args.nfes:
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)
            t0 = time.time()

            correct = 0
            exec_valid = 0
            sample_logs: list[dict[str, Any]] = []

            for start in range(0, len(records), args.batch_size):
                end = min(len(records), start + args.batch_size)
                batch_prefixes = prefix_id_lists[start:end]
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
                        noise_removal=args.noise_removal,
                        device=device,
                    )
                xt_cpu = xt.cpu().tolist()
                for offset, seq in enumerate(xt_cpu):
                    rec = records[start + offset]
                    plen = min(len(batch_prefixes[offset]), total_len - 1)
                    resp = decode_generated_suffix(seq[plen:], tokenizer)
                    ok, valid, pred = evaluate_gsm8k_code(resp, str(rec["reference"]), timeout_s=1.0)
                    correct += int(ok)
                    exec_valid += int(valid)
                    if len(sample_logs) < 30:
                        sample_logs.append(
                            {
                                "prompt_id": rec.get("prompt_id"),
                                "question": rec["question"],
                                "reference": rec["reference"],
                                "predicted": pred,
                                "exec_valid": valid,
                                "correct": ok,
                                "response": resp,
                            }
                        )

            elapsed = time.time() - t0
            acc = correct / max(len(records), 1)
            valid_rate = exec_valid / max(len(records), 1)
            row = {
                "total_length": total_len,
                "nfe": nfe,
                "num_samples": len(records),
                "num_correct": correct,
                "accuracy": round(acc, 6),
                "exec_valid_rate": round(valid_rate, 6),
                "elapsed_sec": round(elapsed, 2),
                "use_ema": not args.no_ema,
                "sampler": args.sampler,
                "separator": args.separator,
                "temperature": args.temperature,
                "noise_removal": args.noise_removal,
            }
            summary_rows.append(row)
            print(
                f"[len={total_len:3d} | NFE={nfe:3d}] acc={acc * 100:5.2f}% ({correct}/{len(records)}) "
                f"| exec_valid={valid_rate * 100:5.2f}% | time={elapsed:.1f}s",
                flush=True,
            )
            with (args.out_dir / f"samples_len{total_len}_nfe{nfe}.jsonl").open("w", encoding="utf-8") as f:
                for item in sample_logs:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

    (args.out_dir / "results_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_lines = [
        "# Zero-Shot S-FLM TinyGSM MDLM Reproduction on GSM8K",
        "",
        f"- **Checkpoint**: `{args.checkpoint}` (EMA={not args.no_ema}, NO fine-tuning)",
        f"- **Prompt Format**: Official `[BOS] + question.strip() + {args.separator!r}` (sep_ids={sep_ids})",
        f"- **Sampler**: `{args.sampler}` (`temperature={args.temperature}`, `noise_removal={args.noise_removal}`)",
        "",
        "| `max_length` | `NFE` | GSM8K Accuracy | Correct / Total | Exec Valid Rate | Time (s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['total_length']} | {r['nfe']} | **{r['accuracy']*100:.2f}%** "
            f"| {r['num_correct']}/{r['num_samples']} | {r['exec_valid_rate']*100:.2f}% | {r['elapsed_sec']:.1f} |"
        )
    (args.out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    plot_path = plot_nfe_curves(summary_rows, args.out_dir / "nfe_accuracy_curves.png")
    print(f"Saved plot: {plot_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
