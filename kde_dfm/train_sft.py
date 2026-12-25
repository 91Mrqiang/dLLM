"""Multi-GPU DDP Masked Diffusion SFT warm-start trainer for S-FLM.

Trains S-FLM (167.9M DDiT MDLM) with masked cross-entropy on the leak-free
four-task ``mixture_v1.1_sft`` dataset (GSM8K, MATH, Countdown, Sudoku) so that
the base model acquires unified formatting and non-zero ``pass@k`` before
Flow-GRPO / KDE-CE post-training.

Examples:
    # CPU dry-run verification:
    python -m kde_dfm.train_sft --config configs/train/sft_sflm.yaml --dry-run

    # 4x A30 DDP full-parameter SFT:
    torchrun --nproc_per_node=4 -m kde_dfm.train_sft --config configs/train/sft_sflm.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data.datasets import load_task_pools, score_response
from .data.mixture import TASK_ORDER
from .models.sflm import DEFAULT_SFLM_MAX_LENGTH, SFLMConfig, SFLMMDLMAdapter
from .train_flow_grpo import init_distributed, load_config, seed_everything


def extract_gold_response(task: str, record: dict[str, Any]) -> str:
    """Return the verified gold response string for SFT."""

    if record.get("gold_response"):
        return str(record["gold_response"]).strip()
    if task == "gsm8k":
        return str(record["answer"]).strip()
    if task == "math500":
        sol = str(record.get("solution", "")).strip()
        ref = str(record.get("reference", "")).strip()
        if "\\boxed{" in sol:
            return sol
        return f"{sol}\nFinal Answer: \\boxed{{{ref}}}" if sol else f"\\boxed{{{ref}}}"
    if task == "countdown":
        return f"<answer>{record['reference_expression']}</answer>"
    if task == "sudoku":
        return "\n".join(" ".join(str(v) for v in row) for row in record["solution"])
    raise ValueError(f"Unsupported task: {task}")


def build_epoch_examples(
    pools: dict[str, list[dict[str, Any]]],
    *,
    samples_per_task: int,
    seed: int,
    epoch: int,
    tasks: tuple[str, ...] = TASK_ORDER,
) -> list[tuple[str, dict[str, Any]]]:
    """Create a task-balanced, deterministically shuffled list of SFT examples."""

    rng = random.Random(seed + epoch * 1009)
    combined: list[tuple[str, dict[str, Any]]] = []
    for task in tasks:
        pool = pools[task]
        if not pool:
            continue
        if samples_per_task <= 0 or samples_per_task == len(pool):
            chosen = list(pool)
        elif samples_per_task < len(pool):
            chosen = rng.sample(pool, samples_per_task)
        else:
            reps = samples_per_task // len(pool)
            rem = samples_per_task % len(pool)
            chosen = list(pool) * reps + rng.sample(pool, rem)
        combined.extend((task, rec) for rec in chosen)
    rng.shuffle(combined)
    return combined


def collate_masked_sft_batch(
    batch: list[tuple[str, dict[str, Any]]],
    adapter: SFLMMDLMAdapter,
    *,
    max_seq_len: int = DEFAULT_SFLM_MAX_LENGTH,
    min_mask_ratio: float = 0.05,
    max_mask_ratio: float = 1.0,
    eos_pad_weight: float = 0.05,
    max_eos_pad_tokens: int = 16,
    rng: np.random.Generator,
    device: str | Any,
):
    """Tokenize, right-pad with EOS, and apply per-example random response masking.

    Trailing EOS padding loss is capped to ``max_eos_pad_tokens`` so short tasks
    (e.g. Countdown) are never dominated by hundreds of padding EOS tokens.
    """

    import torch

    eos_id = int(adapter.tokenizer.eos_token_id or 0)
    mask_id = int(adapter.mask_token_id)

    encoded_rows: list[tuple[list[int], int, int]] = []
    max_len = 0
    for task, rec in batch:
        prompt_ids = adapter.encode_prompt(str(rec["prompt"]))
        resp_text = extract_gold_response(task, rec)
        resp_ids = list(adapter.tokenizer.encode(resp_text, add_special_tokens=False))
        resp_ids.append(eos_id)

        max_prompt = max(1, max_seq_len - 16)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[:max_prompt]
        avail = max_seq_len - len(prompt_ids)
        resp_ids = resp_ids[:avail]
        if not resp_ids:
            resp_ids = [eos_id]

        full = prompt_ids + resp_ids
        encoded_rows.append((full, len(prompt_ids), len(resp_ids)))
        if len(full) > max_len:
            max_len = len(full)

    # Round batch sequence length up to multiple of 8 for tensor-core efficiency
    padded_len = min(max_seq_len, max(8, ((max_len + 7) // 8) * 8))
    bsz = len(encoded_rows)

    target_ids = torch.full((bsz, padded_len), eos_id, dtype=torch.long)
    masked_ids = torch.full((bsz, padded_len), eos_id, dtype=torch.long)
    mask_bool = torch.zeros((bsz, padded_len), dtype=torch.bool)
    token_weights = torch.zeros((bsz, padded_len), dtype=torch.float32)

    for b, (full, plen, rlen) in enumerate(encoded_rows):
        seq_t = torch.tensor(full, dtype=torch.long)
        target_ids[b, : len(full)] = seq_t
        masked_ids[b, : len(full)] = seq_t

        t = float(rng.uniform(min_mask_ratio, max_mask_ratio))
        content_end = min(rlen, padded_len - plen)
        if content_end <= 0:
            continue

        pad_window = min(max(0, int(max_eos_pad_tokens)), max(0, padded_len - (plen + content_end)))
        active_span = content_end + (pad_window if eos_pad_weight > 0.0 else 0)

        probs = rng.random(active_span)
        m = probs < t
        # Ensure at least one content token is masked so every example contributes gradient
        if not bool(m[:content_end].any()):
            m[int(rng.integers(0, content_end))] = True

        m_tensor = torch.from_numpy(m)
        end_pos = plen + active_span
        mask_bool[b, plen:end_pos] = m_tensor
        masked_ids[b, plen:end_pos] = torch.where(
            m_tensor,
            torch.full((active_span,), mask_id, dtype=torch.long),
            target_ids[b, plen:end_pos],
        )

        # Full weight on actual answer + first EOS; capped small weight on trailing EOS padding
        token_weights[b, plen : plen + content_end] = 1.0
        if pad_window > 0 and eos_pad_weight > 0.0:
            token_weights[b, plen + content_end : end_pos] = float(eos_pad_weight)

    return (
        masked_ids.to(device, non_blocking=True),
        target_ids.to(device, non_blocking=True),
        mask_bool.to(device, non_blocking=True),
        token_weights.to(device, non_blocking=True),
    )


def compute_masked_sft_loss(logits, target_ids, mask_bool, token_weights):
    """Per-example normalized weighted masked CE computed ONLY on masked positions.

    Normalizing within each example before averaging across the batch gives every
    example (short Countdown vs long MATH) and every mask ratio ``t`` equal gradient
    weight while never materializing a full ``[B, L, V]`` FP32 tensor.
    """

    import torch
    import torch.nn.functional as F

    active = mask_bool & (token_weights > 0.0)
    if not bool(active.any()):
        return logits.sum() * 0.0

    sel_logits = logits[active].float()
    sel_targets = target_ids[active]
    sel_weights = token_weights[active]
    per_tok_ce = F.cross_entropy(sel_logits, sel_targets, reduction="none") * sel_weights

    batch_idx = active.nonzero(as_tuple=False)[:, 0]
    bsz = int(logits.shape[0])
    num_per_ex = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    den_per_ex = torch.zeros(bsz, device=logits.device, dtype=torch.float32)
    num_per_ex.index_add_(0, batch_idx, per_tok_ce)
    den_per_ex.index_add_(0, batch_idx, sel_weights)
    valid_ex = den_per_ex > 0.0
    return (num_per_ex[valid_ex] / den_per_ex[valid_ex].clamp_min(1e-8)).mean()


def build_length_bucketed_batches(
    examples: list[tuple[str, dict[str, Any]]],
    batch_size: int,
    seed: int,
    mega_factor: int = 16,
) -> list[list[tuple[str, dict[str, Any]]]]:
    """Group similar-length examples into batches to cut padding waste, then shuffle batches."""

    rng = random.Random(seed)
    mega_size = max(batch_size, batch_size * mega_factor)
    batches: list[list[tuple[str, dict[str, Any]]]] = []
    for start in range(0, len(examples), mega_size):
        window = list(examples[start : start + mega_size])
        window.sort(key=lambda pair: len(str(pair[1]["prompt"])) + len(extract_gold_response(pair[0], pair[1])))
        for b_start in range(0, len(window), batch_size):
            batches.append(window[b_start : b_start + batch_size])
    rng.shuffle(batches)
    return batches


def evaluate_val_loss_and_gen(
    adapter: SFLMMDLMAdapter,
    val_pools: dict[str, list[dict[str, Any]]],
    *,
    batch_size: int,
    max_seq_len: int,
    eos_pad_weight: float,
    max_eos_pad_tokens: int,
    gen_samples_per_task: int,
    gen_steps: int,
    gen_max_new_tokens: int,
    gen_task_max_new_tokens: dict[str, int] | None,
    gen_block_length: int | None,
    gen_remasking: str,
    gen_temperature: float,
    rank: int,
    world_size: int,
    seed: int,
    use_bf16: bool,
    tasks: tuple[str, ...] = TASK_ORDER,
) -> dict[str, float]:
    """Compute distributed validation masked CE loss and optional val pass@1."""

    import torch

    adapter.model.eval()
    device_type = "cuda" if "cuda" in str(adapter.device) else "cpu"
    autocast_enabled = bool(use_bf16 and device_type == "cuda")

    val_items: list[tuple[str, dict[str, Any]]] = []
    for task in tasks:
        val_items.extend((task, r) for r in val_pools.get(task, []))
    rank_val = val_items[rank::world_size]

    rng = np.random.default_rng(seed + rank)
    loss_sum = 0.0
    batch_cnt = 0

    with torch.no_grad():
        for start in range(0, len(rank_val), batch_size):
            chunk = rank_val[start : start + batch_size]
            masked_ids, target_ids, mask_bool, weights = collate_masked_sft_batch(
                chunk,
                adapter,
                max_seq_len=max_seq_len,
                eos_pad_weight=eos_pad_weight,
                max_eos_pad_tokens=max_eos_pad_tokens,
                rng=rng,
                device=adapter.device,
            )
            with torch.autocast(
                device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled
            ):
                logits = adapter.model(masked_ids)
                loss = compute_masked_sft_loss(logits, target_ids, mask_bool, weights)
            loss_sum += float(loss.item()) * len(chunk)
            batch_cnt += len(chunk)
            del logits, loss

    if world_size > 1:
        import torch.distributed as dist

        stats = torch.tensor([loss_sum, float(batch_cnt)], device=adapter.device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        val_loss = float((stats[0] / stats[1].clamp_min(1.0)).item())
    else:
        val_loss = loss_sum / max(batch_cnt, 1)

    metrics: dict[str, float] = {"val_loss": val_loss}

    if gen_samples_per_task > 0:
        local_task_hits: dict[str, list[float]] = {t: [] for t in tasks}
        for task in tasks:
            subset = val_pools.get(task, [])[:gen_samples_per_task][rank::world_size]
            task_new = int((gen_task_max_new_tokens or {}).get(task, gen_max_new_tokens))
            for start in range(0, len(subset), batch_size):
                recs = subset[start : start + batch_size]
                prompts = [str(r["prompt"]) for r in recs]
                outs = adapter.generate_batch(
                    prompts,
                    max_new_tokens=task_new,
                    denoising_steps=gen_steps,
                    block_length=gen_block_length,
                    temperature=gen_temperature,
                    remasking=gen_remasking,
                )
                for rec, out in zip(recs, outs):
                    local_task_hits[task].append(
                        float(score_response(task, out["response_text"], rec))
                    )

        if world_size > 1:
            import torch.distributed as dist

            gathered: list[dict[str, list[float]]] = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(gathered, local_task_hits)
            merged: dict[str, list[float]] = {t: [] for t in tasks}
            for shard in gathered:
                for t, vals in shard.items():
                    merged[t].extend(vals)
        else:
            merged = local_task_hits

        task_accs: list[float] = []
        for task in tasks:
            vals = merged[task]
            acc = float(np.mean(vals)) if vals else 0.0
            metrics[f"val_pass1_{task}"] = acc
            if vals:
                task_accs.append(acc)
        metrics["val_pass1_avg"] = float(np.mean(task_accs)) if task_accs else 0.0

    return metrics


def validate_sft_setup(config: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(config["data"]["data_dir"])
    tasks = tuple(str(t) for t in (config["data"].get("tasks") or TASK_ORDER))
    train_pools = load_task_pools(data_dir=data_dir, split="train")
    val_pools = load_task_pools(data_dir=data_dir, split="val")
    return {
        "run_name": config.get("run_name", "sft_sflm"),
        "model_checkpoint": config["model"]["name_or_path"],
        "lora_enabled": bool(config["model"].get("lora", {}).get("enabled", False)),
        "data_dir": str(data_dir),
        "tasks": list(tasks),
        "train_pool_sizes": {k: len(train_pools[k]) for k in tasks if k in train_pools},
        "val_pool_sizes": {k: len(val_pools[k]) for k in tasks if k in val_pools},
        "epochs": int(config["training"]["epochs"]),
        "samples_per_task_per_epoch": int(config["data"].get("samples_per_task_per_epoch", 6000)),
        "per_device_batch_size": int(config["training"]["per_device_batch_size"]),
        "gradient_accumulation_steps": int(config["training"]["gradient_accumulation_steps"]),
        "learning_rate": float(config["training"]["learning_rate"]),
    }


def train_sft(config: dict[str, Any]) -> None:
    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank, world_size, local_rank = init_distributed()
    is_main = rank == 0

    seed = int(config.get("seed", 42))
    seed_everything(seed + rank)
    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    run_name = str(config.get("run_name", "sft_sflm_4xa30"))
    output_root = Path(config.get("output_dir", Path("runs") / run_name))
    if is_main:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    data_cfg = config["data"]
    train_cfg = config["training"]
    val_cfg = config.get("validation", {})
    model_cfg = config["model"]
    lora_cfg = model_cfg.get("lora", {})

    data_dir = Path(data_cfg["data_dir"])
    tasks = tuple(str(t) for t in (data_cfg.get("tasks") or TASK_ORDER))
    train_pools = load_task_pools(data_dir=data_dir, split="train")
    val_pools = load_task_pools(data_dir=data_dir, split="val")

    adapter = SFLMMDLMAdapter(
        SFLMConfig(
            checkpoint=str(model_cfg["name_or_path"]),
            tokenizer_name=str(model_cfg.get("tokenizer_name", "HuggingFaceTB/SmolLM-135M")),
            lora_enabled=bool(lora_cfg.get("enabled", False)),
            lora_r=int(lora_cfg.get("r", 32)),
            lora_alpha=int(lora_cfg.get("alpha", 16)),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            torch_dtype=str(model_cfg.get("torch_dtype", "bfloat16")),
            device=device,
        )
    )
    adapter.load()
    if world_size > 1:
        adapter._model = DDP(
            adapter.model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )

    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg.get("per_device_batch_size", 16))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 2))
    lr = float(train_cfg.get("learning_rate", 3e-4))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.05))
    weight_decay = float(train_cfg.get("weight_decay", 0.01))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    max_seq_len = int(train_cfg.get("max_seq_len", DEFAULT_SFLM_MAX_LENGTH))
    eos_pad_weight = float(train_cfg.get("eos_pad_weight", 0.05))
    max_eos_pad_tokens = int(train_cfg.get("max_eos_pad_tokens", 16))
    samples_per_task = int(data_cfg.get("samples_per_task_per_epoch", 7000))
    use_bf16 = str(model_cfg.get("torch_dtype", "bfloat16")) == "bfloat16"

    optimizer = torch.optim.AdamW(
        adapter.trainable_parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95)
    )

    # Estimate total optimizer steps for cosine schedule
    est_per_epoch = samples_per_task * len(tasks)
    est_per_rank = math.ceil(est_per_epoch / world_size)
    est_batches = math.ceil(est_per_rank / batch_size)
    total_optim_steps = max(1, epochs * math.ceil(est_batches / grad_accum))
    warmup_steps = max(1, int(total_optim_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_optim_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    device_type = "cuda" if "cuda" in str(adapter.device) else "cpu"
    autocast_enabled = bool(use_bf16 and device_type == "cuda")
    has_no_sync = hasattr(adapter.model, "no_sync")
    metrics_path = output_root / "metrics.jsonl"

    best_val_loss = float("inf")
    best_score: tuple[float, float] = (-1.0, float("-inf"))
    global_step = 0

    for epoch in range(epochs):
        t0 = time.time()
        epoch_examples = build_epoch_examples(
            train_pools, samples_per_task=samples_per_task, seed=seed, epoch=epoch, tasks=tasks
        )
        # Pad evenly across DDP ranks so every rank executes the exact same number of batches
        rem = len(epoch_examples) % world_size
        if rem:
            epoch_examples.extend(epoch_examples[: world_size - rem])
        rank_examples = epoch_examples[rank::world_size]
        epoch_batches = build_length_bucketed_batches(
            rank_examples, batch_size=batch_size, seed=seed + epoch * 7919 + rank
        )

        adapter.model.train()
        optimizer.zero_grad(set_to_none=True)
        rng = np.random.default_rng(seed + epoch * 10_000 + rank)

        train_loss_sum = 0.0
        train_batches = 0
        num_micro = len(epoch_batches)

        for micro_idx, chunk in enumerate(epoch_batches):
            masked_ids, target_ids, mask_bool, weights = collate_masked_sft_batch(
                chunk,
                adapter,
                max_seq_len=max_seq_len,
                eos_pad_weight=eos_pad_weight,
                max_eos_pad_tokens=max_eos_pad_tokens,
                rng=rng,
                device=adapter.device,
            )

            is_sync = ((micro_idx + 1) % grad_accum == 0) or (micro_idx + 1 == num_micro)
            sync_ctx = adapter.model.no_sync() if (has_no_sync and not is_sync) else nullcontext()

            with sync_ctx:
                with torch.autocast(
                    device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled
                ):
                    logits = adapter.model(masked_ids)
                    loss = compute_masked_sft_loss(logits, target_ids, mask_bool, weights)
                    scaled_loss = loss / float(grad_accum)
                scaled_loss.backward()

            train_loss_sum += float(loss.detach().item())
            train_batches += 1
            del logits, loss, scaled_loss

            if is_sync:
                torch.nn.utils.clip_grad_norm_(adapter.trainable_parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        if world_size > 1:
            import torch.distributed as dist

            t_stats = torch.tensor(
                [train_loss_sum, float(train_batches)], device=adapter.device, dtype=torch.float64
            )
            dist.all_reduce(t_stats, op=dist.ReduceOp.SUM)
            avg_train_loss = float((t_stats[0] / t_stats[1].clamp_min(1.0)).item())
        else:
            avg_train_loss = train_loss_sum / max(train_batches, 1)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gen_samples = int(val_cfg.get("gen_samples_per_task", 32))
        val_metrics = evaluate_val_loss_and_gen(
            adapter,
            val_pools,
            batch_size=int(val_cfg.get("batch_size", batch_size)),
            max_seq_len=max_seq_len,
            eos_pad_weight=eos_pad_weight,
            max_eos_pad_tokens=max_eos_pad_tokens,
            gen_samples_per_task=gen_samples,
            gen_steps=int(val_cfg.get("denoising_steps", 64)),
            gen_max_new_tokens=int(val_cfg.get("max_new_tokens", 192)),
            gen_task_max_new_tokens=val_cfg.get("task_max_new_tokens", None),
            gen_block_length=val_cfg.get("block_length", 32),
            gen_remasking=str(val_cfg.get("remasking", "low_confidence")),
            gen_temperature=float(val_cfg.get("temperature", 0.0)),
            rank=rank,
            world_size=world_size,
            seed=seed + epoch,
            use_bf16=use_bf16,
            tasks=tasks,
        )

        is_best_loss = val_metrics["val_loss"] < best_val_loss
        if is_best_loss:
            best_val_loss = val_metrics["val_loss"]

        cur_score = (
            (float(val_metrics.get("val_pass1_avg", 0.0)), -float(val_metrics["val_loss"]))
            if gen_samples > 0
            else (0.0, -float(val_metrics["val_loss"]))
        )
        is_best = cur_score > best_score
        if is_best:
            best_score = cur_score

        if is_main:
            row = {
                "epoch": epoch,
                "global_step": global_step,
                "lr": float(scheduler.get_last_lr()[0]),
                "train_loss": avg_train_loss,
                "elapsed_sec": round(time.time() - t0, 2),
                "is_best": is_best,
                "is_best_loss": is_best_loss,
                **val_metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            task_str = ", ".join(
                f"{t}={val_metrics.get(f'val_pass1_{t}', 0.0):.3f}" for t in tasks
            )
            print(
                f"[SFT Epoch {epoch}/{epochs - 1}] step={global_step} lr={row['lr']:.2e} "
                f"train_loss={avg_train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} "
                f"val_pass1={val_metrics.get('val_pass1_avg', 0.0):.4f} "
                f"({task_str}) "
                f"{row['elapsed_sec']}s",
                flush=True,
            )
            adapter.save_pretrained(output_root / "checkpoints" / "last")
            if is_best:
                adapter.save_pretrained(output_root / "checkpoints" / "best")
            if is_best_loss:
                adapter.save_pretrained(output_root / "checkpoints" / "best_loss")

        if world_size > 1:
            import torch.distributed as dist

            dist.barrier()

    if world_size > 1:
        import torch.distributed as dist

        dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train/sft_sflm.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    summary = validate_sft_setup(config)
    if args.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Dry-run OK: {args.config}")
        return 0
    train_sft(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
