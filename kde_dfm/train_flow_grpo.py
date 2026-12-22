"""Multi-round Flow-GRPO training script for masked diffusion / discrete flow LMs.

Supports both:
  - ``llada``: LLaDA-8B-Instruct + 4-bit NF4 QLoRA (DDP x 2 on server GPUs)
  - ``sflm_mdlm``: S-FLM TinyGSM MDLM baseline checkpoint

Examples (do NOT run full training on low-VRAM GPUs like RTX 3050):
    # Dry-run config & dataset verification (CPU-only, safe anywhere):
    python -m kde_dfm.train_flow_grpo --config configs/train/flow_grpo_llada.yaml --dry-run

    # 4x A30 S-FLM (post-SFT) Flow-GRPO:
    torchrun --nproc_per_node=4 -m kde_dfm.train_flow_grpo --config configs/train/flow_grpo_sflm_sft.yaml

    # 4x A30 LLaDA-8B Flow-GRPO:
    torchrun --nproc_per_node=4 -m kde_dfm.train_flow_grpo --config configs/train/flow_grpo_llada.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data.datasets import DEFAULT_DATA_DIR, load_task_pools, score_response
from .data.mixture import TASK_ORDER, build_balanced_mixture, write_manifest
from .eval.evaluate import evaluate_prediction, format_prompt_for_sflm
from .models.llada import LLaDAAdapter, LLaDAConfig
from .models.sflm import SFLMConfig, SFLMMDLMAdapter
from .rollouts.collect import RolloutRecord, append_jsonl
from .targets.flow_grpo import (
    FlowGRPOConfig,
    compute_time_weight,
    flow_grpo_loss,
    masked_sequence_log_prob,
    sample_masked_inputs,
)
from .targets.kde import standardized_advantages


@dataclass
class CachedFlowGRPOSample:
    """One cached masked-state training example for PPO/GRPO inner epochs."""

    prompt_id: str
    task: str
    clean_ids: Any  # CPU LongTensor [L]
    masked_ids: Any  # CPU LongTensor [L]
    masked_positions: Any  # CPU LongTensor [M]
    advantage: float
    time_weight: float
    old_log_prob: float
    ref_log_prob: float | None


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("Training config must be a YAML mapping")
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def init_distributed() -> tuple[int, int, int]:
    """Initialize PyTorch DDP if launched via ``torchrun`` with ``world_size > 1``."""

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


def build_adapter(config: dict[str, Any], device: str):
    model_cfg = config["model"]
    family = str(model_cfg["family"]).lower()
    lora_cfg = model_cfg.get("lora", {})

    if family == "llada":
        return LLaDAAdapter(
            LLaDAConfig(
                name_or_path=str(model_cfg["name_or_path"]),
                quantization=str(model_cfg.get("quantization", "nf4")),
                lora_enabled=bool(lora_cfg.get("enabled", True)),
                lora_r=int(lora_cfg.get("r", 128)),
                lora_alpha=int(lora_cfg.get("alpha", 64)),
                lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                mask_token_id=int(model_cfg.get("mask_token_id", 126336)),
                torch_dtype=str(model_cfg.get("torch_dtype", "bfloat16")),
                device=device,
            )
        )
    if family in {"sflm", "sflm_mdlm"}:
        return SFLMMDLMAdapter(
            SFLMConfig(
                checkpoint=str(model_cfg["name_or_path"]),
                tokenizer_name=str(model_cfg.get("tokenizer_name", "HuggingFaceTB/SmolLM-135M")),
                lora_enabled=bool(lora_cfg.get("enabled", True)),
                lora_r=int(lora_cfg.get("r", 32)),
                lora_alpha=int(lora_cfg.get("alpha", 16)),
                lora_dropout=float(lora_cfg.get("dropout", 0.05)),
                torch_dtype=str(model_cfg.get("torch_dtype", "bfloat16")),
                device=device,
            )
        )
    raise ValueError(f"Unsupported model family: {family}")


def build_flow_grpo_config(config: dict[str, Any]) -> FlowGRPOConfig:
    obj = config.get("objective", {})
    return FlowGRPOConfig(
        clip_eps=float(obj.get("clip_eps", 0.2)),
        clip_eps_high=(
            float(obj["clip_eps_high"]) if obj.get("clip_eps_high") is not None else None
        ),
        lambda_kl=float(obj.get("lambda_kl", 0.04)),
        advantage_clip=float(obj.get("advantage_clip", 2.0)),
        advantage_std_eps=float(obj.get("advantage_std_eps", 0.05)),
        num_mask_samples=int(obj.get("num_mask_samples", 2)),
        min_mask_ratio=float(obj.get("min_mask_ratio", 0.15)),
        max_mask_ratio=float(obj.get("max_mask_ratio", 0.95)),
        time_weighting=str(obj.get("time_weighting", "uniform")),
        kl_estimator=str(obj.get("kl_estimator", "k3")),
    )


def find_effective_response_end(
    token_ids: list[int] | Any,
    prompt_len: int,
    eos_token_id: int | None,
) -> int:
    """Return index right after the first EOS token in the response span.

    Keeping the first EOS token trains the stopping decision while excluding
    dozens/hundreds of trailing EOS padding tokens from diluting masked log-probs.
    """

    seq_len = len(token_ids)
    if eos_token_id is None or seq_len <= prompt_len:
        return seq_len
    eos_id = int(eos_token_id)
    for pos in range(prompt_len, seq_len):
        if int(token_ids[pos]) == eos_id:
            return pos + 1
    return seq_len


def build_cached_samples(
    adapter,
    group_records: list[RolloutRecord],
    flow_cfg: FlowGRPOConfig,
    *,
    seed: int,
    skip_zero_std_groups: bool = True,
    use_bf16: bool = True,
) -> list[CachedFlowGRPOSample]:
    """Compute group-relative advantages and cache old/reference masked log-probs."""

    import torch

    if not group_records:
        return []

    rewards = [rec.reward for rec in group_records]
    if skip_zero_std_groups and float(np.std(rewards)) < 1e-8:
        return []

    advantages = standardized_advantages(
        rewards,
        clip=flow_cfg.advantage_clip,
        std_eps=flow_cfg.advantage_std_eps,
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    eos_token_id = getattr(getattr(adapter, "tokenizer", None), "eos_token_id", None)
    device_type = "cuda" if "cuda" in str(adapter.device) else "cpu"
    autocast_enabled = bool(use_bf16 and device_type == "cuda")

    cached: list[CachedFlowGRPOSample] = []
    was_training = adapter.model.training
    adapter.model.eval()

    with torch.no_grad():
        for rec, adv in zip(group_records, advantages):
            prompt_len = int(rec.metadata.get("prompt_length", sum(rec.shared_visible_mask)))
            clean_cpu = torch.tensor(rec.token_ids, dtype=torch.long)
            if clean_cpu.numel() <= prompt_len:
                continue
            resp_end = find_effective_response_end(rec.token_ids, prompt_len, eos_token_id)

            for _ in range(flow_cfg.num_mask_samples):
                u = float(rng.uniform(flow_cfg.min_mask_ratio, flow_cfg.max_mask_ratio))
                masked_cpu, masked_pos_cpu = sample_masked_inputs(
                    clean_cpu,
                    prompt_length=prompt_len,
                    mask_token_id=adapter.mask_token_id,
                    mask_ratio=u,
                    generator=gen,
                    response_end=resp_end,
                )

                masked_dev = masked_cpu.to(adapter.device)
                clean_dev = clean_cpu.to(adapter.device)
                pos_dev = masked_pos_cpu.to(adapter.device)

                with torch.autocast(
                    device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled
                ):
                    old_logits = adapter.score_tokens(masked_dev)
                    old_lp = float(
                        masked_sequence_log_prob(old_logits, clean_dev, pos_dev).item()
                    )

                    ref_lp: float | None = None
                    if flow_cfg.lambda_kl > 0.0:
                        with adapter.reference_mode():
                            ref_logits = adapter.score_tokens(masked_dev)
                            ref_lp = float(
                                masked_sequence_log_prob(ref_logits, clean_dev, pos_dev).item()
                            )

                cached.append(
                    CachedFlowGRPOSample(
                        prompt_id=rec.prompt_id,
                        task=rec.task,
                        clean_ids=clean_cpu,
                        masked_ids=masked_cpu,
                        masked_positions=masked_pos_cpu,
                        advantage=float(adv),
                        time_weight=compute_time_weight(u, flow_cfg.time_weighting),
                        old_log_prob=old_lp,
                        ref_log_prob=ref_lp,
                    )
                )

    if was_training:
        adapter.model.train()
    return cached


def sync_and_shard_cached_samples(
    local_samples: list[CachedFlowGRPOSample],
    rank: int,
    world_size: int,
) -> list[CachedFlowGRPOSample]:
    """Gather cached samples across DDP ranks and re-shard evenly to avoid deadlock."""

    if world_size <= 1:
        return local_samples

    import torch.distributed as dist

    gathered: list[list[CachedFlowGRPOSample]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, local_samples)
    flat: list[CachedFlowGRPOSample] = []
    for chunk in gathered:
        flat.extend(chunk)
    if not flat:
        return []
    remainder = len(flat) % world_size
    if remainder:
        pad_needed = world_size - remainder
        flat.extend(flat[:pad_needed])
    return flat[rank::world_size]


def resolve_grad_accum_steps(train_cfg: dict[str, Any], world_size: int) -> int:
    """Keep global batch size invariant across 1-GPU and multi-GPU runs."""

    per_dev = max(1, int(train_cfg.get("per_device_batch_size", 1)))
    if train_cfg.get("global_batch_size") is not None:
        target_global = max(1, int(train_cfg["global_batch_size"]))
        return max(1, math.ceil(target_global / float(per_dev * max(1, world_size))))
    return max(1, int(train_cfg.get("gradient_accumulation_steps", 8)))


def collect_group_generations(
    adapter,
    prompt_batch: list[tuple[int, Any, str]],
    *,
    group_size: int,
    max_new_tokens: int,
    denoising_steps: int,
    block_length: int | None,
    temperature: float,
    remasking: str,
    model_family: str,
) -> list[list[Any]]:
    """Generate ``group_size`` rollouts per prompt, batching across prompts on high-VRAM GPUs."""

    from .models.llada import GenerationRecord

    if len(prompt_batch) > 1 and hasattr(adapter, "generate_batch"):
        flat_prompts = [p_text for _, _, p_text in prompt_batch for _ in range(group_size)]
        outs = adapter.generate_batch(
            flat_prompts,
            max_new_tokens=max_new_tokens,
            denoising_steps=denoising_steps,
            block_length=block_length,
            temperature=temperature,
            remasking=remasking,
        )
        grouped: list[list[GenerationRecord]] = []
        for idx, (_, item, _) in enumerate(prompt_batch):
            prompt_id = str(item.payload["prompt_id"])
            slice_outs = outs[idx * group_size : (idx + 1) * group_size]
            recs: list[GenerationRecord] = []
            for sample_id, out in enumerate(slice_outs):
                plen = int(out["prompt_length"])
                resp_ids = list(out["response_token_ids"])
                tok_ids = list(out["token_ids"])
                recs.append(
                    GenerationRecord(
                        prompt_id=prompt_id,
                        sample_id=sample_id,
                        token_ids=tok_ids,
                        shared_visible_mask=[True] * plen + [False] * len(resp_ids),
                        metadata={
                            "prompt_length": plen,
                            "response_token_ids": resp_ids,
                        },
                    )
                )
            grouped.append(recs)
        return grouped

    grouped_single: list[list[Any]] = []
    for _, item, prompt_text in prompt_batch:
        prompt_id = str(item.payload["prompt_id"])
        gen_kwargs: dict[str, Any] = {
            "group_size": group_size,
            "max_new_tokens": max_new_tokens,
            "denoising_steps": denoising_steps,
            "temperature": temperature,
            "remasking": remasking,
            "prompt_id": prompt_id,
        }
        if block_length is not None:
            gen_kwargs["block_length"] = block_length
        elif model_family == "llada":
            gen_kwargs["block_length"] = 32
        grouped_single.append(adapter.generate_with_record([prompt_text], **gen_kwargs))
    return grouped_single


def gather_task_rewards(
    local_rewards: dict[str, list[float]],
    world_size: int,
) -> dict[str, list[float]]:
    """Aggregate per-task rollout rewards across DDP ranks for rank-0 logging."""

    if world_size <= 1:
        return local_rewards

    import torch.distributed as dist

    gathered: list[dict[str, list[float]]] = [None] * world_size  # type: ignore[list-item]
    dist.all_gather_object(gathered, local_rewards)
    merged: dict[str, list[float]] = {task: [] for task in local_rewards}
    for shard in gathered:
        for task, vals in shard.items():
            merged.setdefault(task, []).extend(vals)
    return merged


def run_flow_grpo_epoch(
    adapter,
    samples: list[CachedFlowGRPOSample],
    optimizer,
    flow_cfg: FlowGRPOConfig,
    *,
    grad_accum_steps: int = 8,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Run one PPO/GRPO optimization epoch over cached masked samples."""

    from contextlib import nullcontext
    import torch

    if not samples:
        return {
            "steps": 0.0,
            "samples": 0.0,
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "clip_fraction": 0.0,
            "mean_ratio": 1.0,
            "approx_kl": 0.0,
        }

    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)

    adapter.model.train()
    optimizer.zero_grad(set_to_none=True)

    device_type = "cuda" if "cuda" in str(adapter.device) else "cpu"
    autocast_enabled = bool(use_bf16 and device_type == "cuda")
    has_no_sync = hasattr(adapter.model, "no_sync")

    totals = {
        "loss": 0.0,
        "pg_loss": 0.0,
        "kl_loss": 0.0,
        "clip_fraction": 0.0,
        "mean_ratio": 0.0,
        "approx_kl": 0.0,
    }
    optim_steps = 0

    for idx, sample_idx in enumerate(order, start=1):
        sample = samples[sample_idx]
        masked_dev = sample.masked_ids.to(adapter.device)
        clean_dev = sample.clean_ids.to(adapter.device)
        pos_dev = sample.masked_positions.to(adapter.device)

        is_sync_step = (idx % grad_accum_steps == 0) or (idx == len(order))
        sync_ctx = adapter.model.no_sync() if (has_no_sync and not is_sync_step) else nullcontext()

        with sync_ctx:
            with torch.autocast(
                device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled
            ):
                logits = adapter.score_tokens(masked_dev)
                cur_lp = masked_sequence_log_prob(logits, clean_dev, pos_dev).unsqueeze(0)

                old_lp = torch.tensor(
                    [sample.old_log_prob], dtype=torch.float32, device=adapter.device
                )
                adv = torch.tensor(
                    [sample.advantage], dtype=torch.float32, device=adapter.device
                )
                t_weight = torch.tensor(
                    [sample.time_weight], dtype=torch.float32, device=adapter.device
                )
                ref_lp = (
                    torch.tensor(
                        [sample.ref_log_prob], dtype=torch.float32, device=adapter.device
                    )
                    if sample.ref_log_prob is not None
                    else None
                )

                out = flow_grpo_loss(
                    cur_lp,
                    old_lp,
                    adv,
                    ref_log_probs=ref_lp,
                    time_weights=t_weight,
                    config=flow_cfg,
                )
                scaled_loss = out.loss / float(grad_accum_steps)

            scaled_loss.backward()

        totals["loss"] += float(out.loss.detach().item())
        totals["pg_loss"] += float(out.pg_loss.detach().item())
        totals["kl_loss"] += float(out.kl_loss.detach().item())
        totals["clip_fraction"] += out.clip_fraction
        totals["mean_ratio"] += out.mean_ratio
        totals["approx_kl"] += out.approx_kl
        del logits, cur_lp, out, scaled_loss

        if is_sync_step:
            torch.nn.utils.clip_grad_norm_(adapter.trainable_parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optim_steps += 1

    denom = float(len(order))
    metrics = {k: v / denom for k, v in totals.items()}
    metrics["steps"] = float(optim_steps)
    metrics["samples"] = float(len(order))
    return metrics


def validate_flow_grpo_setup(config: dict[str, Any]) -> dict[str, Any]:
    """Validate config & dataset availability on CPU without loading any model."""

    required = {"seed", "model", "mixture", "rollouts", "objective", "training"}
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    data_dir = Path(config["mixture"].get("data_dir", DEFAULT_DATA_DIR))
    pools = load_task_pools(data_dir=data_dir, split="train")
    tasks_cfg = config["mixture"]["tasks"]
    group_size = int(config["rollouts"]["group_size"])
    rounds = int(config["training"]["rounds"])
    flow_cfg = build_flow_grpo_config(config)

    per_round_prompts = sum(int(t["samples_per_round"]) for t in tasks_cfg)
    train_cfg = config["training"]
    summary = {
        "run_name": config.get("run_name", "flow_grpo"),
        "model_family": config["model"]["family"],
        "model_path": config["model"]["name_or_path"],
        "data_dir": str(data_dir),
        "train_pool_sizes": {k: len(v) for k, v in pools.items()},
        "rounds": rounds,
        "epochs_per_round": int(train_cfg.get("epochs_per_round", 2)),
        "learning_rate": float(train_cfg.get("learning_rate", 4e-5)),
        "global_batch_size": train_cfg.get("global_batch_size"),
        "prompts_per_round": per_round_prompts,
        "group_size": group_size,
        "rollouts_per_round": per_round_prompts * group_size,
        "flow_grpo": asdict(flow_cfg),
    }
    return summary


def train_flow_grpo(config: dict[str, Any]) -> None:
    """Execute the full multi-round Flow-GRPO training loop."""

    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank, world_size, local_rank = init_distributed()
    is_main = rank == 0

    seed = int(config["seed"])
    seed_everything(seed + rank)

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    run_name = str(config.get("run_name", "flow_grpo"))
    output_root = Path(config.get("output_dir", Path("runs") / run_name))
    if is_main:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    data_dir = Path(config["mixture"].get("data_dir", DEFAULT_DATA_DIR))
    pools = load_task_pools(data_dir=data_dir, split="train")
    task_max_tokens = {
        str(t["name"]): int(t.get("max_new_tokens", 256)) for t in config["mixture"]["tasks"]
    }
    samples_per_task = int(config["mixture"]["tasks"][0]["samples_per_round"])

    flow_cfg = build_flow_grpo_config(config)
    rollout_cfg = config["rollouts"]
    train_cfg = config["training"]

    adapter = build_adapter(config, device=device)
    adapter.load()
    if world_size > 1:
        adapter._model = DDP(
            adapter.model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=False,
        )

    optimizer = torch.optim.AdamW(
        adapter.trainable_parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-5)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    rounds = int(train_cfg["rounds"])
    epochs_per_round = int(train_cfg.get("epochs_per_round", 2))
    grad_accum = resolve_grad_accum_steps(train_cfg, world_size)
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    if is_main:
        eff_global = int(train_cfg.get("per_device_batch_size", 1)) * grad_accum * world_size
        print(
            f"[Flow-GRPO] world_size={world_size} grad_accum={grad_accum} "
            f"effective_global_batch={eff_global} lr={train_cfg.get('learning_rate')} "
            f"lambda_kl={flow_cfg.lambda_kl} clip=({flow_cfg.clip_eps}, {flow_cfg.clip_eps_high or flow_cfg.clip_eps})",
            flush=True,
        )
    skip_zero_std = bool(config["objective"].get("skip_zero_std_groups", True))
    group_size = int(rollout_cfg["group_size"])
    rollout_prompt_batch = max(1, int(rollout_cfg.get("rollout_prompt_batch_size", 1)))
    raw_block_len = rollout_cfg.get("block_length", None)
    block_length = int(raw_block_len) if raw_block_len is not None else None
    model_family = str(config["model"]["family"]).lower()
    use_tinygsm_format = bool(
        rollout_cfg.get("use_tinygsm_format", model_family in {"sflm", "sflm_mdlm"})
    )
    metrics_path = output_root / "metrics.jsonl"

    for round_idx in range(rounds):
        t0 = time.time()
        mixture = build_balanced_mixture(
            pools,
            samples_per_task=samples_per_task,
            seed=seed,
            round_index=round_idx,
            task_order=TASK_ORDER,
        )
        if is_main:
            write_manifest(
                output_root / f"mixture_round_{round_idx}.json",
                mixture,
                version=str(config["mixture"].get("version", "mixture_v1.0")),
                seed=seed,
                round_index=round_idx,
            )

        # Shard prompts across DDP ranks
        rank_items = mixture[rank::world_size]
        round_rollouts_path = output_root / "rollouts" / f"round_{round_idx}_rank_{rank}.jsonl"

        all_cached: list[CachedFlowGRPOSample] = []
        task_rewards: dict[str, list[float]] = {task: [] for task in TASK_ORDER}
        task_uniques: dict[str, list[float]] = {task: [] for task in TASK_ORDER}

        # Group by task (and sort by prompt length) so multi-prompt rollout batching minimizes padding
        by_task: dict[str, list[tuple[int, Any, str]]] = {t: [] for t in TASK_ORDER}
        for item_idx, item in enumerate(rank_items):
            p_text = (
                format_prompt_for_sflm(item.task, item.payload)
                if use_tinygsm_format
                else str(item.payload["prompt"])
            )
            by_task.setdefault(item.task, []).append((item_idx, item, p_text))

        for task in TASK_ORDER:
            task_entries = by_task.get(task, [])
            if not task_entries:
                continue
            if rollout_prompt_batch > 1:
                task_entries.sort(key=lambda triple: len(triple[2]))
            max_new_tokens = task_max_tokens.get(task, 256)

            for chunk_start in range(0, len(task_entries), rollout_prompt_batch):
                chunk = task_entries[chunk_start : chunk_start + rollout_prompt_batch]
                batched_gens = collect_group_generations(
                    adapter,
                    chunk,
                    group_size=group_size,
                    max_new_tokens=max_new_tokens,
                    denoising_steps=int(rollout_cfg.get("denoising_steps", 128)),
                    block_length=block_length,
                    temperature=float(rollout_cfg.get("temperature", 1.0)),
                    remasking=str(rollout_cfg.get("remasking", "random")),
                    model_family=model_family,
                )

                for (item_idx, item, prompt_text), generations in zip(chunk, batched_gens):
                    record = item.payload
                    prompt_id = str(record["prompt_id"])
                    group_records: list[RolloutRecord] = []
                    for gen_rec in generations:
                        resp_ids = gen_rec.metadata.get("response_token_ids", gen_rec.token_ids)
                        response_text = adapter.decode(resp_ids)
                        if use_tinygsm_format:
                            reward = float(evaluate_prediction(task, response_text, record)["reward"])
                        else:
                            reward = float(score_response(task, response_text, record))
                        task_rewards[task].append(reward)
                        group_records.append(
                            RolloutRecord(
                                round_index=round_idx,
                                prompt_id=prompt_id,
                                task=task,
                                prompt=prompt_text,
                                group_id=f"{round_idx}:{prompt_id}",
                                sample_id=gen_rec.sample_id,
                                response=response_text,
                                reward=reward,
                                token_ids=gen_rec.token_ids,
                                shared_visible_mask=gen_rec.shared_visible_mask,
                                metadata=gen_rec.metadata,
                            )
                        )

                    task_uniques[task].append(float(len({r.response for r in group_records})))
                    append_jsonl(round_rollouts_path, group_records)
                    cached = build_cached_samples(
                        adapter,
                        group_records,
                        flow_cfg,
                        seed=seed + round_idx * 100_000 + item_idx * 100 + rank,
                        skip_zero_std_groups=skip_zero_std,
                        use_bf16=(config["model"].get("torch_dtype", "bfloat16") == "bfloat16"),
                    )
                    all_cached.extend(cached)

        all_cached = sync_and_shard_cached_samples(all_cached, rank=rank, world_size=world_size)
        merged_rewards = gather_task_rewards(task_rewards, world_size=world_size)
        merged_uniques = gather_task_rewards(task_uniques, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for epoch in range(epochs_per_round):
            epoch_metrics = run_flow_grpo_epoch(
                adapter,
                all_cached,
                optimizer,
                flow_cfg,
                grad_accum_steps=grad_accum,
                max_grad_norm=max_grad_norm,
                seed=seed + round_idx * 100 + epoch,
                use_bf16=(config["model"].get("torch_dtype", "bfloat16") == "bfloat16"),
            )
            if is_main:
                reward_summary = {
                    f"reward_{task}": float(np.mean(vals)) if vals else 0.0
                    for task, vals in merged_rewards.items()
                }
                unique_summary = {
                    f"uniq_{task}": round(float(np.mean(vals)), 2) if vals else 0.0
                    for task, vals in merged_uniques.items()
                }
                log_row = {
                    "round": round_idx,
                    "epoch": epoch,
                    "world_size": world_size,
                    "grad_accum": grad_accum,
                    "elapsed_sec": round(time.time() - t0, 2),
                    **reward_summary,
                    **unique_summary,
                    **epoch_metrics,
                }
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(log_row, ensure_ascii=False) + "\n")
                print(
                    f"[Round {round_idx} | Epoch {epoch}] "
                    f"loss={epoch_metrics['loss']:.4f} "
                    f"pg={epoch_metrics['pg_loss']:.4f} "
                    f"kl={epoch_metrics['kl_loss']:.4f} "
                    f"clip={epoch_metrics['clip_fraction']:.3f} "
                    f"ratio={epoch_metrics['mean_ratio']:.4f} "
                    f"steps={int(epoch_metrics['steps'])} "
                    f"samples_per_rank={int(epoch_metrics['samples'])} "
                    f"uniq={unique_summary} "
                    f"rewards={reward_summary}",
                    flush=True,
                )

        if is_main:
            ckpt_dir = output_root / "checkpoints" / f"round_{round_idx}"
            adapter.save_pretrained(ckpt_dir)
        if world_size > 1:
            import torch.distributed as dist

            dist.barrier()

    if world_size > 1:
        import torch.distributed as dist

        dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train/flow_grpo_llada.yaml"),
        help="Path to the Flow-GRPO YAML config",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Optional override for model.name_or_path (e.g. an SFT checkpoint directory)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and datasets on CPU without loading models or GPU memory",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.model_path is not None:
        config["model"]["name_or_path"] = str(args.model_path)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    summary = validate_flow_grpo_setup(config)
    if args.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Dry-run OK: {args.config}")
        return 0
    train_flow_grpo(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
