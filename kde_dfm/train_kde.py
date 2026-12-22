"""Multi-round KDE-CE (and RWR ablation) trainer for masked diffusion / discrete flow LMs.

Uses the exact multi-sample KDE posterior target from ``kde_dfm.targets``:
  1. For each prompt, collect ``G`` clean rollouts and exact task rewards.
  2. Sample an intermediate masked state ``x_t`` (masking response tokens up to the
     first EOS token) and compute normalized Hamming kernel similarity ``K(y_j, x_t)``
     over visible positions (or constant kernel for RWR ablation).
  3. Compute importance weights ``alpha_j = softmax(log K_j + beta * A_j)`` and ESS.
  4. Minimize exact smoothed cross-entropy ``CE(p_hat_t || p_theta(. | x_t))`` + optional KL
     against the frozen reference model via ``adapter.reference_mode()``.

Examples:
    # CPU dry-run check:
    python -m kde_dfm.train_kde --config configs/train/kde_ce_sflm_sft.yaml --dry-run

    # 4x A30 DDP KDE-CE training from SFT warm-start:
    torchrun --nproc_per_node=4 -m kde_dfm.train_kde --config configs/train/kde_ce_sflm_sft.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .data.datasets import DEFAULT_DATA_DIR, load_task_pools, score_response
from .data.mixture import TASK_ORDER, build_balanced_mixture, write_manifest
from .eval.evaluate import evaluate_prediction, format_prompt_for_sflm
from .rollouts.collect import RolloutRecord, append_jsonl
from .targets.flow_grpo import sample_masked_inputs
from .targets.kde import compute_weights
from .targets.kernels import hamming_kernel
from .train_flow_grpo import (
    build_adapter,
    collect_group_generations,
    find_effective_response_end,
    gather_task_rewards,
    init_distributed,
    load_config,
    resolve_grad_accum_steps,
    seed_everything,
    sync_and_shard_cached_samples,
)


@dataclass(frozen=True)
class KDEObjectiveConfig:
    variant: str = "kde_ce"  # kde_ce | rwr | hard_kde
    beta: float = 2.0
    bandwidth: float = 0.2
    epsilon: float = 0.01
    lambda_kl: float = 0.02
    advantage_clip: float = 2.0
    advantage_std_eps: float = 0.05
    num_mask_samples: int = 4
    min_mask_ratio: float = 0.15
    max_mask_ratio: float = 0.95
    skip_zero_std_groups: bool = True
    anchor_mode: str = "all"  # all | positive_or_all


@dataclass
class CachedKDESample:
    """Memory-efficient sparse representation of one KDE-CE masked training state."""

    prompt_id: str
    task: str
    masked_ids: Any  # CPU LongTensor [L]
    masked_positions: Any  # CPU LongTensor [M]
    group_target_tokens: Any  # CPU LongTensor [G, M]
    alpha: Any  # CPU FloatTensor [G]
    ess: float


def build_kde_config(config: dict[str, Any]) -> KDEObjectiveConfig:
    obj = config.get("objective", {})
    return KDEObjectiveConfig(
        variant=str(obj.get("variant", "kde_ce")).lower(),
        beta=float(obj.get("beta", 2.0)),
        bandwidth=float(obj.get("bandwidth", 0.2)),
        epsilon=float(obj.get("epsilon", 0.01)),
        lambda_kl=float(obj.get("lambda_kl", 0.02)),
        advantage_clip=float(obj.get("advantage_clip", 2.0)),
        advantage_std_eps=float(obj.get("advantage_std_eps", 0.05)),
        num_mask_samples=int(obj.get("num_mask_samples", 4)),
        min_mask_ratio=float(obj.get("min_mask_ratio", 0.15)),
        max_mask_ratio=float(obj.get("max_mask_ratio", 0.95)),
        skip_zero_std_groups=bool(obj.get("skip_zero_std_groups", True)),
        anchor_mode=str(obj.get("anchor_mode", "all")),
    )


def sparse_masked_kde_ce(
    student_logits,
    masked_positions,
    group_target_tokens,
    alpha,
    *,
    epsilon: float = 0.01,
):
    """Exact smoothed KDE cross-entropy without materializing dense ``[M, V]`` targets.

    Algebraically identical to ``masked_kde_ce(student_logits, target_probs, masked_positions)``
    where ``target_probs = (1 - eps) * sum_g alpha_g * one_hot(y_g) + eps / V``.
    """

    import torch
    import torch.nn.functional as F

    positions = torch.as_tensor(masked_positions, dtype=torch.long, device=student_logits.device)
    if positions.numel() == 0:
        raise ValueError("masked_positions must be non-empty")

    sel_logits = student_logits.index_select(0, positions).float()  # [M, V]
    log_probs = F.log_softmax(sel_logits, dim=-1)  # [M, V]

    targets = torch.as_tensor(group_target_tokens, dtype=torch.long, device=student_logits.device)  # [G, M]
    weights = torch.as_tensor(alpha, dtype=torch.float32, device=student_logits.device)  # [G]

    # Gather log p_theta(y_{g, m} | x_t) for each group member g at each masked position m
    gathered_lp = log_probs.gather(dim=1, index=targets.transpose(0, 1))  # [M, G]
    weighted_nll = -(gathered_lp * weights.unsqueeze(0)).sum(dim=1)  # [M]

    if epsilon > 0.0:
        # Exclude SUBS-masked forbidden logits (e.g. mask_token_id set to -1e9) from uniform smoothing
        valid_vocab = sel_logits > -1e8
        safe_lp = torch.where(valid_vocab, log_probs, torch.zeros_like(log_probs))
        uniform_nll = -safe_lp.sum(dim=-1) / valid_vocab.sum(dim=-1).clamp_min(1).to(log_probs.dtype)
        per_pos = (1.0 - float(epsilon)) * weighted_nll + float(epsilon) * uniform_nll
    else:
        per_pos = weighted_nll
    return per_pos.mean()


def build_cached_kde_samples(
    adapter,
    group_records: list[RolloutRecord],
    kde_cfg: KDEObjectiveConfig,
    *,
    seed: int,
) -> list[CachedKDESample]:
    """Construct KDE-weighted masked training states for one prompt rollout group."""

    import torch

    if not group_records:
        return []

    rewards = [float(rec.reward) for rec in group_records]
    if kde_cfg.skip_zero_std_groups and len(rewards) > 1 and float(np.std(rewards)) < 1e-8:
        return []

    # Pad all group sequences to common length (normally already equal within a group)
    eos_id = int(getattr(getattr(adapter, "tokenizer", None), "eos_token_id", 0) or 0)
    max_len = max(len(rec.token_ids) for rec in group_records)
    group_matrix = np.full((len(group_records), max_len), eos_id, dtype=np.int64)
    for g_idx, rec in enumerate(group_records):
        group_matrix[g_idx, : len(rec.token_ids)] = np.asarray(rec.token_ids, dtype=np.int64)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))

    cached: list[CachedKDESample] = []
    for anchor_idx, rec in enumerate(group_records):
        if kde_cfg.anchor_mode == "positive_or_all" and max(rewards) > 0.0 and rec.reward <= 0.0:
            continue

        prompt_len = int(rec.metadata.get("prompt_length", sum(rec.shared_visible_mask)))
        clean_cpu = torch.tensor(group_matrix[anchor_idx], dtype=torch.long)
        if clean_cpu.numel() <= prompt_len:
            continue
        resp_end = find_effective_response_end(group_matrix[anchor_idx], prompt_len, eos_id)

        for _ in range(kde_cfg.num_mask_samples):
            u = float(rng.uniform(kde_cfg.min_mask_ratio, kde_cfg.max_mask_ratio))
            masked_cpu, masked_pos_cpu = sample_masked_inputs(
                clean_cpu,
                prompt_length=prompt_len,
                mask_token_id=adapter.mask_token_id,
                mask_ratio=u,
                generator=gen,
                response_end=resp_end,
            )

            # Visible positions for Hamming kernel: unmasked positions within [0, resp_end)
            visible_mask = np.zeros(max_len, dtype=bool)
            visible_mask[:resp_end] = True
            visible_mask[masked_pos_cpu.numpy()] = False
            if not visible_mask.any():
                visible_mask[:prompt_len] = True

            if kde_cfg.variant == "rwr":
                kernel_scores = np.ones(len(group_records), dtype=np.float64)
            elif kde_cfg.variant == "hard_kde":
                kernel_scores = hamming_kernel(
                    group_matrix,
                    visible_mask,
                    bandwidth=0.0,
                    reference=group_matrix[anchor_idx],
                )
            else:
                kernel_scores = hamming_kernel(
                    group_matrix,
                    visible_mask,
                    bandwidth=kde_cfg.bandwidth,
                    reference=group_matrix[anchor_idx],
                )

            kde_w = compute_weights(
                kernel_scores,
                rewards,
                beta=kde_cfg.beta,
                advantage_clip=kde_cfg.advantage_clip,
                advantage_std_eps=kde_cfg.advantage_std_eps,
            )

            pos_np = masked_pos_cpu.numpy()
            group_targets = torch.tensor(group_matrix[:, pos_np], dtype=torch.long)

            cached.append(
                CachedKDESample(
                    prompt_id=rec.prompt_id,
                    task=rec.task,
                    masked_ids=masked_cpu,
                    masked_positions=masked_pos_cpu,
                    group_target_tokens=group_targets,
                    alpha=torch.tensor(kde_w.alpha, dtype=torch.float32),
                    ess=float(kde_w.ess),
                )
            )
    return cached


def run_kde_epoch(
    adapter,
    samples: list[CachedKDESample],
    optimizer,
    kde_cfg: KDEObjectiveConfig,
    *,
    grad_accum_steps: int = 4,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Run one optimization epoch over cached KDE-CE masked states."""

    import torch
    import torch.nn.functional as F

    if not samples:
        return {
            "steps": 0.0,
            "samples": 0.0,
            "loss": 0.0,
            "kde_ce_loss": 0.0,
            "kl_loss": 0.0,
            "mean_ess": 0.0,
        }

    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)

    adapter.model.train()
    optimizer.zero_grad(set_to_none=True)

    device_type = "cuda" if "cuda" in str(adapter.device) else "cpu"
    autocast_enabled = bool(use_bf16 and device_type == "cuda")
    has_no_sync = hasattr(adapter.model, "no_sync")

    totals = {"loss": 0.0, "kde_ce_loss": 0.0, "kl_loss": 0.0, "mean_ess": 0.0}
    optim_steps = 0

    for idx, sample_idx in enumerate(order, start=1):
        sample = samples[sample_idx]
        masked_dev = sample.masked_ids.to(adapter.device)
        pos_dev = sample.masked_positions.to(adapter.device)
        targets_dev = sample.group_target_tokens.to(adapter.device)
        alpha_dev = sample.alpha.to(adapter.device)

        is_sync_step = (idx % grad_accum_steps == 0) or (idx == len(order))
        sync_ctx = adapter.model.no_sync() if (has_no_sync and not is_sync_step) else nullcontext()

        ref_lp = None
        if kde_cfg.lambda_kl > 0.0:
            with torch.no_grad(), adapter.reference_mode():
                with torch.autocast(
                    device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled
                ):
                    ref_logits = adapter.score_tokens(masked_dev, masked_positions=pos_dev)
                ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
                del ref_logits

        with sync_ctx:
            with torch.autocast(
                device_type=device_type, dtype=torch.bfloat16, enabled=autocast_enabled
            ):
                student_logits = adapter.score_tokens(masked_dev)
                ce_loss = sparse_masked_kde_ce(
                    student_logits,
                    pos_dev,
                    targets_dev,
                    alpha_dev,
                    epsilon=kde_cfg.epsilon,
                )

                if ref_lp is not None:
                    stu_lp = F.log_softmax(student_logits.index_select(0, pos_dev).float(), dim=-1)
                    kl_val = F.kl_div(stu_lp, ref_lp, log_target=True, reduction="batchmean")
                    loss = ce_loss + float(kde_cfg.lambda_kl) * kl_val
                    del stu_lp, ref_lp
                else:
                    kl_val = torch.zeros((), device=student_logits.device, dtype=torch.float32)
                    loss = ce_loss

                scaled_loss = loss / float(grad_accum_steps)

            scaled_loss.backward()

        totals["loss"] += float(loss.detach().item())
        totals["kde_ce_loss"] += float(ce_loss.detach().item())
        totals["kl_loss"] += float(kl_val.detach().item())
        totals["mean_ess"] += float(sample.ess)
        del student_logits, ce_loss, kl_val, loss, scaled_loss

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


def validate_kde_setup(config: dict[str, Any]) -> dict[str, Any]:
    required = {"seed", "model", "mixture", "rollouts", "objective", "training"}
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    data_dir = Path(config["mixture"].get("data_dir", DEFAULT_DATA_DIR))
    pools = load_task_pools(data_dir=data_dir, split="train")
    tasks_cfg = config["mixture"]["tasks"]
    group_size = int(config["rollouts"]["group_size"])
    rounds = int(config["training"]["rounds"])
    kde_cfg = build_kde_config(config)

    per_round_prompts = sum(int(t["samples_per_round"]) for t in tasks_cfg)
    return {
        "run_name": config.get("run_name", "kde_ce"),
        "model_family": config["model"]["family"],
        "model_path": config["model"]["name_or_path"],
        "data_dir": str(data_dir),
        "train_pool_sizes": {k: len(v) for k, v in pools.items()},
        "rounds": rounds,
        "prompts_per_round": per_round_prompts,
        "group_size": group_size,
        "rollouts_per_round": per_round_prompts * group_size,
        "kde": asdict(kde_cfg),
    }


def train_kde(config: dict[str, Any]) -> None:
    """Execute multi-round KDE-CE (or RWR ablation) post-training."""

    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP

    rank, world_size, local_rank = init_distributed()
    is_main = rank == 0

    seed = int(config["seed"])
    seed_everything(seed + rank)

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    run_name = str(config.get("run_name", "kde_ce"))
    output_root = Path(config.get("output_dir", Path("runs") / run_name))
    if is_main:
        output_root.mkdir(parents=True, exist_ok=True)
        (output_root / "config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    data_dir = Path(config["mixture"].get("data_dir", DEFAULT_DATA_DIR))
    pools = load_task_pools(data_dir=data_dir, split="train")
    task_max_tokens = {
        str(t["name"]): int(t.get("max_new_tokens", 192)) for t in config["mixture"]["tasks"]
    }
    samples_per_task = int(config["mixture"]["tasks"][0]["samples_per_round"])

    kde_cfg = build_kde_config(config)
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
        lr=float(train_cfg.get("learning_rate", 1.5e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    rounds = int(train_cfg["rounds"])
    epochs_per_round = int(train_cfg.get("epochs_per_round", 2))
    grad_accum = resolve_grad_accum_steps(train_cfg, world_size)
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    group_size = int(rollout_cfg["group_size"])
    rollout_prompt_batch = max(1, int(rollout_cfg.get("rollout_prompt_batch_size", 1)))
    raw_block_len = rollout_cfg.get("block_length", 32)
    block_length = int(raw_block_len) if raw_block_len is not None else None
    model_family = str(config["model"]["family"]).lower()
    use_tinygsm_format = bool(rollout_cfg.get("use_tinygsm_format", False))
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
                version=str(config["mixture"].get("version", "mixture_v1.1_sft")),
                seed=seed,
                round_index=round_idx,
            )

        rank_items = mixture[rank::world_size]
        round_rollouts_path = output_root / "rollouts" / f"round_{round_idx}_rank_{rank}.jsonl"

        all_cached: list[CachedKDESample] = []
        task_rewards: dict[str, list[float]] = {task: [] for task in TASK_ORDER}
        task_uniques: dict[str, list[float]] = {task: [] for task in TASK_ORDER}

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
            max_new_tokens = task_max_tokens.get(task, 192)

            for chunk_start in range(0, len(task_entries), rollout_prompt_batch):
                chunk = task_entries[chunk_start : chunk_start + rollout_prompt_batch]
                batched_gens = collect_group_generations(
                    adapter,
                    chunk,
                    group_size=group_size,
                    max_new_tokens=max_new_tokens,
                    denoising_steps=int(rollout_cfg.get("denoising_steps", 64)),
                    block_length=block_length,
                    temperature=float(rollout_cfg.get("temperature", 1.0)),
                    remasking=str(rollout_cfg.get("remasking", "low_confidence")),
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
                    cached = build_cached_kde_samples(
                        adapter,
                        group_records,
                        kde_cfg,
                        seed=seed + round_idx * 100_000 + item_idx * 100 + rank,
                    )
                    all_cached.extend(cached)

        all_cached = sync_and_shard_cached_samples(all_cached, rank=rank, world_size=world_size)
        merged_rewards = gather_task_rewards(task_rewards, world_size=world_size)
        merged_uniques = gather_task_rewards(task_uniques, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for epoch in range(epochs_per_round):
            epoch_metrics = run_kde_epoch(
                adapter,
                all_cached,
                optimizer,
                kde_cfg,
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
                    f"[KDE Round {round_idx} | Epoch {epoch}] "
                    f"loss={epoch_metrics['loss']:.4f} "
                    f"ce={epoch_metrics['kde_ce_loss']:.4f} "
                    f"kl={epoch_metrics['kl_loss']:.4f} "
                    f"ess={epoch_metrics['mean_ess']:.2f} "
                    f"steps={int(epoch_metrics['steps'])} "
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
        default=Path("configs/train/kde_ce_sflm_sft.yaml"),
        help="Path to the KDE-CE YAML config",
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
    summary = validate_kde_setup(config)
    if args.dry_run:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Dry-run OK: {args.config}")
        return 0
    train_kde(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
