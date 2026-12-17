"""Collect ``G`` terminal rollouts per prompt and persist a replayable pool."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..models.llada import DiffusionModelAdapter


@dataclass
class RolloutRecord:
    round_index: int
    prompt_id: str
    task: str
    prompt: str
    group_id: str
    sample_id: int
    response: str
    reward: float
    token_ids: list[int]
    shared_visible_mask: list[bool]
    metadata: dict[str, Any] = field(default_factory=dict)


def append_jsonl(path: str | Path, records: Sequence[RolloutRecord]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def collect_round(
    adapter: DiffusionModelAdapter,
    prompts: Sequence[dict[str, Any]],
    *,
    round_index: int,
    group_size: int,
    output_path: str | Path,
    generation_kwargs: dict[str, Any] | None = None,
) -> list[RolloutRecord]:
    """Generate a balanced rollout pool and append it to JSONL.

    Reward functions and prompt rendering are injected by the caller so this
    module remains independent of the four task implementations.
    """

    if group_size <= 1:
        raise ValueError("group_size must be greater than 1 for group-relative advantages")

    records: list[RolloutRecord] = []
    for prompt in prompts:
        generations = adapter.generate_with_record(
            [prompt["text"]],
            group_size=group_size,
            **(generation_kwargs or {}),
        )
        if len(generations) != group_size:
            raise RuntimeError(
                f"Expected {group_size} generations for {prompt['prompt_id']}, "
                f"received {len(generations)}"
            )
        for generation in generations:
            records.append(
                RolloutRecord(
                    round_index=round_index,
                    prompt_id=prompt["prompt_id"],
                    task=prompt["task"],
                    prompt=prompt["text"],
                    group_id=f"{round_index}:{prompt['prompt_id']}",
                    sample_id=generation.sample_id,
                    response=prompt["decode"](generation.token_ids),
                    reward=float(prompt["reward"](generation.token_ids)),
                    token_ids=generation.token_ids,
                    shared_visible_mask=generation.shared_visible_mask,
                    metadata=generation.metadata,
                )
            )
    append_jsonl(output_path, records)
    return records
