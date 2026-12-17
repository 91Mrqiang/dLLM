"""Entry point for multi-round sample -> KDE target -> LoRA update training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Training config must be a YAML mapping")
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {"seed", "model", "mixture", "rollouts", "objective", "training"}
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"Missing config sections: {missing}")

    tasks = config["mixture"].get("tasks", [])
    per_round = sum(int(task["samples_per_round"]) for task in tasks)
    expected_group = int(config["rollouts"]["group_size"])
    if tasks:
        print(
            f"Mixture: {len(tasks)} tasks, {per_round} prompts/round, "
            f"G={expected_group}, {per_round * expected_group} rollouts/round"
        )


def train(config: dict[str, Any]) -> None:
    if "data" in config and "objective" not in config:
        from .train_sft import train_sft

        train_sft(config)
        return
    validate_config(config)
    variant = str(config.get("objective", {}).get("variant", "kde_ce")).lower()
    if variant == "flow_grpo":
        from .train_flow_grpo import train_flow_grpo

        train_flow_grpo(config)
        return
    raise NotImplementedError(
        f"Training entry for variant '{variant}' is not wired yet. "
        "Use `python -m kde_dfm.train_sft` or `python -m kde_dfm.train_flow_grpo`."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train/main.yaml"),
        help="Path to the training YAML config",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and summarize config without loading a model",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    validate_config(config)
    if args.dry_run:
        print(f"Config OK: {args.config}")
        return 0
    train(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
