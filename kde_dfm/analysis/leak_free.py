"""Leakage-controlled comparisons for kernel and state-source ablations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LeakFreeCheck:
    name: str
    passed: bool
    details: str


def assert_mask_disjoint(visible_mask, target_mask) -> None:
    """Visible and supervised masked positions must not overlap."""

    if len(visible_mask) != len(target_mask):
        raise ValueError("visible_mask and target_mask must have the same length")
    if any(bool(a) and bool(b) for a, b in zip(visible_mask, target_mask)):
        raise ValueError("Leakage detected: visible and target-masked positions overlap")


def compare_state_sources(shared_mask_scores, trajectory_scores) -> None:
    """Placeholder for the shared-mask vs trajectory-snapshot A6 comparison."""

    raise NotImplementedError("Implement after both state-source rollout pools are collected")
