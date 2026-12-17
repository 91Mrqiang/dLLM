"""Paper figure entry points.

Implement figures from versioned aggregate tables, never by hand-editing results.
"""

from __future__ import annotations


def plot_main_results(*_args, **_kwargs):
    raise NotImplementedError("Implement after the main four-task result table is available")


def plot_bandwidth_beta_sweep(*_args, **_kwargs):
    raise NotImplementedError("Implement from ablation A1/A2 tables")


def plot_sample_efficiency(*_args, **_kwargs):
    raise NotImplementedError("Implement from generated-token accounting logs")


def plot_pass_at_k(*_args, **_kwargs):
    raise NotImplementedError("Implement from the diversity/collapse evaluation outputs")
