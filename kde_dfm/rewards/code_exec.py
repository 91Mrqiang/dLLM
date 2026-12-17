"""Optional code-execution reward boundary.

Arbitrary generated code should only run inside an isolated container with CPU,
memory, time and filesystem limits. This scaffold intentionally does not execute
untrusted model output in the host process.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CodeExecutionResult:
    passed: bool
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


def execute_in_sandbox(code: str, tests: str, timeout_seconds: float = 5.0) -> CodeExecutionResult:
    raise NotImplementedError(
        "Connect this boundary to an isolated execution service; do not use host-process exec."
    )
