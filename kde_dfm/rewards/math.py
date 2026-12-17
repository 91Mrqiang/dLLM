"""GSM8K/MATH answer extraction and exact-match reward."""

from __future__ import annotations

import re


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last ``\\boxed{...}``, handling nested braces."""

    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    brace_start = text.find("{", idx)
    if brace_start == -1:
        return None
    depth = 0
    for pos in range(brace_start, len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : pos].strip()
    return None


def extract_final_answer(response: str) -> str:
    """Extract the final GSM8K/MATH answer from common response formats."""

    boxed = _extract_last_boxed(response)
    if boxed is not None:
        return boxed

    hashes = re.findall(r"####\s*(.+)", response)
    if hashes:
        return hashes[-1].strip().splitlines()[0].strip()

    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    answer = re.search(r"(?:answer|答案)\s*(?:is|[:：])\s*(.+)$", lines[-1], re.IGNORECASE)
    return (answer.group(1) if answer else lines[-1]).strip().rstrip(".")


def normalize_answer(answer: str) -> str:
    return re.sub(r"\s+", "", answer).strip().rstrip(".").lower()


def exact_match_reward(response: str, reference: str) -> float:
    """Training reward from the experiment plan: final-answer exact match."""

    return float(normalize_answer(extract_final_answer(response)) == normalize_answer(reference))
