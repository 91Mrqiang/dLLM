"""Countdown expression parsing and exact reward."""

from __future__ import annotations

import ast
from fractions import Fraction
from typing import Iterable


class CountdownExpressionError(ValueError):
    pass


def _eval_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise CountdownExpressionError("division by zero")
        return left / right
    raise CountdownExpressionError(f"Unsupported expression node: {type(node).__name__}")


def evaluate_expression(expression: str) -> Fraction:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CountdownExpressionError(str(exc)) from exc
    return _eval_node(tree)


def numbers_used(expression: str) -> list[Fraction]:
    tree = ast.parse(expression, mode="eval")
    return [
        Fraction(str(node.value))
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    ]


def countdown_reward(
    expression: str,
    target: int | float,
    numbers: Iterable[int | float],
) -> float:
    """Reward 1 only when the target is reached and every source number is used once."""

    try:
        value = evaluate_expression(expression)
        used = sorted(numbers_used(expression))
        expected = sorted(Fraction(str(number)) for number in numbers)
    except (
        CountdownExpressionError,
        SyntaxError,
        ValueError,
        TypeError,
        RecursionError,
        ZeroDivisionError,
        OverflowError,
    ):
        return 0.0
    return float(value == Fraction(str(target)) and used == expected)
