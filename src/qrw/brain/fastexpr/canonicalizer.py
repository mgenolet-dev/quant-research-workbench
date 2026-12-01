from __future__ import annotations

import hashlib

from qrw.brain.fastexpr.ast_nodes import (
    BinaryOp,
    CompareOp,
    ExprNode,
    FieldRef,
    LogicalOp,
    NumberLiteral,
    StringLiteral,
    TernaryOp,
    UnaryOp,
)

_COMMUTATIVE_BINOPS = frozenset({"+", "*"})
_COMMUTATIVE_LOGOPS = frozenset({"&&", "||"})
_FLIP_COMPARE = {">": "<", ">=": "<="}


def _flatten_assoc(node: ExprNode, op: str) -> list[ExprNode]:
    if isinstance(node, (BinaryOp, LogicalOp)) and node.op == op:
        return _flatten_assoc(node.left, op) + _flatten_assoc(node.right, op)
    return [node]


def canonicalize_str(node: ExprNode) -> str:
    if isinstance(node, NumberLiteral):
        return node.value
    if isinstance(node, StringLiteral):
        return node.value
    if isinstance(node, FieldRef):
        return node.name
    if isinstance(node, UnaryOp):
        if node.op == "-" and isinstance(node.operand, UnaryOp) and node.operand.op == "-":
            return canonicalize_str(node.operand.operand)
        return f"({node.op}{canonicalize_str(node.operand)})"
    if isinstance(node, BinaryOp):
        if node.op in _COMMUTATIVE_BINOPS:
            parts = sorted(canonicalize_str(p) for p in _flatten_assoc(node, node.op))
            return f"({f' {node.op} '.join(parts)})"
        return f"({canonicalize_str(node.left)} {node.op} {canonicalize_str(node.right)})"
    if isinstance(node, LogicalOp):
        if node.op in _COMMUTATIVE_LOGOPS:
            parts = sorted(canonicalize_str(p) for p in _flatten_assoc(node, node.op))
            return f"({f' {node.op} '.join(parts)})"
        return f"({canonicalize_str(node.left)} {node.op} {canonicalize_str(node.right)})"
    if isinstance(node, CompareOp):
        left_s = canonicalize_str(node.left)
        right_s = canonicalize_str(node.right)
        if node.op in _FLIP_COMPARE:
            return f"({right_s} {_FLIP_COMPARE[node.op]} {left_s})"
        if node.op in ("==", "!=") and right_s < left_s:
            return f"({right_s} {node.op} {left_s})"
        return f"({left_s} {node.op} {right_s})"
    if isinstance(node, TernaryOp):
        return (
            f"({canonicalize_str(node.cond)} ? "
            f"{canonicalize_str(node.if_true)} : {canonicalize_str(node.if_false)})"
        )
    pos = [canonicalize_str(a) for a in node.pos_args]
    kws = sorted(f"{k.name}={canonicalize_str(k.value)}" for k in node.kw_args)
    return f"{node.name}({', '.join(pos + kws)})"


def canonical_ast_hash(node: ExprNode) -> str:
    canonical = canonicalize_str(node)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
