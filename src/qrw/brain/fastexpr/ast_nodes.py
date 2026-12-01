from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NumberLiteral:
    value: str


@dataclass(frozen=True)
class StringLiteral:
    value: str


@dataclass(frozen=True)
class FieldRef:
    name: str


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: ExprNode


@dataclass(frozen=True)
class BinaryOp:
    op: str
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True)
class CompareOp:
    op: str
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True)
class LogicalOp:
    op: str
    left: ExprNode
    right: ExprNode


@dataclass(frozen=True)
class TernaryOp:
    cond: ExprNode
    if_true: ExprNode
    if_false: ExprNode


@dataclass(frozen=True)
class KeywordArg:
    name: str
    value: ExprNode


@dataclass(frozen=True)
class FuncCall:
    name: str
    pos_args: tuple[ExprNode, ...]
    kw_args: tuple[KeywordArg, ...] = ()


ExprNode = (
    NumberLiteral
    | StringLiteral
    | FieldRef
    | UnaryOp
    | BinaryOp
    | CompareOp
    | LogicalOp
    | TernaryOp
    | FuncCall
)


def ast_depth(node: ExprNode) -> int:
    if isinstance(node, (NumberLiteral, StringLiteral, FieldRef)):
        return 1
    if isinstance(node, UnaryOp):
        return 1 + ast_depth(node.operand)
    if isinstance(node, (BinaryOp, CompareOp, LogicalOp)):
        return 1 + max(ast_depth(node.left), ast_depth(node.right))
    if isinstance(node, TernaryOp):
        return 1 + max(ast_depth(node.cond), ast_depth(node.if_true), ast_depth(node.if_false))
    children = [ast_depth(a) for a in node.pos_args] + [ast_depth(k.value) for k in node.kw_args]
    return 1 + (max(children) if children else 0)


def count_numeric_params(node: ExprNode) -> int:
    if isinstance(node, NumberLiteral):
        return 1
    if isinstance(node, (StringLiteral, FieldRef)):
        return 0
    if isinstance(node, UnaryOp):
        return count_numeric_params(node.operand)
    if isinstance(node, (BinaryOp, CompareOp, LogicalOp)):
        return count_numeric_params(node.left) + count_numeric_params(node.right)
    if isinstance(node, TernaryOp):
        return (
            count_numeric_params(node.cond)
            + count_numeric_params(node.if_true)
            + count_numeric_params(node.if_false)
        )
    return sum(count_numeric_params(a) for a in node.pos_args) + sum(
        count_numeric_params(k.value) for k in node.kw_args
    )
