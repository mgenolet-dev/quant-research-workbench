from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from lark import Lark, Token, Transformer
from lark.exceptions import LarkError

from qrw.brain.fastexpr.ast_nodes import (
    BinaryOp,
    CompareOp,
    ExprNode,
    FieldRef,
    FuncCall,
    KeywordArg,
    LogicalOp,
    NumberLiteral,
    StringLiteral,
    TernaryOp,
    UnaryOp,
)

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")


class FastExprSyntaxError(ValueError):
    """Raised when a FASTEXPR string cannot be parsed."""


def _normalize_number(raw: str) -> str:
    val = float(raw)
    if val == 0.0:
        return "0"
    return f"{val:.12g}"


class _AstTransformer(Transformer[Token, ExprNode]):
    def number(self, items: list[Token]) -> NumberLiteral:
        return NumberLiteral(_normalize_number(str(items[0])))

    def string(self, items: list[Token]) -> StringLiteral:
        return StringLiteral(str(items[0]))

    def field(self, items: list[Token]) -> FieldRef:
        return FieldRef(str(items[0]))

    def neg(self, items: list[Any]) -> ExprNode:
        operand = cast(ExprNode, items[1])
        if isinstance(operand, NumberLiteral):
            return NumberLiteral(_normalize_number(f"-{operand.value}"))
        return UnaryOp("-", operand)

    def logical_not(self, items: list[Any]) -> UnaryOp:
        return UnaryOp("!", cast(ExprNode, items[1]))

    def add(self, items: list[Any]) -> BinaryOp:
        return BinaryOp("+", cast(ExprNode, items[0]), cast(ExprNode, items[2]))

    def sub(self, items: list[Any]) -> BinaryOp:
        return BinaryOp("-", cast(ExprNode, items[0]), cast(ExprNode, items[2]))

    def binop(self, items: list[Any]) -> BinaryOp:
        return BinaryOp(str(items[1]), cast(ExprNode, items[0]), cast(ExprNode, items[2]))

    def power(self, items: list[Any]) -> BinaryOp:
        return BinaryOp("^", cast(ExprNode, items[0]), cast(ExprNode, items[1]))

    def compare(self, items: list[Any]) -> CompareOp:
        return CompareOp(str(items[1]), cast(ExprNode, items[0]), cast(ExprNode, items[2]))

    def logical_and(self, items: list[Any]) -> LogicalOp:
        return LogicalOp("&&", cast(ExprNode, items[0]), cast(ExprNode, items[1]))

    def logical_or(self, items: list[Any]) -> LogicalOp:
        return LogicalOp("||", cast(ExprNode, items[0]), cast(ExprNode, items[1]))

    def ternary(self, items: list[Any]) -> TernaryOp:
        return TernaryOp(
            cast(ExprNode, items[0]),
            cast(ExprNode, items[1]),
            cast(ExprNode, items[2]),
        )

    def kwarg(self, items: list[Any]) -> KeywordArg:
        return KeywordArg(str(items[0]), cast(ExprNode, items[1]))

    def posarg(self, items: list[Any]) -> ExprNode:
        return cast(ExprNode, items[0])

    def arg_list(self, items: list[Any]) -> Any:
        return items

    def func_call(self, items: list[Any]) -> FuncCall:
        name = str(items[0])
        raw_args = items[1] if len(items) > 1 and items[1] is not None else []
        pos_args: list[ExprNode] = []
        kw_args: list[KeywordArg] = []
        seen_kw = False
        for item in raw_args:
            if isinstance(item, KeywordArg):
                seen_kw = True
                kw_args.append(item)
            else:
                if seen_kw:
                    raise FastExprSyntaxError(
                        f"Positional argument cannot follow keyword argument in '{name}()'"
                    )
                pos_args.append(cast(ExprNode, item))
        return FuncCall(name=name, pos_args=tuple(pos_args), kw_args=tuple(kw_args))


@lru_cache(maxsize=1)
def _get_parser() -> Lark:
    return Lark(_GRAMMAR_PATH.read_text(encoding="utf-8"), parser="lalr")


def parse_fastexpr(expression: str) -> ExprNode:
    text = expression.strip()
    if not text:
        raise FastExprSyntaxError("Expression cannot be empty")
    try:
        tree = _get_parser().parse(text)
        return _AstTransformer().transform(tree)
    except FastExprSyntaxError:
        raise
    except LarkError as exc:
        raise FastExprSyntaxError(f"Invalid FASTEXPR syntax: {exc}") from exc
