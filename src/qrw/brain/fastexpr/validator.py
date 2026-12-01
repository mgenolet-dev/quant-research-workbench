from __future__ import annotations

from dataclasses import dataclass, field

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
    ast_depth,
    count_numeric_params,
)
from qrw.brain.fastexpr.canonicalizer import canonical_ast_hash, canonicalize_str
from qrw.brain.fastexpr.parser import FastExprSyntaxError, parse_fastexpr


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    min_args: int
    max_args: int
    allowed_kwargs: frozenset[str] = frozenset()


DEFAULT_OPERATORS: dict[str, OperatorSpec] = {
    s.name: s
    for s in [
        OperatorSpec("rank", 1, 2, frozenset({"rate"})),
        OperatorSpec("zscore", 1, 1),
        OperatorSpec("winsorize", 1, 1, frozenset({"std"})),
        OperatorSpec("scale", 1, 1, frozenset({"scale", "longscale", "shortscale"})),
        OperatorSpec("abs", 1, 1),
        OperatorSpec("log", 1, 1),
        OperatorSpec("sign", 1, 1),
        OperatorSpec("sqrt", 1, 1),
        OperatorSpec("clamp", 3, 3),
        OperatorSpec("if_else", 3, 3),
        OperatorSpec("trade_when", 3, 3),
        OperatorSpec("ts_delta", 2, 2),
        OperatorSpec("ts_delay", 2, 2),
        OperatorSpec("ts_mean", 2, 2),
        OperatorSpec("ts_sum", 2, 2),
        OperatorSpec("ts_std_dev", 2, 2),
        OperatorSpec("ts_zscore", 2, 2),
        OperatorSpec("ts_rank", 2, 2, frozenset({"constant"})),
        OperatorSpec("ts_min", 2, 2),
        OperatorSpec("ts_max", 2, 2),
        OperatorSpec("ts_corr", 3, 3),
        OperatorSpec("ts_covariance", 3, 3),
        OperatorSpec("ts_decay_linear", 2, 2, frozenset({"dense"})),
        OperatorSpec("group_neutralize", 2, 2),
        OperatorSpec("group_rank", 2, 2),
        OperatorSpec("group_zscore", 2, 2),
        OperatorSpec("vec_sum", 1, 1),
        OperatorSpec("vec_avg", 1, 1),
    ]
}


@dataclass(frozen=True)
class ValidationReport:
    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    canonical_expr: str = ""
    canonical_hash: str = ""
    depth: int = 0
    param_count: int = 0
    fields_used: tuple[str, ...] = ()


@dataclass
class FastExprValidator:
    operators: dict[str, OperatorSpec] = field(default_factory=lambda: dict(DEFAULT_OPERATORS))
    allowed_fields: frozenset[str] | None = None
    max_depth: int = 8
    max_numeric_params: int = 6

    def validate(self, expression: str) -> ValidationReport:
        try:
            ast = parse_fastexpr(expression)
        except FastExprSyntaxError as exc:
            return ValidationReport(is_valid=False, errors=(str(exc),))

        errors: list[str] = []
        warnings: list[str] = []
        fields: set[str] = set()
        self._walk(ast, errors, warnings, fields)

        depth = ast_depth(ast)
        params = count_numeric_params(ast)
        if depth > self.max_depth:
            errors.append(f"AST depth {depth} exceeds max_depth={self.max_depth}")
        if params > self.max_numeric_params:
            errors.append(
                f"Numeric parameter count {params} exceeds "
                f"max_numeric_params={self.max_numeric_params}"
            )

        return ValidationReport(
            is_valid=len(errors) == 0,
            errors=tuple(errors),
            warnings=tuple(warnings),
            canonical_expr=canonicalize_str(ast),
            canonical_hash=canonical_ast_hash(ast),
            depth=depth,
            param_count=params,
            fields_used=tuple(sorted(fields)),
        )

    def _walk(
        self,
        node: ExprNode,
        errors: list[str],
        warnings: list[str],
        fields: set[str],
    ) -> None:
        if isinstance(node, (NumberLiteral, StringLiteral)):
            return
        if isinstance(node, FieldRef):
            fields.add(node.name)
            if self.allowed_fields is not None and node.name not in self.allowed_fields:
                errors.append(f"Unknown field '{node.name}'")
            return
        if isinstance(node, UnaryOp):
            self._walk(node.operand, errors, warnings, fields)
            return
        if isinstance(node, (BinaryOp, CompareOp, LogicalOp)):
            self._walk(node.left, errors, warnings, fields)
            self._walk(node.right, errors, warnings, fields)
            return
        if isinstance(node, TernaryOp):
            self._walk(node.cond, errors, warnings, fields)
            self._walk(node.if_true, errors, warnings, fields)
            self._walk(node.if_false, errors, warnings, fields)
            return

        spec = self.operators.get(node.name)
        if spec is None:
            errors.append(f"Unknown operator '{node.name}'")
        else:
            n_pos = len(node.pos_args)
            if not (spec.min_args <= n_pos <= spec.max_args):
                errors.append(
                    f"Operator '{node.name}' expects {spec.min_args}..{spec.max_args} "
                    f"positional args, got {n_pos}"
                )
            for kw in node.kw_args:
                if kw.name not in spec.allowed_kwargs:
                    errors.append(f"Operator '{node.name}' does not accept kwarg '{kw.name}'")

        if node.name == "trade_when" and len(node.pos_args) == 3:
            third = node.pos_args[2]
            if isinstance(third, NumberLiteral) and third.value == "0":
                warnings.append(
                    "trade_when(..., 0) freezes previous positions instead of exiting; "
                    "use -1 to hold or a boolean exit condition to close."
                )

        for arg in node.pos_args:
            self._walk(arg, errors, warnings, fields)
        for kw in node.kw_args:
            self._walk(kw.value, errors, warnings, fields)
