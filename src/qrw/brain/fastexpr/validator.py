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

PRICE_FIELDS = frozenset({"open", "high", "low", "close", "vwap"})
SHARE_FIELDS = frozenset({"volume", "adv20"})
DIMLESS_FIELDS = frozenset({"returns", "split"})
GROUP_FIELDS = frozenset({"sector", "subindustry", "industry", "country", "market"})

GROUP_OPS = frozenset({"group_neutralize", "group_rank", "group_zscore"})
TS_WINDOW_OPS = frozenset(
    {
        "ts_delta",
        "ts_delay",
        "ts_mean",
        "ts_sum",
        "ts_std_dev",
        "ts_zscore",
        "ts_rank",
        "ts_min",
        "ts_max",
        "ts_decay_linear",
    }
)
DIMLESS_OUTPUT_OPS = frozenset(
    {
        "rank",
        "zscore",
        "ts_rank",
        "ts_zscore",
        "ts_corr",
        "group_rank",
        "group_zscore",
        "sign",
    }
)
UNIT_PRESERVING_OPS = frozenset(
    {
        "ts_mean",
        "ts_sum",
        "ts_delta",
        "ts_delay",
        "ts_std_dev",
        "ts_min",
        "ts_max",
        "ts_decay_linear",
        "winsorize",
        "abs",
        "group_neutralize",
        "scale",
    }
)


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
    group_fields: frozenset[str] = GROUP_FIELDS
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

    def _infer_unit(self, node: ExprNode, errors: list[str]) -> str:
        if isinstance(node, NumberLiteral):
            return "DIMLESS"
        if isinstance(node, StringLiteral):
            return "UNKNOWN"
        if isinstance(node, FieldRef):
            if node.name in PRICE_FIELDS:
                return "PRICE"
            if node.name in SHARE_FIELDS:
                return "SHARE"
            if node.name in DIMLESS_FIELDS:
                return "DIMLESS"
            if node.name in self.group_fields:
                return "GROUP"
            return "UNKNOWN"
        if isinstance(node, UnaryOp):
            return self._infer_unit(node.operand, errors)
        if isinstance(node, BinaryOp):
            u_left = self._infer_unit(node.left, errors)
            u_right = self._infer_unit(node.right, errors)
            if node.op in ("+", "-"):
                if u_left != "UNKNOWN" and u_right != "UNKNOWN" and u_left != u_right:
                    errors.append(f"Incompatible units for '{node.op}': {u_left} vs {u_right}")
                return u_left if u_left != "UNKNOWN" else u_right
            if node.op == "*":
                if u_left == "DIMLESS":
                    return u_right
                if u_right == "DIMLESS":
                    return u_left
                return "UNKNOWN"
            if node.op == "/":
                if u_left != "UNKNOWN" and u_left == u_right:
                    return "DIMLESS"
                if u_right == "DIMLESS":
                    return u_left
                return "UNKNOWN"
            return "UNKNOWN"
        if isinstance(node, (CompareOp, LogicalOp)):
            return "DIMLESS"
        if isinstance(node, TernaryOp):
            return self._infer_unit(node.if_true, errors)
        if node.name in DIMLESS_OUTPUT_OPS:
            return "DIMLESS"
        if node.name in UNIT_PRESERVING_OPS and node.pos_args:
            return self._infer_unit(node.pos_args[0], errors)
        if node.name == "trade_when" and len(node.pos_args) >= 2:
            return self._infer_unit(node.pos_args[1], errors)
        return "UNKNOWN"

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
        if isinstance(node, BinaryOp):
            self._walk(node.left, errors, warnings, fields)
            self._walk(node.right, errors, warnings, fields)
            if node.op in ("+", "-"):
                u_l = self._infer_unit(node.left, [])
                u_r = self._infer_unit(node.right, [])
                if u_l != "UNKNOWN" and u_r != "UNKNOWN" and u_l != u_r:
                    errors.append(f"Incompatible units for '{node.op}': {u_l} vs {u_r}")
            return
        if isinstance(node, (CompareOp, LogicalOp)):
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

        if node.name in GROUP_OPS and len(node.pos_args) >= 2:
            grp = node.pos_args[1]
            if not isinstance(grp, FieldRef) or grp.name not in self.group_fields:
                errors.append(
                    f"Operator '{node.name}' expects a group field "
                    f"(e.g. sector, subindustry) as arg 2"
                )

        if node.name in TS_WINDOW_OPS and len(node.pos_args) >= 2:
            win = node.pos_args[1]
            if not isinstance(win, NumberLiteral) or "." in win.value or float(win.value) <= 0:
                errors.append(f"Operator '{node.name}' expects a positive integer window as arg 2")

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
