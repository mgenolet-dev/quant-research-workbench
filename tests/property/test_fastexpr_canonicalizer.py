from hypothesis import given
from hypothesis import strategies as st

from qrw.brain.fastexpr.canonicalizer import canonical_ast_hash
from qrw.brain.fastexpr.parser import parse_fastexpr

_FIELDS = st.sampled_from(["close", "open", "high", "low", "vwap", "volume", "returns"])


@given(a=_FIELDS, b=_FIELDS)
def test_addition_and_multiplication_are_commutative(a: str, b: str) -> None:
    assert canonical_ast_hash(parse_fastexpr(f"rank({a} + {b})")) == canonical_ast_hash(
        parse_fastexpr(f"rank({b} + {a})")
    )
    assert canonical_ast_hash(parse_fastexpr(f"rank({a} * {b})")) == canonical_ast_hash(
        parse_fastexpr(f"rank({b} * {a})")
    )


@given(a=_FIELDS, b=_FIELDS, c=_FIELDS)
def test_addition_is_associative(a: str, b: str, c: str) -> None:
    h1 = canonical_ast_hash(parse_fastexpr(f"({a} + {b}) + {c}"))
    h2 = canonical_ast_hash(parse_fastexpr(f"{a} + ({b} + {c})"))
    assert h1 == h2


@given(a=_FIELDS, b=_FIELDS)
def test_comparison_flip_matches_canonical_hash(a: str, b: str) -> None:
    assert canonical_ast_hash(parse_fastexpr(f"{a} > {b}")) == canonical_ast_hash(
        parse_fastexpr(f"{b} < {a}")
    )


def test_subtraction_is_not_commutative() -> None:
    assert canonical_ast_hash(parse_fastexpr("close - open")) != canonical_ast_hash(
        parse_fastexpr("open - close")
    )
