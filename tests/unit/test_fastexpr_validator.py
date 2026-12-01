from qrw.brain.fastexpr.validator import FastExprValidator


def test_valid_group_neutralize_expression() -> None:
    expr = "group_neutralize(rank((close - open) / (high - low + 0.0001 * close)), sector)"
    report = FastExprValidator().validate(expr)
    assert report.is_valid
    assert report.fields_used == ("close", "high", "low", "open", "sector")
    assert report.errors == ()


def test_rejects_unknown_operator_and_bad_arity() -> None:
    validator = FastExprValidator()
    r1 = validator.validate("magic_op(close)")
    assert not r1.is_valid
    assert any("Unknown operator" in e for e in r1.errors)

    r2 = validator.validate("ts_delta(close)")
    assert not r2.is_valid
    assert any("positional args" in e for e in r2.errors)


def test_warns_on_trade_when_zero_exit() -> None:
    expr = "trade_when(ts_rank(ts_std_dev(returns, 20), 252) < 0.7, rank(close - open), 0)"
    report = FastExprValidator().validate(expr)
    assert report.is_valid
    assert len(report.warnings) == 1
    assert "freezes previous positions" in report.warnings[0]


def test_enforces_complexity_limits() -> None:
    validator = FastExprValidator(max_depth=3, max_numeric_params=1)
    report = validator.validate("rank(ts_delta(ts_mean(close, 5), 10))")
    assert not report.is_valid
    assert any("AST depth" in e for e in report.errors)
    assert any("Numeric parameter count" in e for e in report.errors)


def test_rejects_unit_mismatch_and_bad_group_arg() -> None:
    val = FastExprValidator()
    r_unit = val.validate("ts_decay_linear(-ts_zscore(log(volume + 1), 10), 8)")
    assert not r_unit.is_valid
    assert any("Incompatible units" in e for e in r_unit.errors)

    r_grp = val.validate("ts_decay_linear(-group_zscore((close - vwap), 10), 8)")
    assert not r_grp.is_valid
    assert any("group field" in e for e in r_grp.errors)

    r_ok = val.validate("group_neutralize(ts_decay_linear(-rank(volume / adv20 + 1), 8), sector)")
    assert r_ok.is_valid
