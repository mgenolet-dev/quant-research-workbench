from pathlib import Path

import numpy as np

from qrw.mt5.loader import OHLCVSeries, load_mt5_csv
from qrw.mt5.strategies.open_momentum import (
    OpenMomentumConfig,
    generate_positions,
    simulate_returns,
)
from qrw.mt5.walk_forward import run_open_momentum_walk_forward


def test_load_mt5_tab_separated_export(tmp_path: Path) -> None:
    csv_file = tmp_path / "NDX_M15.csv"
    lines = ["<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>"]
    for i in range(20):
        hour = 9 + (i // 4)
        minute = (i % 4) * 15
        px = 20000.0 + i * 5.0
        lines.append(
            f"2025.01.02\t{hour:02d}:{minute:02d}:00\t{px}\t{px + 5}\t{px - 5}\t{px + 2}\t100\t0\t1"
        )
    csv_file.write_text("\n".join(lines), encoding="utf-8")

    bars = load_mt5_csv(csv_file)
    assert len(bars) == 20
    assert bars.close[-1] > bars.close[0]


def test_open_momentum_has_no_lookahead() -> None:
    rng = np.random.default_rng(123)
    n = 120
    start = np.datetime64("2025-01-02T09:30")
    ts = np.array([start + np.timedelta64(i * 15, "m") for i in range(n)], dtype="datetime64[m]")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.002, size=n))
    bars1 = OHLCVSeries(
        timestamps=ts,
        open=close,
        high=close * 1.001,
        low=close * 0.999,
        close=close,
        volume=np.ones(n),
    )

    close_perturbed = close.copy()
    cutoff = 70
    close_perturbed[cutoff:] *= 1.5
    bars2 = OHLCVSeries(
        timestamps=ts,
        open=close_perturbed,
        high=close_perturbed * 1.001,
        low=close_perturbed * 0.999,
        close=close_perturbed,
        volume=np.ones(n),
    )

    cfg = OpenMomentumConfig(open_hour=9, open_minute=30, orb_bars=2, hold_bars=4)
    pos1 = generate_positions(bars1, cfg)
    pos2 = generate_positions(bars2, cfg)
    assert np.array_equal(pos1[:cutoff], pos2[:cutoff])


def test_costs_reduce_returns_and_walkforward_runs() -> None:
    rng = np.random.default_rng(9)
    days = 80
    bpd = 26
    n = days * bpd
    start = np.datetime64("2025-01-02T09:30")
    ts = np.array(
        [
            start + np.timedelta64(d, "D") + np.timedelta64(b * 15, "m")
            for d in range(days)
            for b in range(bpd)
        ],
        dtype="datetime64[m]",
    )
    close = 15000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.0015, size=n))
    bars = OHLCVSeries(
        timestamps=ts,
        open=close,
        high=close + 10.0,
        low=close - 10.0,
        close=close,
        volume=np.ones(n),
    )
    cfg = OpenMomentumConfig(min_impulse_atr=0.1)
    pos = generate_positions(bars, cfg)
    r_zero = simulate_returns(bars, pos, cost_bps=0.0)
    r_cost = simulate_returns(bars, pos, cost_bps=5.0)
    assert np.sum(r_cost) <= np.sum(r_zero)

    wf = run_open_momentum_walk_forward(bars, "TEST", [cfg], n_folds=3)
    assert len(wf.folds) == 3
    assert 0.0 <= wf.overfitting.deflated_sharpe_prob <= 1.0
