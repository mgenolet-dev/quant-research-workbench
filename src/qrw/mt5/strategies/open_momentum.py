from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from qrw.mt5.loader import OHLCVSeries


class OpenMomentumConfig(BaseModel):
    model_config = {"frozen": True}

    open_hour: int = Field(ge=0, le=23, default=9)
    open_minute: int = Field(ge=0, le=59, default=30)
    orb_bars: int = Field(ge=1, le=8, default=2)
    hold_bars: int = Field(ge=1, le=32, default=4)
    atr_window: int = Field(ge=5, le=200, default=20)
    min_impulse_atr: float = Field(ge=0.0, le=5.0, default=0.25)


def _compute_causal_atr(bars: OHLCVSeries, window: int) -> NDArray[np.float64]:
    n = len(bars)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = bars.high[0] - bars.low[0]
    for i in range(1, n):
        prev_c = bars.close[i - 1]
        tr[i] = max(
            bars.high[i] - bars.low[i],
            abs(bars.high[i] - prev_c),
            abs(bars.low[i] - prev_c),
        )
    atr = np.full(n, np.nan, dtype=np.float64)
    if n >= window:
        csum = np.cumsum(tr, dtype=np.float64)
        atr[window - 1 :] = (
            csum[window - 1 :] - np.concatenate(([0.0], csum[: n - window]))
        ) / window
    return atr


def generate_positions(bars: OHLCVSeries, cfg: OpenMomentumConfig) -> NDArray[np.float64]:
    """Generate target positions in {-1, 0, 1} using strictly causal bar data."""
    n = len(bars)
    positions = np.zeros(n, dtype=np.float64)
    atr = _compute_causal_atr(bars, cfg.atr_window)

    ts_minutes = bars.timestamps.astype("datetime64[m]")
    days = ts_minutes.astype("datetime64[D]")
    mins_of_day = (ts_minutes - days.astype("datetime64[m]")).astype(np.int64)
    target_min = cfg.open_hour * 60 + cfg.open_minute

    active_dir = 0.0
    remaining_hold = 0
    in_orb = False
    orb_count = 0
    session_open_price = 0.0
    prev_day = days[0]

    for i in range(n):
        if days[i] != prev_day:
            prev_day = days[i]
            in_orb = False
            orb_count = 0
            active_dir = 0.0
            remaining_hold = 0

        is_session_open = (
            not in_orb
            and target_min <= mins_of_day[i] < target_min + 60
            and (i == 0 or days[i - 1] != days[i] or mins_of_day[i - 1] < target_min)
        )
        if is_session_open:
            in_orb = True
            orb_count = 0
            session_open_price = bars.open[i]

        if in_orb:
            orb_count += 1
            if orb_count == cfg.orb_bars:
                in_orb = False
                if np.isfinite(atr[i]) and atr[i] > 1e-12:
                    impulse = (bars.close[i] - session_open_price) / atr[i]
                    if abs(impulse) >= cfg.min_impulse_atr:
                        active_dir = 1.0 if impulse > 0.0 else -1.0
                        remaining_hold = cfg.hold_bars
            positions[i] = active_dir
            continue

        if remaining_hold > 0:
            positions[i] = active_dir
            remaining_hold -= 1
            if remaining_hold == 0:
                active_dir = 0.0
        else:
            positions[i] = 0.0

    return positions


def simulate_returns(
    bars: OHLCVSeries,
    positions: NDArray[np.float64],
    cost_bps: float = 1.0,
) -> NDArray[np.float64]:
    """Apply positions[t] strictly to bar return t -> t+1 minus transaction costs."""
    bar_ret = np.zeros(len(bars), dtype=np.float64)
    bar_ret[1:] = (bars.close[1:] / bars.close[:-1]) - 1.0

    lagged_pos = np.zeros(len(bars), dtype=np.float64)
    lagged_pos[1:] = positions[:-1]

    pos_change = np.zeros(len(bars), dtype=np.float64)
    pos_change[1:] = np.abs(positions[1:] - positions[:-1])
    costs = pos_change * (cost_bps / 10_000.0)
    return (lagged_pos * bar_ret) - costs
