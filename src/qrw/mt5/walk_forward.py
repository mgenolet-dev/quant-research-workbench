from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from qrw.analytics.metrics import compute_metrics
from qrw.analytics.overfitting import deflated_sharpe_ratio
from qrw.domain.models import BacktestMetrics, OverfittingReport
from qrw.mt5.loader import OHLCVSeries
from qrw.mt5.strategies.open_momentum import (
    OpenMomentumConfig,
    generate_positions,
    simulate_returns,
)


@dataclass(frozen=True)
class FoldSummary:
    fold_index: int
    selected_config: OpenMomentumConfig
    is_sharpe_annual: float
    oos_sharpe_annual: float
    oos_bars: int


@dataclass(frozen=True)
class WalkForwardResult:
    symbol: str
    folds: tuple[FoldSummary, ...]
    oos_metrics: BacktestMetrics
    overfitting: OverfittingReport
    total_grid_trials: int


def run_open_momentum_walk_forward(
    bars: OHLCVSeries,
    symbol: str,
    param_grid: list[OpenMomentumConfig],
    n_folds: int = 4,
    embargo_bars: int = 8,
    cost_bps: float = 1.0,
    periods_per_year: float = 252.0 * 26.0,
    prior_family_trials: int = 0,
) -> WalkForwardResult:
    if len(param_grid) == 0:
        raise ValueError("param_grid cannot be empty")
    n = len(bars)
    fold_size = n // (n_folds + 1)
    if fold_size < 40:
        raise ValueError(f"Not enough bars ({n}) for {n_folds} walk-forward folds")

    oos_returns_chunks: list[NDArray[np.float64]] = []
    oos_pos_chunks: list[NDArray[np.float64]] = []
    fold_summaries: list[FoldSummary] = []
    all_is_sharpes_period: list[float] = []

    for k in range(n_folds):
        is_end = (k + 1) * fold_size
        oos_start = is_end + embargo_bars
        oos_end = min(n, (k + 2) * fold_size)
        if oos_start >= oos_end - 10:
            break

        is_slice = bars.slice(0, is_end)
        oos_slice = bars.slice(oos_start, oos_end)

        best_cfg = param_grid[0]
        best_is_sr = -1e9
        for cfg in param_grid:
            pos_is = generate_positions(is_slice, cfg)
            ret_is = simulate_returns(is_slice, pos_is, cost_bps=cost_bps)
            m_is = compute_metrics(ret_is, pos_is, periods_per_year=periods_per_year)
            all_is_sharpes_period.append(m_is.sharpe_period)
            if m_is.sharpe_annual > best_is_sr:
                best_is_sr = m_is.sharpe_annual
                best_cfg = cfg

        pos_oos = generate_positions(oos_slice, best_cfg)
        ret_oos = simulate_returns(oos_slice, pos_oos, cost_bps=cost_bps)
        m_oos = compute_metrics(ret_oos, pos_oos, periods_per_year=periods_per_year)

        oos_returns_chunks.append(ret_oos)
        oos_pos_chunks.append(pos_oos)
        fold_summaries.append(
            FoldSummary(
                fold_index=k + 1,
                selected_config=best_cfg,
                is_sharpe_annual=best_is_sr,
                oos_sharpe_annual=m_oos.sharpe_annual,
                oos_bars=len(oos_slice),
            )
        )

    if not oos_returns_chunks:
        raise ValueError("Walk-forward produced zero valid OOS folds")

    combined_ret = np.concatenate(oos_returns_chunks)
    combined_pos = np.concatenate(oos_pos_chunks)
    oos_metrics = compute_metrics(combined_ret, combined_pos, periods_per_year=periods_per_year)

    total_trials = prior_family_trials + (len(param_grid) * len(fold_summaries))
    overfit = deflated_sharpe_ratio(
        metrics=oos_metrics,
        trial_count=total_trials,
        trial_sharpes_period=all_is_sharpes_period,
    )

    return WalkForwardResult(
        symbol=symbol,
        folds=tuple(fold_summaries),
        oos_metrics=oos_metrics,
        overfitting=overfit,
        total_grid_trials=len(param_grid),
    )
