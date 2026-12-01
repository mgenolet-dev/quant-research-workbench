from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from qrw.domain.models import BacktestMetrics


def compute_metrics(
    returns: NDArray[np.float64],
    positions: NDArray[np.float64] | None = None,
    periods_per_year: float = 252.0,
) -> BacktestMetrics:
    clean = returns[np.isfinite(returns)]
    n = int(clean.shape[0])
    if n < 2:
        return BacktestMetrics(
            n_observations=n,
            periods_per_year=periods_per_year,
            sharpe_period=0.0,
            sharpe_annual=0.0,
            annualized_return=0.0,
            max_drawdown=0.0,
            turnover=0.0,
            skewness=0.0,
            excess_kurtosis=0.0,
        )

    mean_r = float(np.mean(clean))
    std_r = float(np.std(clean, ddof=1))
    sharpe_period = mean_r / std_r if std_r > 1e-12 else 0.0
    sharpe_annual = sharpe_period * math.sqrt(periods_per_year)

    equity = np.cumprod(1.0 + clean)
    total_return = float(equity[-1] - 1.0)
    years = n / periods_per_year
    if years > 0.0 and equity[-1] > 0.0:
        annualized_return = float(equity[-1] ** (1.0 / years) - 1.0)
    else:
        annualized_return = total_return

    running_peak = np.maximum.accumulate(equity)
    drawdowns = (equity / running_peak) - 1.0
    max_drawdown = float(np.min(drawdowns))

    if positions is not None and positions.shape[0] >= 2:
        pos_clean = np.nan_to_num(positions, nan=0.0)
        turnover = float(np.mean(np.abs(np.diff(pos_clean))))
    else:
        turnover = 0.0

    if std_r > 1e-12:
        z = (clean - mean_r) / std_r
        skewness = float(np.mean(z**3))
        excess_kurtosis = float(np.mean(z**4) - 3.0)
    else:
        skewness = 0.0
        excess_kurtosis = 0.0

    return BacktestMetrics(
        n_observations=n,
        periods_per_year=periods_per_year,
        sharpe_period=sharpe_period,
        sharpe_annual=sharpe_annual,
        annualized_return=annualized_return,
        max_drawdown=max_drawdown,
        turnover=turnover,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
    )
