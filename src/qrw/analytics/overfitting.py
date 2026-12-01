from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np

from qrw.domain.models import BacktestMetrics, OverfittingReport

_NORM = NormalDist(0.0, 1.0)
_EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe_period(
    trial_count: int,
    trial_sharpes_period: Sequence[float] | None = None,
    fallback_std: float = 0.02,
) -> float:
    """Bailey & Lopez de Prado (2014) expected max Sharpe under H0 across N trials."""
    if trial_count <= 1:
        return 0.0

    if trial_sharpes_period is not None and len(trial_sharpes_period) >= 2:
        arr = np.asarray(trial_sharpes_period, dtype=np.float64)
        std_sr = float(np.std(arr, ddof=1))
        std_sr = max(std_sr, 1e-6)
    else:
        std_sr = fallback_std

    p1 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / trial_count))
    p2 = max(1e-12, min(1.0 - 1e-12, 1.0 - 1.0 / (trial_count * math.e)))
    z_max = (1.0 - _EULER_GAMMA) * _NORM.inv_cdf(p1) + _EULER_GAMMA * _NORM.inv_cdf(p2)
    return max(0.0, std_sr * z_max)


def deflated_sharpe_ratio(
    metrics: BacktestMetrics,
    trial_count: int,
    trial_sharpes_period: Sequence[float] | None = None,
) -> OverfittingReport:
    """Compute Deflated Sharpe Ratio probability adjusting for trials and non-normality."""
    n_obs = metrics.n_observations
    if n_obs < 3:
        return OverfittingReport(
            trial_count=max(1, trial_count),
            expected_max_sharpe_period=0.0,
            deflated_sharpe_prob=0.0,
            is_significant_95=False,
        )

    sr = metrics.sharpe_period
    sr0 = expected_max_sharpe_period(
        trial_count=max(1, trial_count),
        trial_sharpes_period=trial_sharpes_period,
    )
    pearson_kurtosis = metrics.excess_kurtosis + 3.0
    var_denom = 1.0 - metrics.skewness * sr + ((pearson_kurtosis - 1.0) / 4.0) * (sr**2)
    denom = math.sqrt(max(var_denom, 1e-12))
    z_stat = ((sr - sr0) * math.sqrt(n_obs - 1)) / denom
    dsr_prob = _NORM.cdf(z_stat)

    return OverfittingReport(
        trial_count=max(1, trial_count),
        expected_max_sharpe_period=sr0,
        deflated_sharpe_prob=dsr_prob,
        is_significant_95=dsr_prob >= 0.95,
    )


def estimate_brain_dsr(
    sharpe_annual: float,
    trial_count: int,
    n_days: int = 2520,
) -> OverfittingReport:
    """Approximate DSR for cross-sectional daily backtest summary metrics."""
    sr_period = sharpe_annual / math.sqrt(252.0)
    proxy = BacktestMetrics(
        n_observations=n_days,
        periods_per_year=252.0,
        sharpe_period=sr_period,
        sharpe_annual=sharpe_annual,
        annualized_return=0.0,
        max_drawdown=0.0,
        turnover=0.0,
        skewness=0.0,
        excess_kurtosis=0.0,
    )
    return deflated_sharpe_ratio(proxy, trial_count=trial_count)
