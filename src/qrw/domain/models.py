from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Hypothesis(BaseModel):
    model_config = {"frozen": True}

    hypothesis_id: str
    domain: Literal["mt5_timeseries", "brain_cross_sectional"]
    family_name: str
    rationale: str = Field(min_length=10)


class BacktestMetrics(BaseModel):
    model_config = {"frozen": True}

    n_observations: int
    periods_per_year: float
    sharpe_period: float
    sharpe_annual: float
    annualized_return: float
    max_drawdown: float
    turnover: float
    skewness: float
    excess_kurtosis: float


class OverfittingReport(BaseModel):
    model_config = {"frozen": True}

    trial_count: int
    expected_max_sharpe_period: float
    deflated_sharpe_prob: float
    is_significant_95: bool
