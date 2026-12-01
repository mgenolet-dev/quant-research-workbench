from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from qrw.storage.duckdb_store import DuckDBStore


@dataclass(frozen=True)
class BrainFieldMeta:
    field_id: str
    category: str
    coverage: float
    alpha_count: int
    description: str


STARTER_FIELDS: tuple[BrainFieldMeta, ...] = (
    BrainFieldMeta("open", "pv", 0.99, 95000, "Daily open price"),
    BrainFieldMeta("high", "pv", 0.99, 92000, "Daily high price"),
    BrainFieldMeta("low", "pv", 0.99, 92000, "Daily low price"),
    BrainFieldMeta("close", "pv", 0.99, 120000, "Daily close price"),
    BrainFieldMeta("vwap", "pv", 0.98, 65000, "Volume weighted average price"),
    BrainFieldMeta("volume", "pv", 0.99, 88000, "Daily share volume"),
    BrainFieldMeta("adv20", "pv", 0.97, 42000, "20-day average volume"),
    BrainFieldMeta("returns", "pv", 0.99, 110000, "Daily close-to-close return"),
    BrainFieldMeta("cap", "pv", 0.98, 48000, "Market capitalization"),
    BrainFieldMeta("sector", "group", 0.99, 80000, "GICS sector group"),
    BrainFieldMeta("subindustry", "group", 0.99, 55000, "GICS subindustry group"),
    BrainFieldMeta("industry", "group", 0.99, 60000, "GICS industry group"),
    # model16: Fundamental Scores (100% coverage, low alpha_count)
    BrainFieldMeta(
        "multi_factor_static_score_derivative",
        "model16",
        1.00,
        461,
        "Change in static multi-factor score vs prior period",
    ),
    BrainFieldMeta(
        "relative_valuation_rank_derivative",
        "model16",
        1.00,
        588,
        "Relative valuation rank based on valuation multiples",
    ),
    BrainFieldMeta(
        "multi_factor_acceleration_score_derivative",
        "model16",
        1.00,
        604,
        "Change in acceleration of multi-factor score",
    ),
    BrainFieldMeta(
        "growth_potential_rank_derivative",
        "model16",
        1.00,
        612,
        "Expected medium-term growth potential composite",
    ),
    BrainFieldMeta(
        "composite_factor_score_derivative",
        "model16",
        1.00,
        1161,
        "Momentum score based on analyst revisions (intraday variant)",
    ),
    BrainFieldMeta(
        "cashflow_efficiency_rank_derivative",
        "model16",
        1.00,
        1336,
        "Cash flow generation and operational profitability rank",
    ),
    BrainFieldMeta(
        "analyst_revision_rank_derivative",
        "model16",
        1.00,
        2318,
        "Recent price moves and analyst estimate revisions momentum",
    ),
    BrainFieldMeta(
        "earnings_certainty_rank_derivative",
        "model16",
        1.00,
        3394,
        "Sustainability and certainty of earnings quality",
    ),
    # model51: Systematic Risk Metrics (94%-97% coverage)
    BrainFieldMeta(
        "systematic_risk_last_30_days",
        "model51",
        0.97,
        1194,
        "R-squared vs SPY over last 30 calendar days",
    ),
    BrainFieldMeta(
        "correlation_last_90_days_spy",
        "model51",
        0.97,
        1498,
        "Pearson correlation with SPY over last 90 calendar days",
    ),
    BrainFieldMeta(
        "systematic_risk_last_60_days",
        "model51",
        0.96,
        1616,
        "R-squared vs SPY over last 60 calendar days",
    ),
    BrainFieldMeta(
        "beta_last_90_days_spy",
        "model51",
        0.97,
        2245,
        "Rolling beta vs SPY over last 90 calendar days",
    ),
    BrainFieldMeta(
        "unsystematic_risk_last_30_days",
        "model51",
        0.97,
        2436,
        "Idiosyncratic variance (1 - R^2 vs SPY) over 30 days",
    ),
    BrainFieldMeta(
        "unsystematic_risk_last_60_days",
        "model51",
        0.96,
        3280,
        "Idiosyncratic variance (1 - R^2 vs SPY) over 60 days",
    ),
)


def seed_starter_catalog(store: DuckDBStore) -> int:
    rows = [
        (f.field_id, f.category, f.coverage, f.alpha_count, f.description) for f in STARTER_FIELDS
    ]
    store.upsert_brain_fields(rows)
    return len(rows)


def import_catalog_json(store: DuckDBStore, json_path: Path) -> int:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Catalog JSON must be a list of field objects")
    rows: list[tuple[str, str, float, int, str]] = []
    for item in payload:
        rows.append(
            (
                str(item["id"]),
                str(item.get("category", "unknown")),
                float(item.get("coverage", 0.0)),
                int(item.get("alphaCount", item.get("alpha_count", 0))),
                str(item.get("description", "")),
            )
        )
    store.upsert_brain_fields(rows)
    return len(rows)
