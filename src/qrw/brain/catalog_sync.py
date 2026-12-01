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
    BrainFieldMeta("adv20", "pv", 0.97, 42000, "20-day average dollar volume"),
    BrainFieldMeta("returns", "pv", 0.99, 110000, "Daily close-to-close return"),
    BrainFieldMeta("cap", "pv", 0.98, 48000, "Market capitalization"),
    BrainFieldMeta("sector", "group", 0.99, 80000, "GICS sector group"),
    BrainFieldMeta("subindustry", "group", 0.99, 55000, "GICS subindustry group"),
    BrainFieldMeta("split", "pv", 0.99, 12000, "Stock split factor"),
    BrainFieldMeta("dividend", "pv", 0.85, 14000, "Dividend amount"),
    BrainFieldMeta("fnd6_ebitda", "fundamental", 0.84, 9500, "Trailing EBITDA"),
    BrainFieldMeta("anl4_est_eps", "analyst", 0.78, 7200, "Consensus EPS estimate"),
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
