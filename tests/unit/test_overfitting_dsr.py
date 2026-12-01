from pathlib import Path

import numpy as np

from qrw.analytics.metrics import compute_metrics
from qrw.analytics.overfitting import deflated_sharpe_ratio
from qrw.domain.models import Hypothesis
from qrw.storage.duckdb_store import DuckDBStore


def test_dsr_penalizes_multiple_testing() -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.0008, scale=0.01, size=500)
    metrics = compute_metrics(returns, periods_per_year=252.0)

    dsr_single = deflated_sharpe_ratio(metrics, trial_count=1)
    dsr_many = deflated_sharpe_ratio(metrics, trial_count=200)

    assert dsr_single.deflated_sharpe_prob > dsr_many.deflated_sharpe_prob
    assert dsr_many.expected_max_sharpe_period > 0.0


def test_duckdb_store_lineage_roundtrip(tmp_path: Path) -> None:
    db = DuckDBStore(tmp_path / "test.duckdb")
    db.init_schema()

    hyp = Hypothesis(
        hypothesis_id="h1",
        domain="mt5_timeseries",
        family_name="ndx_open_mom",
        rationale="Opening impulse persists over first 60 minutes on NDX.",
    )
    db.upsert_hypothesis(hyp)
    db.upsert_candidate("c1", "h1", "open_mom(30)", "hash_abc", 2, 1, "human")
    db.record_run(
        run_id="r1",
        candidate_id="c1",
        engine="mt5_walkforward",
        universe_or_symbol="NDX_M15",
        sharpe=1.45,
        turnover=0.25,
        returns_ann=0.18,
        max_drawdown=-0.08,
        trial_count_at_run=1,
        deflated_sharpe_prob=0.96,
        status="passed_triage",
        raw_payload={"folds": 5},
    )
    assert db.count_family_trials("ndx_open_mom") == 1
