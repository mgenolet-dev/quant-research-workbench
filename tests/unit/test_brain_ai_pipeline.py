import json
from pathlib import Path

import pytest

from qrw.analytics.overfitting import estimate_brain_dsr
from qrw.brain.ai_assistant import propose_validated_candidates
from qrw.brain.catalog_sync import seed_starter_catalog
from qrw.brain.client_adapter import (
    BrainSimConfig,
    BrainSimResult,
    CircuitBreakerOpenError,
    DryRunBrainRunner,
    RateLimitedBrainRunner,
)
from qrw.domain.models import Hypothesis
from qrw.storage.duckdb_store import DuckDBStore


class _SelfCorrectingMockLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        if self.calls == 1:
            return json.dumps(
                {
                    "candidates": [
                        {
                            "economic_intuition": "Broken syntax on purpose for retry test.",
                            "fastexpr": "fake_operator(close)",
                            "expected_turnover_note": "n/a",
                        }
                    ]
                }
            )
        return json.dumps(
            {
                "candidates": [
                    {
                        "economic_intuition": "Commutative variant A for deduplication test.",
                        "fastexpr": "rank(open + close)",
                        "expected_turnover_note": "Medium turnover",
                    },
                    {
                        "economic_intuition": "Commutative variant B should be deduplicated.",
                        "fastexpr": "rank(close + open)",
                        "expected_turnover_note": "Medium turnover",
                    },
                ]
            }
        )


class _TrippingRunner:
    def simulate_batch(self, expressions: list[str], cfg: BrainSimConfig) -> list[BrainSimResult]:
        raise RuntimeError("HTTP 429 Too Many Requests")


def test_ai_guardrail_retries_and_deduplicates(tmp_path: Path) -> None:
    store = DuckDBStore(tmp_path / "brain.duckdb")
    store.init_schema()
    seed_starter_catalog(store)

    hyp = Hypothesis(
        hypothesis_id="h_brain_1",
        domain="brain_cross_sectional",
        family_name="open_mom_test",
        rationale="Test self-correcting AST guardrail and commutative dedup.",
    )
    llm = _SelfCorrectingMockLLM()
    accepted, rejected = propose_validated_candidates(store, llm, hyp, max_retries=2)

    assert llm.calls == 2
    assert len(accepted) == 1
    assert any("Unknown operator" in r for r in rejected)
    assert any("Duplicate AST skipped" in r for r in rejected)


def test_rate_limited_runner_and_circuit_breaker() -> None:
    dry = DryRunBrainRunner()
    safe = RateLimitedBrainRunner(dry, max_batch_size=5, min_jitter_s=0.0, max_jitter_s=0.0)
    res = safe.simulate_batch(["rank(close - open)"], BrainSimConfig())
    assert len(res) == 1
    assert res[0].status == "dry_run_ok"

    tripped = RateLimitedBrainRunner(
        _TrippingRunner(), max_batch_size=5, min_jitter_s=0.0, max_jitter_s=0.0
    )
    with pytest.raises(CircuitBreakerOpenError):
        tripped.simulate_batch(["rank(close)"], BrainSimConfig())


def test_pending_candidates_and_brain_dsr(tmp_path: Path) -> None:
    store = DuckDBStore(tmp_path / "sim.duckdb")
    store.init_schema()
    seed_starter_catalog(store)
    hyp = Hypothesis(
        hypothesis_id="h_pend",
        domain="brain_cross_sectional",
        family_name="pend_fam",
        rationale="Check pending queue and DSR calculation.",
    )
    propose_validated_candidates(store, _SelfCorrectingMockLLM(), hyp, max_retries=2)
    pending = store.get_pending_candidates(limit=5)
    assert len(pending) == 1
    dsr = estimate_brain_dsr(sharpe_annual=1.6, trial_count=5)
    assert 0.0 <= dsr.deflated_sharpe_prob <= 1.0
