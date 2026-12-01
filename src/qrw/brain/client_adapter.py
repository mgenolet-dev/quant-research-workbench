from __future__ import annotations

import importlib
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class BrainSimConfig:
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    decay: int = 4
    neutralization: str = "SUBINDUSTRY"


@dataclass(frozen=True)
class BrainSimResult:
    expression: str
    sharpe: float
    fitness: float
    turnover: float
    returns_ann: float
    max_drawdown: float
    self_corr: float
    status: str


class BrainSimRunner(Protocol):
    def simulate_batch(
        self, expressions: list[str], cfg: BrainSimConfig
    ) -> list[BrainSimResult]: ...


class CircuitBreakerOpenError(RuntimeError):
    """Raised when rate limits, auth challenge, or anti-bot responses occur."""


class DryRunBrainRunner:
    """Offline mock runner for CI, pipeline dry-runs, and unit tests."""

    def simulate_batch(self, expressions: list[str], cfg: BrainSimConfig) -> list[BrainSimResult]:
        results: list[BrainSimResult] = []
        for idx, expr in enumerate(expressions):
            sr = 1.28 + 0.14 * (idx % 3)
            results.append(
                BrainSimResult(
                    expression=expr,
                    sharpe=sr,
                    fitness=round(sr * 0.85, 2),
                    turnover=0.22,
                    returns_ann=0.11,
                    max_drawdown=-0.06,
                    self_corr=0.45,
                    status="dry_run_ok",
                )
            )
        return results


class OptionalLiveBrainRunner:
    """Lazy adapter around brain-login-and-sim for human-in-the-loop sessions."""

    def simulate_batch(self, expressions: list[str], cfg: BrainSimConfig) -> list[BrainSimResult]:
        try:
            mod: Any = importlib.import_module("brain_login_and_sim")
        except ImportError as exc:
            raise RuntimeError(
                "Optional package 'brain-login-and-sim' is not installed. "
                "Install it separately for live sessions or use --dry-run."
            ) from exc

        client = mod.BrainClient()
        raw_results = client.simulate_batch(
            expressions,
            region=cfg.region,
            universe=cfg.universe,
            delay=cfg.delay,
            decay=cfg.decay,
            neutralization=cfg.neutralization,
            max_concurrent=3,
        )
        return [
            BrainSimResult(
                expression=str(r.get("expression", "")),
                sharpe=float(r.get("sharpe", 0.0)),
                fitness=float(r.get("fitness", 0.0)),
                turnover=float(r.get("turnover", 0.0)),
                returns_ann=float(r.get("returns", 0.0)),
                max_drawdown=float(r.get("drawdown", 0.0)),
                self_corr=float(r.get("self_corr", 0.0)),
                status="live_ok",
            )
            for r in raw_results
        ]


class RateLimitedBrainRunner:
    """Safe human-in-the-loop wrapper enforcing batch caps, jitter, and circuit breaker."""

    def __init__(
        self,
        inner: BrainSimRunner,
        max_batch_size: int = 15,
        min_jitter_s: float = 3.0,
        max_jitter_s: float = 7.0,
    ) -> None:
        self.inner = inner
        self.max_batch_size = max_batch_size
        self.min_jitter_s = min_jitter_s
        self.max_jitter_s = max_jitter_s
        self._tripped = False

    def simulate_batch(self, expressions: list[str], cfg: BrainSimConfig) -> list[BrainSimResult]:
        if self._tripped:
            raise CircuitBreakerOpenError("Circuit breaker is open; manual session check needed.")
        if len(expressions) > self.max_batch_size:
            raise ValueError(
                f"Batch size {len(expressions)} exceeds safe cap "
                f"max_batch_size={self.max_batch_size}"
            )
        collected: list[BrainSimResult] = []
        for idx, expr in enumerate(expressions):
            if idx > 0 and self.max_jitter_s > 0.0:
                time.sleep(random.uniform(self.min_jitter_s, self.max_jitter_s))
            try:
                collected.extend(self.inner.simulate_batch([expr], cfg))
            except Exception as exc:
                msg = str(exc).lower()
                if any(code in msg for code in ("401", "403", "429", "persona", "cloudflare")):
                    self._tripped = True
                    raise CircuitBreakerOpenError(f"Tripped on: {exc}") from exc
                raise
        return collected
