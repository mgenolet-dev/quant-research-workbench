from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from qrw.config import load_dotenv_if_present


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
    """Direct REST adapter for api.worldquantbrain.com using browser session cookie."""

    BASE_URL = "https://api.worldquantbrain.com"

    def __init__(self, cookie: str | None = None, poll_timeout_s: float = 180.0) -> None:
        load_dotenv_if_present()
        raw = cookie if cookie is not None else os.environ.get("QRW_BRAIN_COOKIE", "")
        raw = raw.strip()
        if raw and "=" not in raw:
            raw = f"t={raw}"
        self.cookie = raw
        self.poll_timeout_s = poll_timeout_s

    def _request_json(
        self, method: str, url_or_path: str, payload: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, str]]:
        if not self.cookie:
            raise RuntimeError(
                "Missing QRW_BRAIN_COOKIE in .env. Run 'qrw brain-check' for setup steps."
            )
        url = url_or_path if url_or_path.startswith("http") else f"{self.BASE_URL}{url_or_path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Cookie": self.cookie,
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) qrw/0.1",
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                raw_body = resp.read().decode("utf-8").strip()
                parsed: dict[str, Any] = json.loads(raw_body) if raw_body else {}
                return parsed, hdrs
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"BRAIN HTTP {exc.code}: {detail}") from None

    def check_auth(self) -> dict[str, Any]:
        body, _ = self._request_json("GET", "/authentication")
        return body

    def simulate_batch(self, expressions: list[str], cfg: BrainSimConfig) -> list[BrainSimResult]:
        results: list[BrainSimResult] = []
        for expr in expressions:
            payload: dict[str, Any] = {
                "type": "REGULAR",
                "settings": {
                    "instrumentType": "EQUITY",
                    "region": cfg.region,
                    "universe": cfg.universe,
                    "delay": cfg.delay,
                    "decay": cfg.decay,
                    "neutralization": cfg.neutralization,
                    "truncation": 0.08,
                    "pasteurization": "ON",
                    "unitHandling": "VERIFY",
                    "nanHandling": "OFF",
                    "language": "FASTEXPR",
                    "visualization": False,
                },
                "regular": expr,
            }
            _, hdrs = self._request_json("POST", "/simulations", payload)
            loc = hdrs.get("location")
            if not loc:
                raise RuntimeError("BRAIN did not return simulation Location header")

            deadline = time.monotonic() + self.poll_timeout_s
            sim_data: dict[str, Any] = {}
            while time.monotonic() < deadline:
                sim_data, poll_hdrs = self._request_json("GET", loc)
                if "alpha" in sim_data or sim_data.get("status") in ("COMPLETE", "ERROR"):
                    break
                wait_s = float(poll_hdrs.get("retry-after", "2.5"))
                time.sleep(max(1.5, min(wait_s, 10.0)))

            alpha_id = sim_data.get("alpha")
            if not alpha_id:
                results.append(
                    BrainSimResult(
                        expression=expr,
                        sharpe=0.0,
                        fitness=0.0,
                        turnover=0.0,
                        returns_ann=0.0,
                        max_drawdown=0.0,
                        self_corr=0.0,
                        status=str(sim_data.get("status", "timeout_or_error")),
                    )
                )
                continue

            alpha_data, _ = self._request_json("GET", f"/alphas/{alpha_id}")
            is_stats = alpha_data.get("is", {})
            results.append(
                BrainSimResult(
                    expression=expr,
                    sharpe=float(is_stats.get("sharpe", 0.0)),
                    fitness=float(is_stats.get("fitness", 0.0)),
                    turnover=float(is_stats.get("turnover", 0.0)),
                    returns_ann=float(is_stats.get("returns", 0.0)),
                    max_drawdown=float(is_stats.get("drawdown", 0.0)),
                    self_corr=0.0,
                    status=f"live_alpha:{alpha_id}",
                )
            )
        return results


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
