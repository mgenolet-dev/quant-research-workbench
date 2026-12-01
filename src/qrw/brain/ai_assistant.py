from __future__ import annotations

import json
import os
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from qrw.brain.fastexpr.validator import FastExprValidator
from qrw.domain.models import Hypothesis
from qrw.storage.duckdb_store import DuckDBStore


class LLMProvider(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str) -> str: ...


class ProposedCandidate(BaseModel):
    economic_intuition: str = Field(min_length=10)
    fastexpr: str = Field(min_length=3)
    expected_turnover_note: str = Field(min_length=3)


class ProposalBatch(BaseModel):
    candidates: list[ProposedCandidate]


class OpenAICompatibleLLM:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("QRW_LLM_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("QRW_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("QRW_LLM_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("Missing QRW_LLM_API_KEY for OpenAICompatibleLLM")
        body = json.dumps(
            {
                "model": self.model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.3,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])


class DeterministicOpenMomLLM:
    """Offline hypothesis-driven generator when no external LLM key is configured."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        items = [
            {
                "economic_intuition": "Intraday candle impulse scaled by range and neutralized.",
                "fastexpr": (
                    "group_neutralize(rank((close - open) / (high - low + 0.0001 * close)), sector)"
                ),
                "expected_turnover_note": "Moderate-high daily turnover; test Decay=4.",
            },
            {
                "economic_intuition": "Close vs VWAP persistence weighted by relative volume.",
                "fastexpr": (
                    "group_neutralize(rank(((close - vwap) / (high - low + 0.0001 * close)) "
                    "* (volume / adv20)), subindustry)"
                ),
                "expected_turnover_note": "Medium turnover; volume confirms institutional flow.",
            },
            {
                "economic_intuition": "Open momentum gated by dynamic volatility rank with hold.",
                "fastexpr": (
                    "trade_when(ts_rank(ts_std_dev(returns, 20), 252) < 0.7, "
                    "group_neutralize(rank((close - open) / (high - low + 0.0001 * close)), "
                    "sector), -1)"
                ),
                "expected_turnover_note": "Lower turnover via -1 position carry.",
            },
        ]
        return json.dumps({"candidates": items})


@dataclass(frozen=True)
class AcceptedCandidate:
    candidate_id: str
    raw_expression: str
    canonical_expr: str
    canonical_hash: str
    economic_intuition: str
    warnings: tuple[str, ...]


def propose_validated_candidates(
    store: DuckDBStore,
    llm: LLMProvider,
    hypothesis: Hypothesis,
    validator: FastExprValidator | None = None,
    max_retries: int = 2,
) -> tuple[list[AcceptedCandidate], list[str]]:
    val = validator or FastExprValidator()
    store.upsert_hypothesis(hypothesis)

    novel_fields = store.list_novel_fields(min_coverage=0.7, max_alpha_count=150000)
    field_hint = ", ".join(f[0] for f in novel_fields[:15]) or "open, high, low, close, vwap"

    system_prompt = (
        "You are a quantitative researcher writing valid WorldQuant BRAIN FASTEXPR formulas. "
        'Return strict JSON: {"candidates": [{"economic_intuition": ..., "fastexpr": ..., '
        '"expected_turnover_note": ...}]}. Avoid look-ahead and avoid overly deep trees.'
    )
    user_prompt = (
        f"Hypothesis family: {hypothesis.family_name}\n"
        f"Rationale: {hypothesis.rationale}\n"
        f"Allowed high-coverage fields: {field_hint}\n"
        "Generate 3 concise cross-sectional expressions."
    )

    accepted: list[AcceptedCandidate] = []
    rejected_notes: list[str] = []
    feedback = ""

    for attempt in range(max_retries + 1):
        prompt = user_prompt if not feedback else f"{user_prompt}\nFix prior errors:\n{feedback}"
        raw_json = llm.complete_json(system_prompt, prompt)
        batch = ProposalBatch.model_validate_json(raw_json)
        attempt_errors: list[str] = []

        for item in batch.candidates:
            rep = val.validate(item.fastexpr)
            if not rep.is_valid:
                msg = f"Invalid '{item.fastexpr}': {'; '.join(rep.errors)}"
                attempt_errors.append(msg)
                rejected_notes.append(msg)
                continue
            if store.has_canonical_hash(rep.canonical_hash):
                rejected_notes.append(f"Duplicate AST skipped: {rep.canonical_expr}")
                continue
            cid = f"cand_{uuid.uuid4().hex[:10]}"
            store.upsert_candidate(
                candidate_id=cid,
                hypothesis_id=hypothesis.hypothesis_id,
                raw_expression=item.fastexpr,
                canonical_ast_hash=rep.canonical_hash,
                ast_depth=rep.depth,
                param_count=rep.param_count,
                source="ai_proposal",
            )
            accepted.append(
                AcceptedCandidate(
                    candidate_id=cid,
                    raw_expression=item.fastexpr,
                    canonical_expr=rep.canonical_expr,
                    canonical_hash=rep.canonical_hash,
                    economic_intuition=item.economic_intuition,
                    warnings=rep.warnings,
                )
            )
        if accepted or not attempt_errors or attempt == max_retries:
            break
        feedback = "\n".join(attempt_errors)

    return accepted, rejected_notes
