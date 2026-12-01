from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field

from qrw.brain.fastexpr.validator import FastExprValidator
from qrw.config import load_dotenv_if_present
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


def extract_json_object(raw: str) -> str:
    """Strip markdown fences if an LLM wraps JSON inside ```json ... ```."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def mask_secret(secret: str) -> str:
    if len(secret) <= 8:
        return "***" if secret else "(empty)"
    return f"{secret[:4]}...{secret[-4:]}"


class OpenAICompatibleLLM:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 45.0,
    ) -> None:
        load_dotenv_if_present()
        self.base_url = (
            base_url or os.environ.get("QRW_LLM_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("QRW_LLM_MODEL", "gpt-4o-mini")
        raw_key = api_key if api_key is not None else os.environ.get("QRW_LLM_API_KEY", "")
        if not raw_key and ("localhost" in self.base_url or "127.0.0.1" in self.base_url):
            raw_key = "ollama"
        self.api_key = raw_key
        self.timeout_s = timeout_s

    def _post_vertex_express(self, system_prompt: str, user_prompt: str) -> str:
        url = (
            "https://aiplatform.googleapis.com/v1/publishers/google/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Vertex Express HTTP {exc.code}: {detail}") from None
        text = str(data["candidates"][0]["content"]["parts"][0]["text"])
        return extract_json_object(text)

    def _post_chat(
        self, system_prompt: str, user_prompt: str, use_json_mode: bool
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
        }
        if use_json_mode:
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) qrw/0.1",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed: dict[str, object] = json.loads(resp.read().decode("utf-8"))
            return parsed

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError(
                "Missing QRW_LLM_API_KEY. Create a .env file from .env.example and set your key."
            )
        if self.api_key.startswith("AQ."):
            return self._post_vertex_express(system_prompt, user_prompt)
        try:
            data = self._post_chat(system_prompt, user_prompt, use_json_mode=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 400:
                try:
                    data = self._post_chat(system_prompt, user_prompt, use_json_mode=False)
                except urllib.error.HTTPError as exc2:
                    detail = exc2.read().decode("utf-8", errors="replace")[:400]
                    raise RuntimeError(f"LLM HTTP {exc2.code}: {detail}") from None
            else:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from None

        choices = data["choices"]
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"Unexpected LLM response structure: {data}")
        message = choices[0]["message"]
        return extract_json_object(str(message["content"]))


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


@dataclass(frozen=True)
class ProposalReport:
    accepted: list[AcceptedCandidate]
    rejected_notes: list[str]
    attempts: int
    latency_ms: float


def propose_with_report(
    store: DuckDBStore,
    llm: LLMProvider,
    hypothesis: Hypothesis,
    validator: FastExprValidator | None = None,
    max_retries: int = 2,
    n_candidates: int = 3,
) -> ProposalReport:
    t0 = time.perf_counter()
    val = validator or FastExprValidator()
    store.upsert_hypothesis(hypothesis)

    novel_fields = store.list_novel_fields(min_coverage=0.7, max_alpha_count=150000)
    core = "open, high, low, close, vwap, volume, adv20, returns, sector, industry, subindustry"
    novel = ", ".join(f[0] for f in novel_fields[:14])
    field_hint = f"{core}, {novel}" if novel else core
    ops_hint = ", ".join(sorted(val.operators.keys()))

    system_prompt = (
        "You are a quantitative researcher writing WorldQuant BRAIN FASTEXPR formulas.\n"
        "Return ONLY valid JSON with key 'candidates': a list of objects having keys "
        "'economic_intuition', 'fastexpr', 'expected_turnover_note'.\n"
        f"Allowed operators ONLY: {ops_hint}.\n"
        f"Allowed fields: {field_hint}.\n"
        f"Constraints: AST depth <= {val.max_depth}, numeric params <= {val.max_numeric_params}. "
        "For trade_when(cond, expr, exit), use -1 (not 0) to hold positions."
    )
    fb_rows = store.recent_brain_feedback(limit=6)
    fb_lines = [
        f"- {fam} | SR={sr:.2f} Fit={fit:.2f} Turn={trn:.1%} [{st}] -> {expr}"
        for fam, expr, sr, fit, trn, st in fb_rows
    ]
    fb_block = (
        "\nRecent REAL BRAIN feedback (learn from failures, avoid repeating):\n"
        + "\n".join(fb_lines)
        if fb_lines
        else ""
    )
    user_prompt = (
        f"Hypothesis family: {hypothesis.family_name}\n"
        f"Rationale: {hypothesis.rationale}\n"
        f"Generate {n_candidates} distinct, economically grounded cross-sectional formulas."
        f"{fb_block}"
    )

    accepted: list[AcceptedCandidate] = []
    rejected_notes: list[str] = []
    feedback = ""
    attempts = 0

    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        prompt = user_prompt if not feedback else f"{user_prompt}\nFix prior errors:\n{feedback}"
        raw_json = extract_json_object(llm.complete_json(system_prompt, prompt))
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

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ProposalReport(
        accepted=accepted,
        rejected_notes=rejected_notes,
        attempts=attempts,
        latency_ms=latency_ms,
    )


def propose_validated_candidates(
    store: DuckDBStore,
    llm: LLMProvider,
    hypothesis: Hypothesis,
    validator: FastExprValidator | None = None,
    max_retries: int = 2,
) -> tuple[list[AcceptedCandidate], list[str]]:
    rep = propose_with_report(store, llm, hypothesis, validator=validator, max_retries=max_retries)
    return rep.accepted, rep.rejected_notes
