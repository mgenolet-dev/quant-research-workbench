# Quant Research Workbench (qrw)

[![CI](https://github.com/mgenolet-dev/quant-research-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/mgenolet-dev/quant-research-workbench/actions/workflows/ci.yml)

Modular, strictly typed Python research workbench engineered with Hexagonal Architecture (Ports & Adapters):

1. **Intraday Time-Series Lab (`qrw.mt5`)**: Causal backtesting, transaction-cost sensitivity, and embargoed Walk-Forward validation.
2. **AI-Assisted Cross-Sectional Lab (`qrw.brain`)**: Formal Lark `FASTEXPR` AST parser/validator, commutative canonicalization for deduplication, catalog-grounded LLM generation, and rate-limited simulation adapters.
3. **Statistical Overfitting Control (`qrw.analytics`, `qrw.storage`)**: Shared experiment lineage in **DuckDB** tracking family trials ($N$) and **Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)**.

## Highlighted Case Study

* **[LLM Self-Correction via Deterministic AST Guardrails](docs/case-study-llm-ast-guardrails.md)** — Live trace of `openai/gpt-oss-120b` self-correcting hallucinated `&` syntax against the Lark parser and being constrained by `max_numeric_params` anti-overfitting bounds.

## Quickstart

```bash
uv sync --extra dev
uv run qrw lint "group_neutralize(rank((close - open) / (high - low + 0.0001 * close)), sector)"
uv run qrw mt5-backtest --demo --symbol NDX_M15_DEMO
uv run qrw brain-seed-catalog
uv run qrw brain-propose --llm
uv run qrw brain-simulate
uv run qrw report
```

## Quality Bar

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src apps tests
uv run pytest -v
```