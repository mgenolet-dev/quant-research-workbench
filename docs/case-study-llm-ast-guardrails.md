# Case Study: Deterministic AST Guardrails & Anti-Overfitting Loop for LLM Alpha Generation

This document captures an actual production run of `qrw brain-propose --llm` using `openai/gpt-oss-120b` (via Groq OpenAI-compatible endpoint) against `qrw`'s Lark-based `FASTEXPR` AST validator and complexity caps.

## Hypothesis Under Test

* **Family:** `vwap_volume_rev_v1`
* **Economic Rationale:** Short-term mean reversion when close deviates sharply from VWAP on abnormally low relative volume (`volume / adv20`).

## Attempt 1 -> Deterministic Rejection (Zero Network Cost)

The 120B model initially hallucinated Python/pandas bitwise `&` operators and exceeded the numeric parameter budget (`max_numeric_params = 6`). The AST validator blocked all 4 invalid expressions before any simulation quota was touched:

```text
- Invalid 'trade_when((abs(close-vwap)/vwap>0.02)&(volume/adv20<0.5),-sign(close-vwap),-1)':
  Invalid FASTEXPR syntax: No terminal matches '&' in the current parser context, at line 1 col 39
  Expected one of: "&&", "||", COMP_OP, ...

- Invalid 'trade_when(((abs(ts_zscore(close - vwap,5)) ) > 1.5) && ((volume / adv20) < 0.5) && (ts_corr(close, volume,10) < 0.2), -sign(ts_zscore(close - vwap,5)), -1)':
  Numeric parameter count 7 exceeds max_numeric_params=6
```

## Attempt 2 -> Bounded Self-Correction & DuckDB Persistence

The structured syntax errors were fed back into the LLM retry loop (`max_retries=2`). On Attempt 2 (`8634ms` total), the model replaced `&` with valid `FASTEXPR` `&&`, respected parameter complexity limits, and stored 2 audited candidates in DuckDB:

```text
Accepted=2 | Rejected_or_Dup=4 | Attempts=2 | Latency=8634ms
  + [cand_b32556b514] trade_when(((abs(close - vwap) / vwap) > 0.02) && ((volume / adv20) < 0.5), -sign(close - vwap), -1)
    rationale: When the close price is far above or below the VWAP and trading activity is unusually low (volume << ADV20), the price is likely to revert toward the VWAP within the next day.
  + [cand_ee43f53e86] trade_when(((abs(ts_delta(close,5)) / vwap) > 0.015) && ((volume / adv20) < 0.6), -sign(ts_delta(close,5)), -1)
    rationale: A sharp 5-day price move away from VWAP combined with a dip in relative volume suggests a temporary imbalance that tends to mean-revert quickly.
```

## Why This Matters Architecturally

1. **No Regex Fragility:** Formal LALR parsing isolates exact syntactic errors (token & column) for automated self-correction.
2. **Overfitting Prevention at Generation Time:** AST depth and free-parameter caps reject over-parameterized expressions before backtesting.
3. **Full Audit Lineage:** Every accepted expression is deduplicated via commutative AST SHA-256 hashing and linked to family trial counts (`N`) for Deflated Sharpe Ratio (DSR) evaluation.